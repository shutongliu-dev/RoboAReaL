"""Heterogeneous, physical-aware scheduling for agent-observed resource requests.

The scheduler knows no tool semantics: requests declare generic resource demand,
optional session/state locality, dependencies, urgency and a deadline. It
supports dynamic DAG insertion, state-affinity placement, straggler-aware slot
choice, backpressure and a small dynamic batcher for homogeneous calls.
"""

from __future__ import annotations

import asyncio
from collections import OrderedDict, defaultdict, deque
from dataclasses import dataclass, field
import inspect
import math
import time


class BackpressureError(RuntimeError):
    pass


@dataclass
class ResourceRequest:
    request_id: str
    demands: dict[str, int] = None
    depends: tuple[str, ...] = ()
    session_id: str | None = None
    state_key: str | None = None
    urgency: float = 0.0
    deadline_s: float | None = None
    batch_key: str | None = None
    metadata: dict = field(default_factory=dict)
    queued_at: float = 0.0

    def __post_init__(self):
        if not self.request_id:
            raise ValueError("A scheduled request needs an id")
        if self.demands is None:
            object.__setattr__(self, "demands", {"cpu": 1})
        if not self.demands or any(type(v) is not int or v < 1 for v in self.demands.values()):
            raise ValueError("Resource demand must map resource kinds to positive integers")


@dataclass
class ScheduledRecord:
    request_id: str
    resources: dict[str, list[int]]
    queued_s: float
    service_s: float
    started_ns: int
    ended_ns: int
    ok: bool
    state_key: str | None
    session_id: str | None
    batch_size: int = 1
    members: tuple[str, ...] = ()

    def to_dict(self):
        return self.__dict__


class DynamicBatcher:
    """Collect simultaneous homogeneous calls into bounded batches."""

    def __init__(self, batch_fn, *, max_batch=4, window_s=0.01, replicas=None):
        if type(max_batch) is not int or max_batch < 1 or window_s < 0 or not math.isfinite(window_s):
            raise ValueError("Invalid batching limits")
        self.batch_fn, self.max_batch, self.window_s = batch_fn, max_batch, window_s
        if replicas is not None and (type(replicas) is not int or replicas < 1):
            raise ValueError("Expected a positive replica count")
        self.replicas = replicas
        self.waiting = defaultdict(deque)
        self.ready = OrderedDict()
        self.timer = {}
        self.records = deque(maxlen=4096)
        self.running = set()

    async def submit(self, key, payload):
        loop = asyncio.get_running_loop()
        future = loop.create_future()
        bucket = self.waiting[key]
        bucket.append((payload, future))
        if len(bucket) >= self.max_batch:
            self._flush(key)
        elif key not in self.timer and key not in self.ready:
            self.timer[key] = loop.call_later(self.window_s, self._flush, key)
        return await future

    def _flush(self, key):
        timer = self.timer.pop(key, None)
        if timer is not None:
            timer.cancel()
        self.ready[key] = None
        self._dispatch()

    def _dispatch(self):
        # An expired timer makes a key eligible. Only form a batch when a
        # replica can run it. Additional arrivals can join while it is busy.
        while self.ready and (self.replicas is None or len(self.running) < self.replicas):
            key, _ = self.ready.popitem(last=False)
            queue = self.waiting[key]
            bucket = []
            while queue and len(bucket) < self.max_batch:
                item, future = queue.popleft()
                if not future.cancelled():
                    bucket.append((item, future))
            if queue:
                self.ready[key] = None
            else:
                del self.waiting[key]
            if bucket:
                task = asyncio.create_task(self._run(key, bucket))
                self.running.add(task)
                task.add_done_callback(self._completed)

    def _completed(self, task):
        self.running.discard(task)
        self._dispatch()

    async def _run(self, key, bucket):
        payloads = [item[0] for item in bucket]
        started = time.monotonic()
        try:
            results = self.batch_fn(payloads)
            if inspect.isawaitable(results):
                results = await results
            if not isinstance(results, (list, tuple)) or len(results) != len(payloads):
                raise ValueError("batch_fn must return one result per payload")
            for (_, future), result in zip(bucket, results):
                if not future.done():
                    future.set_result(result)
            self.records.append({"key": key, "size": len(payloads), "seconds": time.monotonic() - started})
        except asyncio.CancelledError:
            for _, future in bucket:
                future.cancel()
            raise
        except Exception as exc:
            for _, future in bucket:
                if not future.done():
                    future.set_exception(exc)


class PhysicalAwareScheduler:
    def __init__(self, capacity, *, max_queue=512, max_inflight=128):
        if not capacity or any(
            type(v) is not int or v < 1 for v in (*capacity.values(), max_queue, max_inflight)
        ):
            raise ValueError("Capacity must map resource kinds to positive integers")
        self.capacity = dict(capacity)
        self.max_queue, self.max_inflight = max_queue, max_inflight
        self.condition = asyncio.Condition()
        self.available = dict(capacity)
        self.free_slots = {kind: set(range(n)) for kind, n in capacity.items()}
        self.resident = {kind: [None] * n for kind, n in capacity.items()}
        self.slot_estimates = {kind: [0.0] * n for kind, n in capacity.items()}
        self.tasks = {}
        self.ready = {}
        self.done = {}
        self.pending = 0
        self.events = []
        self._sequence = 0

    async def run(self, fn, *, batch_size=1, members=(), **kwargs):
        """An unnamed leaf with no downstream references. Discard large results."""
        task = await self.submit(fn, **kwargs)
        try:
            return await task
        finally:
            self.tasks.pop(task.get_name(), None)
            event = self.done.pop(task.get_name(), None)
            if event is not None:
                event.batch_size = batch_size
                event.members = members

    async def submit(
        self,
        fn,
        *,
        request_id=None,
        demands=None,
        depends=(),
        session_id=None,
        state_key=None,
        urgency=0.0,
        deadline_s=None,
        batch_key=None,
        pin_state=False,
    ):
        """Insert a node at any time; dependencies may be earlier requests only."""
        self._sequence += 1
        request_id = request_id or f"req-{self._sequence}"
        if request_id in self.tasks:
            raise ValueError(f"Duplicate request id: {request_id}")
        if any(dep not in self.tasks for dep in depends):
            raise ValueError("Dynamic DAG dependencies must already be submitted")
        request = ResourceRequest(
            request_id,
            dict(demands or {"cpu": 1}),
            tuple(depends),
            session_id,
            state_key,
            urgency,
            deadline_s,
            batch_key,
        )
        for kind, count in request.demands.items():
            if count > self.capacity.get(kind, 0):
                raise ValueError(f"Impossible resource demand {kind}={count}")
        async with self.condition:
            if self.pending >= self.max_queue or self.pending >= self.max_inflight:
                raise BackpressureError("Scheduler admission queue is full")
            self.pending += 1
            task = asyncio.create_task(self._execute(request, fn, pin_state), name=request_id)
            self.tasks[request_id] = task
        return task

    def _score(self, request, now):
        if request.deadline_s is not None:
            deadline = request.deadline_s - now
            if deadline <= 0:
                return float("inf")
            urgency = request.urgency + (10.0 / deadline)
        else:
            urgency = request.urgency
        return urgency + 0.1 * min(now - request.queued_at, 10.0)

    def _choose_slots(self, request):
        chosen = {}
        for kind, count in request.demands.items():
            slots = sorted(
                self.free_slots[kind],
                key=lambda i: (self.resident[kind][i] != request.state_key, self.slot_estimates[kind][i], i),
            )
            chosen[kind] = slots[:count]
        return chosen

    async def _execute(self, request, fn, pin_state):
        request.queued_at = time.monotonic()
        slots = None
        try:
            if request.depends:
                await asyncio.gather(*(asyncio.shield(self.tasks[d]) for d in request.depends))
            async with self.condition:
                self.ready[request.request_id] = request
                while True:
                    candidates = {
                        rid: req
                        for rid, req in self.ready.items()
                        if all(self.available[k] >= n for k, n in req.demands.items())
                    }
                    if candidates:
                        winner = max(
                            candidates, key=lambda rid: self._score(candidates[rid], time.monotonic())
                        )
                        if winner == request.request_id:
                            break
                    await self.condition.wait()
                slots = self._choose_slots(request)
                for kind, ids in slots.items():
                    self.available[kind] -= len(ids)
                    self.free_slots[kind].difference_update(ids)
                del self.ready[request.request_id]
        except BaseException:
            async with self.condition:
                self.ready.pop(request.request_id, None)
                self.pending = max(0, self.pending - 1)
                self.condition.notify_all()
            raise
        started, started_ns, ok = time.monotonic(), time.time_ns(), False
        try:
            result = await fn(slots)
            ok = True
            return result
        finally:
            ended, ended_ns = time.monotonic(), time.time_ns()
            duration = ended - started
            async with self.condition:
                for kind, ids in slots.items():
                    self.available[kind] += len(ids)
                    self.free_slots[kind].update(ids)
                    for i in ids:
                        self.slot_estimates[kind][i] = 0.7 * self.slot_estimates[kind][i] + 0.3 * duration
                        if ok and pin_state and request.state_key:
                            self.resident[kind][i] = request.state_key
                self.pending -= 1
                self.condition.notify_all()
            record = ScheduledRecord(
                request.request_id,
                slots,
                started - request.queued_at,
                duration,
                started_ns,
                ended_ns,
                ok,
                request.state_key,
                request.session_id,
            )
            self.events.append(record)
            self.done[request.request_id] = record

    async def gather(self, request_ids):
        return await asyncio.gather(*(self.tasks[rid] for rid in request_ids))

    def stats(self):
        kinds = defaultdict(list)
        for event in self.events:
            for kind, slots in event.resources.items():
                kinds[kind].append(event.service_s * len(slots))
        return {
            "completed": len(self.events),
            "pending": self.pending,
            "resource_time_s": {k: sum(v) for k, v in kinds.items()},
            "p95_service_s": {
                k: sorted(v)[max(0, math.ceil(0.95 * len(v)) - 1)] if v else 0.0 for k, v in kinds.items()
            },
        }

    def profile(self, session_id=None, state_key=None):
        """Latency and wait percentiles for P50/P95/P99 analysis."""
        rows = [
            e
            for e in self.events
            if (session_id is None or e.session_id == session_id or session_id in e.members)
            and (state_key is None or e.state_key == state_key)
        ]

        def percentile(values, q):
            values = sorted(values)
            if not values:
                return 0.0
            return values[min(len(values) - 1, max(0, math.ceil(q * len(values)) - 1))]

        waits = [e.queued_s for e in rows]
        services = [e.service_s for e in rows]
        return {
            "n": len(rows),
            "wait_p50": percentile(waits, 0.5),
            "wait_p95": percentile(waits, 0.95),
            "wait_p99": percentile(waits, 0.99),
            "service_p50": percentile(services, 0.5),
            "service_p95": percentile(services, 0.95),
            "service_p99": percentile(services, 0.99),
        }
