"""Online DAG scheduling with atomic composite leases and bounded worker affinity."""

import asyncio
from collections import Counter, defaultdict, deque
from contextlib import asynccontextmanager
import json
import math
import time


class ExecutionDAG:
    """One per event loop. Nodes can be added as soon as a tool decision becomes known."""

    def __init__(self, capacity, *, trace=None, adaptive=True):
        if not capacity or any(not isinstance(v, int) or v <= 0 for v in capacity.values()):
            raise ValueError("Resources need positive integer capacities")
        self.capacity = dict(capacity)
        self.free = Counter(capacity)
        self.ready = {}
        self.tasks = {}
        self.history = defaultdict(lambda: deque(maxlen=64))
        self.trace, self.adaptive = trace, adaptive
        self.events = []
        self.lock = asyncio.Condition()

    def estimate(self, kind):
        h = self.history[kind]
        if not h:
            return 0.001
        # Account for recent stragglers as well as central tendency.
        return 0.5 * (sum(h) / len(h) + sorted(h)[math.ceil(len(h) * 0.90) - 1])

    def _pick(self):
        now = time.monotonic()
        options = [
            (name, at, kind, urgency)
            for name, (at, kind, demand, urgency) in self.ready.items()
            if all(self.free[r] >= n for r, n in demand.items())
        ]
        if not options:
            return None

        def score(item):
            _, at, kind, urgency = item
            return now - at + (urgency + self.estimate(kind) if self.adaptive else 0)

        return max(options, key=score)[0]

    def submit(self, name, kind, fn, *, depends=(), resources=None, urgency=0.0, worker=None):
        if name in self.tasks or any(k not in self.tasks for k in depends):
            raise ValueError("Duplicate node or missing predecessor")
        demand = dict(resources if resources is not None else {kind: 1})
        if not demand or any(
            not isinstance(v, int) or v < 1 or v > self.capacity.get(k, 0) for k, v in demand.items()
        ):
            raise ValueError(f"Impossible resource lease {demand}")
        parents = tuple(self.tasks[k] for k in depends)
        created = time.monotonic()

        async def execute():
            values = await asyncio.gather(*(asyncio.shield(p) for p in parents))
            queued = time.monotonic()
            async with self.lock:
                self.ready[name] = (queued, kind, demand, urgency)
                try:
                    await self.lock.wait_for(lambda: self._pick() == name)
                    self.free.subtract(demand)
                finally:
                    del self.ready[name]
                    self.lock.notify_all()
            start, ok = time.monotonic(), False
            try:
                result = await fn(*values)
                ok = True
                return result
            finally:
                end = time.monotonic()
                end_ns = time.time_ns()
                async with self.lock:
                    self.free.update(demand)
                    self.history[kind].append(end - start)
                    self.lock.notify_all()
                record = dict(
                    node=name,
                    kind=kind,
                    deps=list(depends),
                    resources=demand,
                    worker=worker,
                    created=created,
                    queued=queued,
                    start=start,
                    end=end,
                    end_ns=end_ns,
                    ok=ok,
                    wait_s=start - queued,
                    service_s=end - start,
                )
                self.events.append(record)
                if self.trace:
                    with self.trace.open("a") as log:
                        print(json.dumps(record), file=log)

        self.tasks[name] = asyncio.create_task(execute(), name=name)
        return self.tasks[name]

    async def drain(self, prefix=None):
        # Never clear another rollout's graph while it is still adding descendants.
        owned = {n: t for n, t in self.tasks.items() if prefix is None or n.startswith(prefix)}
        results = await asyncio.gather(*owned.values(), return_exceptions=True)
        for name in owned:
            del self.tasks[name]
        for r in results:
            if isinstance(r, BaseException):
                raise r


def profile(events, seconds, capacity):
    kinds = defaultdict(list)
    load = Counter()
    for e in events:
        kinds[e["kind"]].append(e)
        for r, n in e["resources"].items():
            load[r] += n * e["service_s"]
    return dict(
        busy_fraction={r: load[r] / seconds / n for r, n in capacity.items()},
        stages={
            kind: dict(
                calls=len(group),
                service_s=sum(e["service_s"] for e in group),
                wait_s=sum(e["wait_s"] for e in group),
                p95_s=sorted(e["service_s"] for e in group)[math.ceil(0.95 * len(group)) - 1],
            )
            for kind, group in kinds.items()
        },
    )


class Fleet:
    """Keep a simulator exclusively leased until the last action receipt for its branch."""

    def __init__(self, workers):
        if not workers:
            raise ValueError("Empty fleet")
        self.workers = tuple(workers)
        self.idle = set(range(len(workers)))
        self.resident = {}
        self.times = defaultdict(lambda: deque(maxlen=16))
        self.condition = asyncio.Condition()

    @asynccontextmanager
    async def lease(self, state_key, *, migration_s=0.0, adaptive=True, required=None):
        if required is not None and required not in range(len(self.workers)):
            raise ValueError("Unknown destination")
        async with self.condition:
            await self.condition.wait_for(
                lambda: bool(self.idle) if required is None else required in self.idle
            )

            def cost(i):
                h = self.times[i]
                tail = (sum(h) / len(h) + max(h)) / 2 if h else 0.0
                return (
                    (tail + (0 if self.resident.get(i) == state_key else migration_s), i)
                    if adaptive
                    else (0, i)
                )

            i = required if required is not None else min(self.idle, key=cost)
            self.idle.remove(i)
        start = time.monotonic()
        try:
            yield i, self.workers[i]
        finally:
            async with self.condition:
                self.times[i].append(time.monotonic() - start)
                self.idle.add(i)
                self.condition.notify_all()
