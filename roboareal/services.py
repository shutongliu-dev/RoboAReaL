"""Manage cross-session compute services without serializing tool execution."""

import asyncio
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
import threading
import time

from .scheduling import BackpressureError, DynamicBatcher


class BatchedService:
    """Join independent tool requests on a scheduled replica.

    A separate executor avoids deadlock when all tool threads wait for inference.
    The handler receives a reserved slot index and a list. It returns one value
    per item in order. Separate incompatible model versions and layouts by key.
    """

    def __init__(
        self,
        scheduler,
        loop,
        resource,
        handler,
        *,
        max_batch=4,
        window_s=0.01,
        max_pending=256,
        fill_on_ready=True,
    ):
        if resource not in scheduler.capacity or type(max_pending) is not int or max_pending < 1:
            raise ValueError("Specify a provisioned service resource and positive admission bound")
        self.scheduler, self.loop = scheduler, loop
        self.resource, self.handler = resource, handler
        self.batcher = DynamicBatcher(
            self._execute,
            max_batch=max_batch,
            window_s=window_s,
            replicas=scheduler.capacity[resource] if fill_on_ready else None,
        )
        self.executor = ThreadPoolExecutor(
            max_workers=scheduler.capacity[resource], thread_name_prefix="robot-service"
        )
        self.cond = threading.Condition()
        self.pending = self.errors = 0
        self.max_pending = max_pending
        self.closed = False
        self.sizes = Counter()
        self.latencies = deque(maxlen=4096)

    async def _execute(self, rows):
        async def perform(slots):
            slot = slots[self.resource][0]
            start = time.monotonic()
            self.latencies.extend((start - arrival) * 1000 for _, _, arrival in rows)
            values = await self.loop.run_in_executor(self.executor, self.handler, slot, [x[1] for x in rows])
            if not isinstance(values, (list, tuple)) or len(values) != len(rows):
                raise ValueError("Service must return one response for each request")
            return values

        self.sizes[len(rows)] += 1
        try:
            return await self.scheduler.run(
                perform,
                demands={self.resource: 1},
                batch_size=len(rows),
                members=tuple(sid for sid, _, _ in rows if sid is not None),
            )
        except Exception:
            self.errors += 1
            raise

    def __call__(self, payload, *, session_id=None, key=None):
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None
        if loop is self.loop:
            raise RuntimeError("Call a blocking service from a tool thread")
        with self.cond:
            if self.closed or not self.loop.is_running():
                raise RuntimeError("Service is closed")
            if self.pending >= self.max_pending:
                raise BackpressureError("Service admission queue is full")
            self.pending += 1
        try:
            work = self.batcher.submit(key, (session_id, payload, time.monotonic()))
            try:
                future = asyncio.run_coroutine_threadsafe(work, self.loop)
            except BaseException:
                work.close()
                raise
            # Keep the observation and scene lease alive through actual completion.
            return future.result()
        finally:
            with self.cond:
                self.pending -= 1
                self.cond.notify_all()

    def close(self):
        with self.cond:
            self.closed = True
            self.cond.wait_for(lambda: self.pending == 0)
        self.executor.shutdown()

    def profile(self):
        from .metrics import percentiles

        return dict(
            resource=self.resource,
            batches=sum(self.sizes.values()),
            errors=self.errors,
            recent_wait_ms=percentiles(self.latencies),
            wait_samples=len(self.latencies),
            calls=sum(size * n for size, n in self.sizes.items()),
            batch_sizes=dict(self.sizes),
        )
