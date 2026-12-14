"""Bounded asynchronous environment preparation with demand promotion."""

import asyncio
import time


class Lookahead:
    def __init__(self, keys, prepare, depth=2, *, order=None):
        self.keys = tuple(dict.fromkeys(keys))
        if depth < 1 or not self.keys:
            raise ValueError("Require a nonempty, bounded preparation window")
        self.depth = depth
        self.prepare = prepare
        self.futures = {}
        self.todo = set(self.keys)
        self.order = iter(self.keys if order is None else order)
        self.records = []
        self.running = {}
        self.waits = []
        self.ready = set()
        self.demand = set()

    def start(self):
        self._fill()
        return self

    def _fill(self):
        # Bound preview work even when a long run repeatedly draws a hot state.
        remaining = max(self.depth, 16)
        while self.todo and len(self.futures) - len(self.demand) < self.depth and remaining:
            try:
                key = next(self.order)
            except StopIteration:
                return
            remaining -= 1
            if key in self.todo:
                self.todo.remove(key)
                self._submit(key)

    def mark_running(self, key, worker):
        """Call after acquiring the simulator so queue time stays out of service timing."""
        self.running[key] = (time.time_ns(), worker)

    def _submit(self, key):
        async def run():
            start = time.time_ns()
            result = await self.prepare(key)
            actual, worker = self.running.pop(key, (start, None))
            self.records.append(
                dict(key=key, queued_ns=start, start_ns=actual, end_ns=time.time_ns(), worker=worker)
            )
            self.ready.add(key)
            return result

        self.futures[key] = asyncio.create_task(run())

    async def need(self, key, *, group=None):
        begin = time.time_ns()
        status = "ready" if key in self.ready else "inflight" if key in self.futures else "miss"
        if key not in self.futures:
            if key not in self.todo:
                raise ValueError("Unregistered scene")
            self.todo.remove(key)
            self._submit(key)
        self.demand.add(key)
        self._fill()
        value = await asyncio.shield(self.futures[key])
        self.waits.append(
            dict(key=key, group=group, status=status, requested_ns=begin, wait_ns=time.time_ns() - begin)
        )
        return value

    async def close(self):
        # Finish submitted RPCs before lending their workers to another stage.
        results = await asyncio.gather(*self.futures.values(), return_exceptions=True)
        for value in results:
            if isinstance(value, BaseException):
                raise value
