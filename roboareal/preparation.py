"""Bounded asynchronous environment preparation with demand promotion."""

import asyncio
import time


class Lookahead:
    def __init__(self, keys, prepare, depth=2):
        self.keys = tuple(dict.fromkeys(keys))
        if depth < 1 or not self.keys:
            raise ValueError("Require a nonempty, bounded preparation window")
        self.depth = depth
        self.prepare = prepare
        self.futures = {}
        self.todo = list(self.keys)
        self.records = []
        self.ready = set()
        self.demand = set()

    def start(self):
        self._fill()
        return self

    def _fill(self):
        while self.todo and len(self.futures.keys() - self.demand) < self.depth:
            self._submit(self.todo.pop(0))

    def _submit(self, key):
        async def run():
            start = time.time_ns()
            result = await self.prepare(key)
            self.records.append(dict(key=key, start_ns=start, end_ns=time.time_ns()))
            self.ready.add(key)
            return result

        self.futures[key] = asyncio.create_task(run())

    async def need(self, key):
        if key not in self.futures:
            self.todo.remove(key)
            self._submit(key)
        self.demand.add(key)
        self._fill()
        return await asyncio.shield(self.futures[key])

    async def close(self):
        # Finish submitted RPCs before lending their workers to another stage.
        results = await asyncio.gather(*self.futures.values(), return_exceptions=True)
        for value in results:
            if isinstance(value, BaseException):
                raise value
