"""Bounded duplicate suppression for pure prefix computations on one event loop."""

import asyncio
from collections import OrderedDict


class PrefixCache:
    def __init__(self, budget):
        if budget < 0:
            raise ValueError("Negative cache budget")
        self.budget = budget
        self.data = OrderedDict()
        self.pending = {}
        self.bytes = self.hits = self.misses = self.coalesced = self.evicted = 0

    async def get(self, key, producer, size):
        if key in self.data:
            self.hits += 1
            self.data.move_to_end(key)
            return self.data[key][0]
        if key in self.pending:
            self.coalesced += 1
            return await asyncio.shield(self.pending[key])
        self.misses += 1
        task = self.pending[key] = asyncio.create_task(producer())
        try:
            value = await task
            n = size(value)
            if n < 0:
                raise ValueError("Negative size")
            if n <= self.budget:
                while self.bytes + n > self.budget:
                    self.bytes -= self.data.popitem(last=False)[1][1]
                    self.evicted += 1
                self.bytes += n
                self.data[key] = (value, n)
            return value
        finally:
            del self.pending[key]

    def stats(self):
        return dict(
            bytes=self.bytes,
            hits=self.hits,
            misses=self.misses,
            coalesced=self.coalesced,
            evicted=self.evicted,
        )
