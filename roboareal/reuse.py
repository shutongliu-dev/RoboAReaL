"""Byte-bounded single-flight cache shared by simulator and async policy callers."""

import asyncio
from collections import OrderedDict
from concurrent.futures import Future
from threading import Lock


class PrefixCache:
    """Producers run outside the lock. Readers must treat results as immutable."""

    def __init__(self, budget):
        if isinstance(budget, bool) or not isinstance(budget, int) or budget < 0:
            raise ValueError("Cache budget must be a nonnegative number of bytes")
        self.budget = budget
        self.data = OrderedDict()
        self.pending = {}
        self.lock = Lock()
        self.bytes = self.hits = self.misses = self.coalesced = self.evicted = 0

    def _request(self, key):
        with self.lock:
            if key in self.data:
                self.hits += 1
                self.data.move_to_end(key)
                return "hit", self.data[key][0]
            if key in self.pending:
                self.coalesced += 1
                return "coalesced", self.pending[key]
            self.misses += 1
            future = self.pending[key] = Future()
            return "miss", future

    def _finish(self, key, value, n):
        if type(n) is not int or n < 0:
            raise ValueError("Cache item size must be a nonnegative integer")
        with self.lock:
            # Charge at least one byte so even empty entries have a bound.
            n = max(n, 1)
            if n <= self.budget:
                while self.bytes + n > self.budget:
                    self.bytes -= self.data.popitem(last=False)[1][1]
                    self.evicted += 1
                self.bytes += n
                self.data[key] = (value, n)
            future = self.pending.pop(key)
        future.set_result(value)

    def _fail(self, key, error):
        with self.lock:
            future = self.pending.pop(key)
        future.set_exception(error)

    def get_sync(self, key, producer, size=len, *, timeout=None):
        """Return (value, status) without serializing producers of unrelated keys."""
        status, entry = self._request(key)
        if status == "hit":
            return entry, status
        if status == "coalesced":
            return entry.result(timeout), status
        try:
            value = producer()
            self._finish(key, value, size(value))
            return value, status
        except BaseException as error:
            self._fail(key, error)
            raise

    async def get(self, key, producer, size):
        status, entry = self._request(key)
        if status == "hit":
            return entry
        if status == "coalesced":
            return await asyncio.shield(asyncio.wrap_future(entry))
        try:
            value = await producer()
            self._finish(key, value, size(value))
            return value
        except BaseException as error:
            self._fail(key, error)
            raise

    def stats(self):
        with self.lock:
            return dict(
                bytes=self.bytes,
                hits=self.hits,
                misses=self.misses,
                coalesced=self.coalesced,
                evicted=self.evicted,
            )
