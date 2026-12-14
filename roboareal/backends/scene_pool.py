"""Bounded two-stage simulator slots. Preparing a scene never reserves a policy."""
from collections import deque
from contextlib import contextmanager
from threading import Condition


class ScenePool:
    """A slot holds at most one scene. Reservations are FIFO across render slots.

    Workers expose prepare(), release(job, timeout), stop(). A failed worker
    is discarded before the slot can be used by a different episode.
    """

    def __init__(self, devices, factory, *, lookahead=0):
        if not devices or lookahead < 0:
            raise ValueError("Need render slots and a non-negative lookahead")
        self.factory = factory
        self.devices = tuple(devices)
        self.workers = {}
        self.idle = deque(range(len(devices)))
        self.prepared = deque()
        self.limit = min(lookahead, len(devices))
        self.remaining = 0
        self.extra = 0
        self.condition = Condition()
        self.closed = False

    def _prepare(self, index):
        try:
            if index not in self.workers:
                self.workers[index] = self.factory(index, self.devices[index])
            self.workers[index].prepare()
        except BaseException:
            self._discard(index)
            self.idle.appendleft(index)
            raise
        self.prepared.append(index)

    def _discard(self, index):
        worker = self.workers.pop(index, None)
        if worker is not None:
            worker.stop()

    def _fill(self):
        while not self.closed and self.limit and self.idle and len(self.prepared) < self.remaining + self.extra:
            self._prepare(self.idle.popleft())

    def request(self, count, *, more=True):
        """Declare demand, optionally preloading up to one extra group."""
        with self.condition:
            if self.closed:
                raise RuntimeError("Scene pool closed")
            self.remaining += count
            self.extra = self.limit if more else 0
            self._fill()

    @contextmanager
    def lease(self):
        with self.condition:
            self.condition.wait_for(lambda: self.closed or self.prepared or self.idle)
            if self.closed or self.remaining < 1:
                raise RuntimeError("No requested scene available")
            if not self.prepared:
                self._prepare(self.idle.popleft())
            index = self.prepared.popleft()
            self.remaining -= 1
            worker = self.workers[index]
        try:
            yield worker
        except BaseException:
            with self.condition:
                self._discard(index)
            raise
        finally:
            with self.condition:
                self.idle.append(index)
                self.condition.notify_all()
                self._fill()

    def close(self):
        with self.condition:
            self.closed = True
            self.condition.notify_all()
            for index in list(self.workers):
                self._discard(index)
