"""Bounded simulator slots. Preparing a scene never reserves a policy."""

from collections import Counter, deque
from contextlib import contextmanager
from threading import Condition
from time import monotonic_ns


class ScenePool:
    """A slot holds at most one scene, from preparation through lease release.

    The condition protects only reservations. Startup, preparation and teardown
    can block on GPU initialization, IPC or a remote worker, so each runs with
    exclusive ownership of its index and without holding the pool lock.
    """

    def __init__(self, devices, factory, *, lookahead=0):
        if not devices or type(lookahead) is not int or lookahead < 0:
            raise ValueError("Need render slots and a non-negative lookahead")
        self.factory = factory
        self.devices = tuple(devices)
        self.workers = {}
        self.idle = deque(range(len(devices)))
        self.prepared = deque()
        self.limit = min(lookahead, len(devices))
        self.remaining = self.extra = self.warming = 0
        self.owned = set()
        self.stats = Counter()
        self.condition = Condition()
        self.closed = False

    def _prepare(self, index):
        started = monotonic_ns()
        with self.condition:
            worker = self.workers.get(index)
        try:
            if worker is None:
                worker = self.factory(index, self.devices[index])
                with self.condition:
                    self.workers[index] = worker
                    self.stats["starts"] += 1
            worker.prepare()
        finally:
            with self.condition:
                self.stats["prepare_ns"] += monotonic_ns() - started

    def _release(self, index, *, failed=False):
        with self.condition:
            if failed:
                self.stats["failures"] += 1
            if not self.closed and not failed:
                self.owned.remove(index)
                self.idle.append(index)
                self.condition.notify_all()
                return
            worker = self.workers.pop(index, None)
        try:
            if worker is not None:
                worker.stop()
        finally:
            with self.condition:
                self.owned.remove(index)
                if not self.closed:
                    self.idle.append(index)
                self.condition.notify_all()

    def _fill(self):
        while self.limit:
            with self.condition:
                if (
                    self.closed
                    or not self.idle
                    or len(self.prepared) + self.warming >= self.remaining + self.extra
                ):
                    return
                index = self.idle.popleft()
                self.owned.add(index)
                self.warming += 1
            try:
                self._prepare(index)
            except BaseException:
                with self.condition:
                    self.warming -= 1
                self._release(index, failed=True)
                raise
            with self.condition:
                self.warming -= 1
                if not self.closed:
                    self.owned.remove(index)
                    self.prepared.append(index)
                    self.condition.notify_all()
                    continue
            self._release(index)

    def request(self, count, *, more=True):
        """Declare demand, optionally preloading up to one extra group."""
        if type(count) is not int or count < 0:
            raise ValueError("Scene count must be a nonnegative integer")
        with self.condition:
            if self.closed:
                raise RuntimeError("Scene pool closed")
            self.remaining += count
            self.extra = self.limit if more else 0
        self._fill()

    @contextmanager
    def lease(self):
        started = monotonic_ns()
        with self.condition:
            self.condition.wait_for(lambda: self.closed or not self.remaining or self.prepared or self.idle)
            if self.closed or self.remaining < 1:
                raise RuntimeError("No requested scene available")
            warm = bool(self.prepared)
            index = (self.prepared if warm else self.idle).popleft()
            self.owned.add(index)
            self.remaining -= 1
            self.stats["leases"] += 1
            self.stats["queue_ns"] += monotonic_ns() - started
            self.stats["peak_occupied"] = max(self.stats["peak_occupied"], len(self.owned))
        try:
            if not warm:
                self._prepare(index)
            with self.condition:
                if self.closed:
                    raise RuntimeError("Scene pool closed during preparation")
                worker = self.workers[index]
            yield worker
        except BaseException:
            self._release(index, failed=True)
            raise
        else:
            self._release(index)
            self._fill()

    def profile(self):
        with self.condition:
            return dict(
                self.stats,
                slots=len(self.devices),
                pending=self.remaining,
                occupied=len(self.owned),
                prepared=len(self.prepared),
            )

    def close(self):
        """Stop idle workers now. Active workers stop when their owner releases."""
        with self.condition:
            self.closed = True
            self.condition.notify_all()
            idle = [self.workers.pop(i) for i in list(self.workers) if i not in self.owned]
            self.prepared.clear()
            self.idle.clear()
        errors = []
        for worker in idle:
            try:
                worker.stop()
            except Exception as exc:
                errors.append(exc)
        if errors:
            raise ExceptionGroup("Simulator shutdown failures", errors)
