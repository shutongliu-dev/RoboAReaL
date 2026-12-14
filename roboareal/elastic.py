"""Controller-local leases for persistent local and remote simulator processes."""

import asyncio
from contextlib import asynccontextmanager
import time

from .execution import Fleet


class ElasticFleet(Fleet):
    """A drain is a fence. A slot is never reissued while an old lease is live."""

    def __init__(self, workers):
        super().__init__(workers)
        self.workers = list(self.workers)
        self.epochs = [0] * len(workers)
        self.active = set(self.idle)
        self.leased = set()
        self.records = []
        self.scale_lock = asyncio.Lock()
        self.reconcile_lock = asyncio.Lock()

    def event(self, op, slot, **args):
        self.records.append(dict(op=op, slot=slot, epoch=self.epochs[slot], time_ns=time.time_ns(), **args))

    @asynccontextmanager
    async def lease(self, state_key, *, migration_s=0.0, adaptive=True, required=None):
        async with self.condition:
            if required is not None and required not in self.active:
                raise ValueError("Worker is absent or draining")
            await self.condition.wait_for(
                lambda: (
                    bool(self.idle)
                    if required is None
                    else required in self.idle or required not in self.active
                )
            )
            if required is not None and required not in self.active:
                raise ValueError("Worker drained while queued")

            def cost(i):
                times = self.times[i]
                tail = (sum(times) / len(times) + max(times)) * 0.5 if times else 0.0
                return (
                    (tail + (0 if self.resident.get(i) == state_key else migration_s), i)
                    if adaptive
                    else (0, i)
                )

            i = min(self.idle, key=cost) if required is None else required
            self.idle.remove(i)
            self.leased.add(i)
        start = time.monotonic()
        try:
            yield i, self.workers[i]
        finally:
            async with self.condition:
                self.times[i].append(time.monotonic() - start)
                self.leased.remove(i)
                if i in self.active:
                    self.idle.add(i)
                self.condition.notify_all()

    async def drain_slot(self, i):
        async with self.scale_lock, self.condition:
            if i not in self.active or len(self.active) == 1:
                raise ValueError("Need a live worker after drain")
            self.active.remove(i)
            self.idle.discard(i)
            self.condition.notify_all()
            try:
                await self.condition.wait_for(lambda: i not in self.leased)
            except BaseException:
                self.active.add(i)
                if i not in self.leased:
                    self.idle.add(i)
                self.condition.notify_all()
                raise
            old = self.workers[i]
            self.workers[i] = None
            self.resident.pop(i, None)
            self.times.pop(i, None)
            self.epochs[i] += 1
            self.event("drained", i)
            return old

    async def add(self, worker):
        async with self.scale_lock, self.condition:
            if None in self.workers:
                i = self.workers.index(None)
                self.workers[i] = worker
            else:
                i = len(self.workers)
                self.workers.append(worker)
                self.epochs.append(0)
            self.active.add(i)
            self.idle.add(i)
            self.event("admitted", i)
            self.condition.notify_all()
            return i

    async def reconcile(self, queued, spawn, close, *, minimum, maximum, per_worker=1, preserve=()):
        """One controller calls this at admission boundaries with the live queue size.

        Protect active leases and pinned slots. Scale down idle, cold slots first.
        The owner supplies process lifecycle functions and its resource quota.
        """
        if queued < 0 or not 1 <= minimum <= maximum or per_worker < 1:
            raise ValueError("Invalid queue or worker capacity")
        async with self.reconcile_lock:
            if not set(preserve) <= self.active:
                raise ValueError("Cannot preserve an absent worker")
            busy = self.leased | set(preserve)
            wanted = len(self.leased) + (queued + per_worker - 1) // per_worker
            target = max(len(busy), minimum, min(maximum, wanted))
            while len(self.active) < target:
                slot = next((i for i, x in enumerate(self.workers) if x is None), len(self.workers))
                worker = await spawn(slot)
                try:
                    await self.add(worker)
                except BaseException:
                    await close(worker)
                    raise
            while len(self.active) > target:
                choices = self.idle - set(preserve)
                if not choices:
                    break

                def cost(i):
                    h = self.times.get(i)
                    return (i not in self.resident, max(h) if h else 0.0, i)

                await close(await self.drain_slot(max(choices, key=cost)))
            return len(self.active)


class RecoverableSimulator:
    """Retry only in a fresh isolated simulator restored from a confirmed boundary.

    The driver supplies the recovery command before the next attempt. No
    uncertain action is retried on a live environment or on a physical robot.
    """

    def __init__(self, worker, *, retries=1):
        if retries < 0:
            raise ValueError("Negative retry count")
        self.worker = worker
        self.retries = retries
        self.events = []
        self.generation = 0
        self.ready = False

    async def __aenter__(self):
        await self.worker.__aenter__()
        self.ready = True
        return self

    async def __aexit__(self, *exc):
        if self.ready:
            self.ready = False
            await self.worker.__aexit__(*exc)

    async def exchange(self, command):
        return await self.worker.exchange(command)

    async def attempt(self, run, *, recoverable=True):
        for attempt in range(self.retries + 1):
            try:
                if not self.ready:
                    await self.__aenter__()
                return await run(self.worker, self.generation)
            except (ConnectionError, asyncio.IncompleteReadError, TimeoutError, OSError) as error:
                start = time.monotonic()
                await self.__aexit__(None, None, None)
                self.generation += 1
                self.events.append(
                    dict(
                        reason=type(error).__name__,
                        attempt=attempt,
                        generation=self.generation,
                        retire_s=time.monotonic() - start,
                    )
                )
                if not recoverable or attempt >= self.retries:
                    raise
