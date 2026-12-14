import asyncio
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from roboareal.elastic import ElasticFleet, RecoverableSimulator
from roboareal.preparation import Lookahead
from roboareal.reuse import PrefixCache
from roboareal.states import StateStore
from roboareal.inference.router import ReplicaPool
from roboareal.sampling import strategy, Uniform


class RuntimeTests(unittest.IsolatedAsyncioTestCase):
    async def test_drain_and_replace(self):
        pool = ElasticFleet(["a", "b"])
        pool.resident[0] = "prefix"
        async with pool.lease("prefix", required=0):
            retire = asyncio.create_task(pool.drain_slot(0))
            await asyncio.sleep(0)
            self.assertFalse(retire.done())
            async with pool.lease("prefix") as (i, _):
                self.assertEqual(i, 1)
            with self.assertRaises(ValueError):
                async with pool.lease("prefix", required=0):
                    self.fail()
        self.assertEqual(await retire, "a")
        self.assertNotIn(0, pool.resident)
        self.assertEqual(await pool.add("c"), 0)
        self.assertEqual(pool.epochs, [1, 0])
        async with pool.lease("prefix", required=0) as (_, worker):
            self.assertEqual(worker, "c")

    async def test_elastic_load(self):
        pool = ElasticFleet(["0"])
        closed = []

        async def close(worker):
            closed.append(worker)

        async def spawn(i):
            return str(i)

        async def scale(n):
            return await pool.reconcile(n, spawn, close, minimum=1, maximum=4, per_worker=2, preserve=(0,))

        self.assertEqual(await scale(30), 4)
        async with pool.lease("prefix", required=2):
            self.assertEqual(await scale(0), 2)
            self.assertEqual(pool.active, {0, 2})
        self.assertEqual(await scale(0), 1)
        self.assertCountEqual(closed, ["1", "2", "3"])
        self.assertEqual(await scale(3), 2)
        self.assertEqual(pool.workers[1], "1")

    async def test_cancel_drain(self):
        pool = ElasticFleet([0, 1])
        async with pool.lease(None, required=0):
            task = asyncio.create_task(pool.drain_slot(0))
            await asyncio.sleep(0)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
        self.assertEqual(pool.idle, {0, 1})

    async def test_recover(self):
        class Process:
            starts = 0

            async def __aenter__(self):
                self.starts += 1

            async def __aexit__(self, *exc):
                pass

        async def run(worker, gen):
            if gen == 0:
                raise ConnectionResetError()
            return worker.starts

        async with RecoverableSimulator(Process()) as slot:
            self.assertEqual(await slot.attempt(run), 2)
            self.assertEqual(len(slot.events), 1)
        async with RecoverableSimulator(Process()) as slot:
            with self.assertRaises(ConnectionResetError):
                await slot.attempt(run, recoverable=False)
            self.assertEqual(slot.worker.starts, 1)

    async def test_prefix_and_failures(self):
        cache = PrefixCache(4)

        async def render():
            await asyncio.sleep(0)
            return b"rgb"

        async def error():
            raise RuntimeError()

        rows = await asyncio.gather(*(cache.get("k", render, len) for _ in range(8)))
        self.assertEqual(rows, [b"rgb"] * 8)
        self.assertEqual(cache.coalesced, 7)
        await cache.get("k", error, len)
        await cache.get("next", render, len)
        self.assertEqual((cache.evicted, cache.hits, cache.bytes), (1, 1, 3))
        with self.assertRaises(RuntimeError):
            await cache.get("k", error, len)
        self.assertEqual(await cache.get("k", render, len), b"rgb")

    async def test_demand_priority(self):
        seen = []

        async def prepare(key):
            seen.append(key)
            return key

        stream = Lookahead([1, 2, 3, 3], prepare, 1).start()
        await asyncio.sleep(0)
        self.assertEqual(seen, [1])
        self.assertEqual(await stream.need(3), 3)
        await stream.need(1)
        await stream.need(3)
        await stream.close()
        self.assertEqual(seen, [1, 3, 2])


class IntegrityTests(unittest.TestCase):
    def test_service_start_and_cleanup(self):
        from contextlib import contextmanager
        import threading
        from roboareal.inference.services import start_together

        ready = threading.Barrier(2, timeout=3)
        active = set()

        @contextmanager
        def serve(name, fail=False):
            owner = threading.get_ident()
            ready.wait()
            if fail:
                raise RuntimeError("bad binding")
            active.add(name)
            try:
                yield
            finally:
                self.assertEqual(owner, threading.get_ident())
                active.remove(name)

        with start_together([serve(0), serve(1)]):
            self.assertEqual(active, {0, 1})
        self.assertFalse(active)
        with (
            self.assertRaisesRegex(RuntimeError, "bad binding"),
            start_together([serve(0), serve(1, True)]),
        ):
            self.fail()
        self.assertFalse(active)

    def test_state_lifecycle(self):
        with TemporaryDirectory() as tmp:
            store = StateStore(tmp, dedup=True)

            def put(i, parent=None):
                return store.save(
                    contract="mj",
                    node=i,
                    physical={"qpos": [1, 2]},
                    context=[i],
                    tools={},
                    rng={},
                    parent=parent,
                )

            a = put(0)
            b = put(1, a)
            c = put(2)
            self.assertEqual(len(list(Path(tmp).glob("*.physical"))), 1)
            with store.pin(b):
                self.assertEqual(store.collect([])[".json"], 1)
                self.assertFalse(store.path(c).exists())
                self.assertEqual(store.load(a)["node"], 0)
                other = StateStore(Path(tmp) / "other")
                with self.assertRaises(ValueError):
                    other.ingest(b, store.export(b, known={a}))
                other.ingest(b, store.export(b))
                other.collect([b])
                self.assertEqual(other.load(a), store.load(a))
                other.ingest(b, store.export(b, known={a}))
                self.assertEqual(other.load(b), store.load(b))
            self.assertEqual(store.collect([])[".physical"], 1)
            self.assertEqual(store.used, 0)

    def test_blob_corruption_invalidates_hot_cache(self):
        with TemporaryDirectory() as tmp:
            store = StateStore(tmp, dedup=True)
            key = store.save(contract="mj", node=1, physical={"x": 2}, context=[], tools={}, rng={})
            store.load(key)
            next(Path(tmp).glob("*.physical")).write_text("{}")
            with self.assertRaises(ValueError):
                store.load(key)
            self.assertEqual(store.used, 0)

    def test_version_and_cooldown(self):
        pool = ReplicaPool([1, 2])
        pool.admit(2, "v", "hash")
        with self.assertRaises(ValueError):
            pool.admit(1, "v", "wrong")
        with self.assertRaises(ValueError), pool.lease("v", "stale"):
            self.fail()
        with self.assertRaises(TimeoutError), pool.lease("v", "hash") as p:
            self.assertEqual(p, 2)
            raise TimeoutError()
        pool.admit(1, "v", "hash")
        with pool.lease("v", "hash") as p:
            self.assertEqual(p, 1)
        self.assertEqual(pool.services[2]["pending"], 0)

    def test_metrics_preserve_disagreement_and_pool_durations(self):
        from recipes.rua.systems_report import scale
        import json

        with TemporaryDirectory() as tmp:
            run = Path(tmp)
            row = dict(
                outcomes=[["state", True, ["A"]]],
                episodes=1,
                calls=1,
                routing={"100": {"calls": 1}},
                start_ns=0,
                end_ns=1,
                p95=0.3,
                concurrency=1,
                replicas=1,
                seconds=1,
            )
            rows = [row, dict(row, seconds=3, outcomes=[["state", False, ["B"]]])]
            (run / "trials.json").write_text(json.dumps(rows))
            for file in ("failover.json", "traffic.json"):
                (run / file).write_text("{}")
            result = scale(run, [0])
            self.assertFalse(result["agreement"])
            self.assertEqual(result["table"][0]["episodes_s"], 0.5)

    def test_idle_replica_recovers(self):
        from unittest.mock import patch

        with patch("roboareal.inference.router.time.monotonic") as clock:
            pool = ReplicaPool([1, 2], probe_after_s=15)
            clock.return_value = 0
            with pool.lease() as p:
                self.assertEqual(p, 1)
                clock.return_value = 7.0
            with pool.lease() as p:
                self.assertEqual(p, 2)
                clock.return_value = 7.5
            clock.return_value = 23.0
            with pool.lease() as p:
                self.assertEqual(p, 2)
                with pool.lease() as q:
                    self.assertEqual(q, 1)
                    with pool.lease() as r:
                        self.assertEqual(r, 2)
                        clock.return_value = 23.1
            self.assertEqual(pool.services[1]["probes"], 1)
            self.assertLess(pool.services[1]["latency"], 0.11)
            with pool.lease() as p:
                self.assertEqual(p, 1)

    def test_sampling_is_optional(self):
        states = {"a1": "a", "b1": "b", "b2": "b"}
        regular = strategy(states, {})
        self.assertIsInstance(regular, Uniform)
        self.assertEqual(regular.target, {"a1": 0.5, "b1": 0.25, "b2": 0.25})
        plugin = strategy(states, {"sampling_strategy": "learning", "adaptive": False})
        for seed in range(20):
            self.assertEqual(regular.propose(seed)["state"], plugin.propose(seed, False)["state"])
        self.assertEqual(
            strategy(states, {"sampling_strategy": "roboareal.sampling:Uniform"}).target, regular.target
        )

    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires torch")
    def test_mapped_visual(self):
        import torch
        from roboareal.inference.features import archive, load_trace

        with TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                archive(tmp, ["missing"], None)
            key = archive(tmp, ["image"], {"x": torch.ones(1)})
            self.assertEqual(archive(tmp, ["image"], None), key)
            path = Path(tmp) / "trace.pt"
            torch.save(dict(vision_ref=key), path)
            load_trace(path)["vision"]["x"].zero_()
            self.assertEqual(load_trace(path)["vision"]["x"].item(), 1)
