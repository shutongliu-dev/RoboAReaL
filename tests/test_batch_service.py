from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event
import unittest

from roboareal.resource_plane import ResourceGateway
from roboareal.scheduling import BackpressureError


class BatchServiceTests(unittest.TestCase):
    def setUp(self):
        self.owner = ResourceGateway()
        self.addCleanup(self.owner.close)
        self.scheduler = self.owner.attach_scheduler({"env": 6, "actor": 2})

    def test_cross_session_tools_share_a_batch_but_keep_replies_isolated(self):
        calls = []
        ready = Barrier(4)

        def handler(slot, items):
            calls.append((slot, items))
            return [f"result-{x}" for x in items]

        call = self.owner.batch_service("policy", "actor", handler, max_batch=2, window_s=0.5)

        def tool(i):
            sid = f"agent-{i}"
            gw = ResourceGateway()
            try:
                gw.share_scheduler(self.owner)
                gw.open_agent_session("test", session_id=sid)

                def execute(args, context):
                    ready.wait(4)
                    return call(i, key=f"revision-{i % 2}", session_id=sid)

                gw.tools.register_local("step", execute, resources={"env": 1})
                return gw.call_tool("step", {}, session_id=sid, timeout=6)
            finally:
                gw.close()

        with ThreadPoolExecutor(4) as pool:
            self.assertEqual(list(pool.map(tool, range(4))), [f"result-{i}" for i in range(4)])
        self.assertEqual(sorted(sorted(items) for _, items in calls), [[0, 2], [1, 3]])
        self.assertEqual(self.scheduler.tasks, {})
        self.assertEqual(self.scheduler.done, {})
        self.assertEqual(call.profile()["batch_sizes"], {2: 2})
        self.assertEqual(self.scheduler.profile(session_id="agent-1")["n"], 2)

    def test_independent_replicas_and_bounded_admission(self):
        ready = Barrier(3)
        gate = Event()

        def block(slot, items):
            ready.wait(4)
            gate.wait(4)
            return [slot]

        service = self.owner.batch_service("replicas", "actor", block, max_batch=1, max_pending=2)
        with ThreadPoolExecutor(2) as pool:
            work = [pool.submit(service, i) for i in range(2)]
            ready.wait(4)
            try:
                with self.assertRaises(BackpressureError):
                    service(3)
            finally:
                gate.set()
            self.assertEqual({f.result(2) for f in work}, {0, 1})
        service.close()
        with self.assertRaisesRegex(RuntimeError, "closed"):
            service(4)

    def test_new_arrivals_join_a_waiting_batch_after_its_timer_expires(self):
        import asyncio

        self.owner.close()
        self.owner = ResourceGateway()
        self.addCleanup(self.owner.close)
        self.owner.attach_scheduler({"actor": 1})
        entered, release = Event(), Event()
        seen = []

        def handler(slot, items):
            seen.append(sorted(items))
            if items == [0]:
                entered.set()
                release.wait(4)
            return items

        call = self.owner.batch_service("policy", "actor", handler, max_batch=3, window_s=0.002)

        async def queued(n):
            async with asyncio.timeout(3):
                while len(call.batcher.waiting.get(None, [])) != n or None not in call.batcher.ready:
                    await asyncio.sleep(0.001)

        with ThreadPoolExecutor(4) as pool:
            futures = [pool.submit(call, 0)]
            self.assertTrue(entered.wait(4))
            try:
                for i in (1, 2, 3):
                    futures.append(pool.submit(call, i))
                    asyncio.run_coroutine_threadsafe(queued(i), call.loop).result(3.5)
            finally:
                release.set()
            self.assertEqual([f.result() for f in futures], list(range(4)))
        self.assertEqual(seen, [[0], [1, 2, 3]])
        self.assertEqual(call.profile()["wait_samples"], 4)
        self.assertGreater(min(call.latencies), 0)

    def test_failed_batch_releases_replica_and_rejects_wrong_cardinality(self):
        def handler(slot, items):
            if items == [0]:
                return []
            if items == [1]:
                raise OSError("lost channel")
            return items

        call = self.owner.batch_service("actor", "actor", handler, max_batch=2, window_s=0.002)
        with self.assertRaisesRegex(ValueError, "one response"):
            call(0)
        with self.assertRaisesRegex(OSError, "lost channel"):
            call(1)
        self.assertEqual(call(2), 2)
        self.assertEqual(call.profile()["errors"], 2)
        self.assertEqual(self.scheduler.available, self.scheduler.capacity)
        self.assertEqual(self.scheduler.pending, 0)
