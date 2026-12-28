import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event
from unittest.mock import Mock

from roboareal.backends.scene_pool import ScenePool


class ScenePoolTests(unittest.TestCase):
    def test_blocking_starts_run_on_distinct_slots_concurrently(self):
        startup = Barrier(3, timeout=5)

        def factory(index, _):
            startup.wait()
            return Mock(index=index)

        pool = ScenePool([1, 2, 3], factory)
        self.addCleanup(pool.close)
        pool.request(3)

        def run(_):
            with pool.lease() as slot:
                return slot.index

        with ThreadPoolExecutor(3) as executor:
            self.assertEqual(set(executor.map(run, range(3))), {0, 1, 2})
        self.assertEqual(pool.profile()["peak_occupied"], 3)
        self.assertEqual(pool.profile()["pending"], 0)

    def test_close_during_startup_defers_cleanup_to_owner(self):
        entered, release = Event(), Event()
        worker = Mock()

        def prepare():
            entered.set()
            release.wait(5)

        worker.prepare.side_effect = prepare
        pool = ScenePool([0], lambda *_: worker)
        pool.request(1)

        def run():
            with pool.lease():
                self.fail("Pool closed before this worker finished starting")

        with ThreadPoolExecutor(1) as executor:
            future = executor.submit(run)
            self.assertTrue(entered.wait(5))
            pool.close()
            worker.stop.assert_not_called()
            release.set()
            with self.assertRaisesRegex(RuntimeError, "closed"):
                future.result(5)
        worker.stop.assert_called_once()
        self.assertFalse(pool.workers)

    def test_prepare_failure_restores_capacity_without_leaking_demand(self):
        first, second = Mock(), Mock()
        first.prepare.side_effect = OSError("worker died")
        pool = ScenePool([0], Mock(side_effect=[first, second]))
        self.addCleanup(pool.close)
        pool.request(2)
        with self.assertRaises(OSError), pool.lease():
            self.fail()
        with pool.lease() as active:
            self.assertIs(active, second)
        self.assertEqual(pool.profile()["failures"], 1)
        self.assertEqual(pool.profile()["pending"], 0)
        first.stop.assert_called_once()

    def test_prefetch_is_bounded_and_never_executes_a_policy(self):
        factory = Mock(side_effect=lambda i, gpu: Mock())
        pool = ScenePool([4, 5, 4, 5, 4], factory, lookahead=2)
        self.addCleanup(pool.close)
        pool.request(2)
        self.assertEqual(factory.call_count, 4)
        with pool.lease() as first, pool.lease() as second:
            self.assertIsNot(first, second)
            self.assertEqual(len(pool.prepared), 2)
            for worker in pool.workers.values():
                worker.release.assert_not_called()
            first.release({"alias": "v1"}, 1)
            second.release({"alias": "v1"}, 1)
        pool.request(2, more=False)
        with pool.lease() as a, pool.lease() as b:
            self.assertNotIn(a, (first, second))
            self.assertNotIn(b, (first, second))
        self.assertFalse(pool.prepared)
        self.assertEqual(factory.call_count, 4)

    def test_failure_discards_slot_and_resident_reuses_process(self):
        pool = ScenePool([4], lambda i, gpu: Mock())
        pool.request(3)
        self.assertFalse(pool.workers)
        with self.assertRaises(TimeoutError), pool.lease() as broken:
            raise TimeoutError
        broken.stop.assert_called_once()
        with pool.lease() as first:
            self.assertIsNot(first, broken)
        with pool.lease() as second:
            self.assertIs(first, second)
        self.assertEqual(first.prepare.call_count, 2)
        pool.close()
        first.stop.assert_called_once()
        with self.assertRaises(RuntimeError):
            pool.request(1)
