import unittest
from unittest.mock import Mock

from roboareal.backends.scene_pool import ScenePool


class ScenePoolTests(unittest.TestCase):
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
