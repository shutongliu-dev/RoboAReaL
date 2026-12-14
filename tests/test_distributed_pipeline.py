import asyncio
import importlib.util
import unittest

from recipes.rua.learning import draw_seed, planned_scenes
from roboareal.preparation import Lookahead
from roboareal.sampling import Uniform


class SchedulingTests(unittest.IsolatedAsyncioTestCase):
    async def test_preview_has_no_draw_side_effect(self):
        sampler = Uniform({f"task/{seed}/stage": "task" for seed in range(20)}, {})
        sequence = [5, 6, 8, 10, 13, 14]
        predicted = list(planned_scenes(sampler, sequence, 14))
        self.assertFalse(sampler.draws)
        for group, (task, seed) in zip(sequence, predicted, strict=True):
            actual = sampler.propose(draw_seed(group, 14))["state"]
            self.assertEqual(actual, f"{task}/{seed}/stage")
        with self.assertRaises(ValueError):
            list(planned_scenes(object(), sequence, 14))

    async def test_large_forecast_is_lazy_and_demand_wins(self):
        visited = []

        def future():
            for i in range(1000000):
                visited.append(i)
                yield 1

        async def prepare(key):
            return key

        stream = Lookahead([1, 2], prepare, 2, order=future()).start()
        self.assertLessEqual(len(visited), 16)
        self.assertEqual(await stream.need(2), 2)
        with self.assertRaises(ValueError):
            await stream.need(99)
        await stream.close()

    async def test_prefetch_metrics_exclude_wait_for_slot(self):
        gate = asyncio.Event()

        async def prepare(key):
            await gate.wait()
            stream.mark_running(key, 3)
            return key

        stream = Lookahead([2, 1, 2, 3], prepare, 1).start()
        request = asyncio.create_task(stream.need(2, group=5))
        await asyncio.sleep(0)
        gate.set()
        self.assertEqual(await request, 2)
        await stream.close()
        self.assertEqual(await stream.need(2, group=7), 2)
        self.assertEqual([w["status"] for w in stream.waits], ["inflight", "ready"])
        self.assertEqual({r["key"] for r in stream.records}, {1, 2})
        for r in stream.records:
            self.assertLessEqual(r["queued_ns"], r["start_ns"])
            self.assertLessEqual(r["start_ns"], r["end_ns"])
            self.assertEqual(r["worker"], 3)


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires PyTorch")
class PartitionTests(unittest.TestCase):
    def test_token_partition_and_gradient(self):
        import torch
        from roboareal.trainer.partition import partition

        for size in (6, 7, 8, 9):
            rows = []
            for i in range(size):
                values = torch.arange(i + 5, dtype=torch.float32)
                rows.append(
                    dict(
                        input_ids=values,
                        loss_mask=(values >= 3).float(),
                        advantages=values * (-1) ** i,
                        idx=i,
                    )
                )

            def grad(parts):
                w = torch.tensor(0.25, requires_grad=True)
                denominator = sum(r["loss_mask"].sum() for r in parts)
                loss = (
                    sum((r["advantages"] * r["loss_mask"] * (w * r["input_ids"])).sum() for r in parts)
                    / denominator
                )
                loss.backward()
                return w.grad

            for n in (1, 2, 4):
                groups = partition(rows, n)
                self.assertEqual(len({len(g) for g in groups}), 1)
                joined = [r for g in groups for r in g]
                for r in rows:
                    pieces = [x["loss_mask"] for x in joined if x["idx"] == r["idx"]]
                    self.assertTrue(torch.equal(sum(pieces), r["loss_mask"]))
                torch.testing.assert_close(grad(rows), grad(joined))

    def test_too_few_tokens_fails_closed(self):
        import torch
        from roboareal.trainer.partition import partition

        with self.assertRaises(ValueError):
            partition([dict(loss_mask=torch.ones(1))], 2)
