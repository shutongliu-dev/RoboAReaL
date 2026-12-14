import asyncio
import math
import unittest

from roboareal.backends.areal import HarnessWorkflow
from roboareal.trajectory import Turn, group_advantages


class TrajectoryTests(unittest.TestCase):
    def test_rewritten_context_is_scored_per_call(self):
        first = Turn((1, 2, 3), (4, 5), (-0.2, -0.3), "v0")
        second = Turn((7, 8), (9,), (-0.5,), "v0")
        self.assertEqual(first.loss_mask, (False, False, False, True, True))
        self.assertEqual(second.loss_mask, (False, False, True))

    def test_logprob_and_tokens_have_same_shape(self):
        for logprobs in [(), (-0.3, -0.2), (math.inf,)]:
            with self.subTest(logprobs=logprobs), self.assertRaises(ValueError):
                Turn((1,), (2,), logprobs, "v0")

    def test_group_relative_scaling(self):
        values = group_advantages([0.2, 0.6, 0.4])
        self.assertAlmostEqual(sum(values), 0)
        self.assertLess(values[0], 0)
        self.assertGreater(values[1], 0)
        self.assertEqual(group_advantages([1.0, 1.0]), [0.0, 0.0])
        with self.assertRaises(ValueError):
            group_advantages([1.0])


class WorkflowTests(unittest.TestCase):
    def test_external_episode_uses_no_inference_engine(self):
        class Harness:
            async def run_episode(self, job):
                return {"finished": job}

        result = asyncio.run(HarnessWorkflow(Harness()).arun_episode(
            None, {"job": "snapshot", "index": 3}
        ))
        self.assertEqual(result, {"episode": {"finished": "snapshot"}, "index": 3})

    def test_worker_failure_keeps_job_identity(self):
        class Harness:
            async def run_episode(self, job):
                raise TimeoutError(job)

        result = asyncio.run(HarnessWorkflow(Harness()).arun_episode(
            None, {"job": "over budget", "index": 4}
        ))
        self.assertEqual(result, {"index": 4, "error": "TimeoutError: over budget"})
