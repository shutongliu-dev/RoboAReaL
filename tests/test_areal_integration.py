import asyncio
import importlib.util
import unittest

from roboareal.backends.areal import collect


@unittest.skipUnless(importlib.util.find_spec("areal"), "requires AReaL v2.1.1")
class ARealWorkflowIntegrationTests(unittest.TestCase):
    def test_external_harness_returns_ordered_results_through_areal(self):
        class IndependentHarness:
            async def run_episode(self, job):
                await asyncio.sleep(0.02 * (3 - job))
                return job ** 2

        results = collect(IndependentHarness(), [1, 2, 3], slots=2, timeout=30, version=0)
        self.assertEqual(results, [1, 4, 9])
