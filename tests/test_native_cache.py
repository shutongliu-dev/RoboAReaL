"""Prefix reuse must preserve both sampled tokens and their training probabilities."""

import unittest

from recipes.libero.native_cache import compare


class CacheProbeTests(unittest.TestCase):
    def setUp(self):
        self.baseline = [
            dict(
                adapter=name,
                view=view,
                seed=i,
                temperature=1,
                prompt_tokens=64,
                cached=0,
                tokens=[7],
                logp=[-1.0],
            )
            for i, (name, view) in enumerate([("a", 0), ("a", 0), ("b", 0), ("b", 1)])
        ]
        self.replay = [dict(row) for row in self.baseline]
        self.replay[1]["cached"] = 32

    def test_requires_a_real_hit_and_policy_and_image_isolation(self):
        result = compare(self.baseline, self.replay)
        self.assertTrue(result["exact_reuse"])
        self.assertEqual((result["reused_tokens"], result["warm_prompt_tokens"]), (32, 64))
        self.assertFalse(compare(self.baseline, self.baseline)["exact_reuse"])
        for i in (2, 3):
            self.replay[i]["cached"] = 32
        self.assertEqual(compare(self.baseline, self.replay)["cold_hits"], 2)
        self.assertFalse(compare(self.baseline, self.replay)["exact_reuse"])

    def test_identical_tokens_are_insufficient(self):
        self.replay[1]["logp"] = [-1.125]
        result = compare(self.baseline, self.replay)
        self.assertEqual(result["max_matched_abs_logp_delta"], 0.125)
        self.assertFalse(result["exact_reuse"])
        self.replay[1]["tokens"] = [8]
        result = compare(self.baseline, self.replay)
        self.assertEqual(result["token_mismatches"], 1)
        self.assertEqual(result["max_matched_abs_logp_delta"], 0)

    def test_unmatched_or_invalid_measurements(self):
        for changes in (dict(seed=9000), dict(logp=[float("nan")]), dict(cached=65), dict(logp=[])):
            self.replay[1] = dict(self.baseline[1], **changes)
            with self.assertRaises(ValueError):
                compare(self.baseline, self.replay)
