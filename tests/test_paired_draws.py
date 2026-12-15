from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from roboareal.inference.draws import audit, case_key, draw_seed, reserve, schedule, validate
from roboareal.inference.episodes import scoped_capture


class DrawTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.task = dict(seed=18, agent="a", params=[1, 2])
        self.plan = schedule(0)
        self.key = case_key(self.plan, self.task)

    def capture(self, alias):
        with scoped_capture(self.root, alias, draw_key=self.key) as (_, sid):
            directory = self.root / "sessions" / sid

            def request(_):
                req = SimpleNamespace(seed=None)
                data = reserve(directory, req)
                self.assertEqual(req.seed, data["sampling_seed"])
                return None, dict(**data, prompt_ids=[1, 2], response_ids=[3],
                                  vision_layout={"image": [[1, 1]]}, vision_ref="a"*64)

            with ThreadPoolExecutor(max_workers=4) as pool:
                calls = list(pool.map(request, range(10)))
        return directory, calls

    def test_draws_are_version_worker_and_task_order_independent(self):
        x, calls = self.capture("v0")
        y, more = self.capture("v200")
        left, right = audit(calls, self.key, x), audit(reversed(more), self.key, y)
        self.assertEqual(left, right)
        self.assertEqual(len({r["seed"] for r in left["draws"]}), 10)
        self.assertNotEqual(x, y)
        self.assertEqual(self.key, case_key(self.plan, dict(reversed(list(self.task.items())))))
        self.assertNotEqual(self.key, case_key(self.plan, dict(self.task, agent="b")))
        self.assertNotEqual(self.key, case_key(schedule(1), self.task))
        validate(json.loads(json.dumps(left)), self.plan, self.task)
        with self.assertRaisesRegex(ValueError, "schedule"):
            validate(left, schedule(1), self.task)
        with self.assertRaisesRegex(ValueError, "Unexpected"):
            validate(left, None, self.task)
        left["draws"][1]["seed"] += 1
        with self.assertRaisesRegex(ValueError, "receipt"):
            validate(left, self.plan, self.task)

    def test_reject_missing_duplicate_and_explicit_seeds(self):
        folder, calls = self.capture("v0")
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            audit(calls[1:], self.key, folder)
        with self.assertRaisesRegex(ValueError, "mismatched"):
            audit(calls[1:] + calls[1:2], self.key, folder)
        with self.assertRaisesRegex(ValueError, "explicit"):
            reserve(folder, SimpleNamespace(seed=0))
        for invalid in (-1, True, 2**63, "1"):
            with self.assertRaises(ValueError):
                schedule(invalid)
        with self.assertRaises(ValueError):
            draw_seed(self.key, -1)

    def test_prompt_hash_checks_vision_and_never_compares_unknown_pixels(self):
        folder, calls = self.capture("v0")
        rows = [c for _, c in sorted(calls, key=lambda x: x[1]["draw"])]
        rows[1]["vision_ref"] = "b"*64
        rows[2].pop("vision_ref")
        receipt = audit(calls, self.key, folder)
        self.assertNotEqual(receipt["draws"][0]["prompt"], receipt["draws"][1]["prompt"])
        self.assertIsNone(receipt["draws"][2]["prompt"])
        with scoped_capture(self.root, "v0") as (_, sid):
            path = self.root / "sessions" / sid
            self.assertFalse((path / "draws").exists())
            self.assertFalse((path / "draw-key").exists())
