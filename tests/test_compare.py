import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from roboareal.rollout.compare import compare
from roboareal.rollout.evaluate import summarize


class CompareTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def write_panel(self, name, steps, seeds, source="run"):
        path = self.root/name
        path.mkdir()
        tasks = [dict(agent=a, seed=s) for s in seeds for a in ("a", "b")]
        stats = []
        for step in steps:
            folder = path/f"step-{step}"
            folder.mkdir()
            rows = []
            for index, task in enumerate(tasks):
                success = task["seed"] == step or task["agent"] == "b"
                row = dict(task=task, agent=task["agent"], success=success, reward=float(success),
                           calls=1, images=2, tools=["test"], truncated=False, digest=str(step),
                           episode=f"{name}-{index}-{step}")
                rows.append(row)
                (folder / f"case-{index:05}.json").write_text(json.dumps(row))
            stats.append(dict(step=step, digest=str(step), **summarize(rows)))
        (path/"evaluation.json").write_text(json.dumps(stats))
        (path/"evaluation-plan.json").write_text(json.dumps(dict(
            source=source, tasks=tasks, steps=steps, digests=list(map(str, steps)))))
        return path

    def test_pair_shards_and_reordered_cases_by_seed(self):
        first = self.write_panel("first", [0], [0, 1])
        second = self.write_panel("second", [1], [1, 0])
        last = self.write_panel("last", [0, 1], [2])
        result = compare([first, second, last], draws=250)
        self.assertEqual(result, compare([last, second, first], draws=250))
        stats = result["steps"][1]
        self.assertEqual((stats["gained"], stats["lost"], stats["n"]), (1, 1, 6))
        self.assertEqual(stats["agents"]["b"]["paired_seed_bootstrap_95_pp"], [0, 0])
        self.assertEqual(stats["seeds"], 3)
        self.assertNotIn("episode", json.dumps(result))
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            compare([first, first])

    def test_partial_or_wrong_panels_are_not_averaged(self):
        a = self.write_panel("a", [0], [1, 2])
        b = self.write_panel("b", [1], [1, 3])
        c = self.write_panel("c", [1], [1, 2], source="another")
        with self.assertRaisesRegex(ValueError, "same cases"):
            compare([a, b])
        with self.assertRaisesRegex(ValueError, "different source"):
            compare([a, c])
        (a/"step-0"/"case-00000.json").unlink()
        with self.assertRaisesRegex(ValueError, "Missing"):
            compare([a])
