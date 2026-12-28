import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from roboareal.inference.draws import case_key, draw_seed, schedule
from roboareal.rollout.compare import compare
from roboareal.rollout.evaluate import summarize


class CompareTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def write_panel(self, name, steps, seeds, source="run", sampling=None):
        path = self.root / name
        path.mkdir()
        tasks = [dict(agent=a, seed=s) for s in seeds for a in ("a", "b")]
        stats = []
        for step in steps:
            folder = path / f"step-{step}"
            folder.mkdir()
            rows = []
            for index, task in enumerate(tasks):
                success = task["seed"] == step or task["agent"] == "b"
                row = dict(
                    task=task,
                    agent=task["agent"],
                    success=success,
                    reward=float(success),
                    calls=1,
                    images=2,
                    tools=["test"],
                    truncated=False,
                    digest=str(step),
                    episode=f"{name}-{index}-{step}",
                )
                if sampling:
                    key = case_key(sampling, task)
                    row["sampling"] = dict(
                        case_key=key, draws=[dict(seed=draw_seed(key, 0), prompt="a" * 64, reply="c" * 64)]
                    )
                rows.append(row)
                (folder / f"case-{index:05}.json").write_text(json.dumps(row))
            stats.append(dict(step=step, digest=str(step), **summarize(rows)))
        (path / "evaluation.json").write_text(json.dumps(stats))
        (path / "evaluation-plan.json").write_text(
            json.dumps(
                dict(
                    source=source, tasks=tasks, steps=steps, digests=list(map(str, steps)), sampling=sampling
                )
            )
        )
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

    def test_capped_cases_preserve_success_and_pairing(self):
        a = self.write_panel("a", [0], [0, 1], sampling=schedule(0))
        b = self.write_panel("b", [0], [0, 1], sampling=schedule(0))
        rows = []
        for index, path in enumerate(sorted((a / "step-0").glob("case-*.json"))):
            row = json.loads(path.read_bytes())
            row["truncated"] = index < 3
            rows.append(row)
            path.write_text(json.dumps(row))
        (a / "evaluation.json").write_text(json.dumps([dict(step=0, digest="0", **summarize(rows))]))
        step = compare([a], against=[b], draws=0)["steps"][0]
        self.assertEqual((step["hits"], step["truncated"], step["against"]["equal_success"]), (3, 3, 4))
        self.assertEqual(step["truncated_outcomes"], dict(success=2, unsuccessful=1, unknown=0))
        self.assertEqual(
            step["agents"]["a"]["truncated_outcomes"], dict(success=1, unsuccessful=1, unknown=0)
        )
        self.assertNotIn("truncated_outcomes", step["against"])

    def test_audit_draws_matches_reordered_shards_and_rejects_overlap(self):
        a = self.write_panel("a", [0], [0, 1], sampling=schedule(0))
        b = self.write_panel("b", [0], [1, 0], source="independent", sampling=schedule(0))
        for index, change in enumerate(({"prompt": "b" * 64}, {"reply": "d" * 64}, {"prompt": None})):
            path = b / "step-0" / f"case-{index:05}.json"
            case = json.loads(path.read_bytes())
            case["sampling"]["draws"][0].update(change)
            path.write_text(json.dumps(case))
        stats = compare([a], draws=0, against=[b])["steps"][0]["against"]
        self.assertTrue(stats["same_policy"])
        self.assertEqual(
            (stats["equal_initial_inputs"], stats["unknown_initial_inputs"], stats["equal_initial_pairs"]),
            (2, 1, 1),
        )
        self.assertEqual(sum(a["shared_draws"] for a in stats["agents"].values()), 4)
        self.assertEqual(stats["first_difference"], dict(identical=1, unknown_input=1, reply=1, prompt=1))
        self.assertEqual(
            (stats["equal_success"], stats["identical_prefix_calls"], stats["shared_draws"]), (4, 1, 4)
        )
        with self.assertRaisesRegex(ValueError, "own episodes"):
            compare([a], against=[a])
        c = self.write_panel("c", [0], [2], sampling=schedule(1))
        with self.assertRaisesRegex(ValueError, "different evaluation sampling"):
            compare([a, c])
        with self.assertRaisesRegex(ValueError, "same explicit"):
            compare([a], against=[c])
        case["sampling"]["draws"][0]["seed"] += 1
        path.write_text(json.dumps(case))
        with self.assertRaisesRegex(ValueError, "receipt"):
            compare([a], against=[b])

    def test_malformed_cases_cannot_pass_by_matching_aggregate_totals(self):
        root = self.write_panel("corrupt", [0], [1])
        path = root / "step-0" / "case-00000.json"
        row = json.loads(path.read_bytes())
        # True == 1 in Python, so totals alone cannot validate a stored count.
        for key, bad in (("calls", True), ("seconds", -1), ("success", 0)):
            with self.subTest(key=key):
                path.write_text(json.dumps({**row, key: bad}))
                with self.assertRaisesRegex(ValueError, "case 0: malformed"):
                    compare([root])

    def test_invalid_plan_is_rejected_before_matching_steps(self):
        root = self.write_panel("invalid", [0], [1])
        path = root / "evaluation-plan.json"
        plan = json.loads(path.read_bytes())
        plan["steps"] = [False]
        path.write_text(json.dumps(plan))
        with self.assertRaisesRegex(ValueError, "invalid evaluation plan"):
            compare([root])

    def test_partial_or_wrong_panels_are_not_averaged(self):
        a = self.write_panel("a", [0], [1, 2])
        b = self.write_panel("b", [1], [1, 3])
        c = self.write_panel("c", [1], [1, 2], source="another")
        with self.assertRaisesRegex(ValueError, "same cases"):
            compare([a, b])
        with self.assertRaisesRegex(ValueError, "different source"):
            compare([a, c])
        (a / "step-0" / "case-00000.json").unlink()
        with self.assertRaisesRegex(ValueError, "Missing"):
            compare([a])
