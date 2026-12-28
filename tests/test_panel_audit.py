import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from roboareal.inference.draws import case_key, draw_seed, schedule
from roboareal.rollout.evaluate import summarize
from roboareal.rollout.panel_audit import finalize_panel, inspect_panel, resume_prefix


class PanelAuditTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.write_panel()

    def write_panel(self, sampling=None, legacy=False):
        tasks = [dict(agent="a", prompt=f"secret-{i}") for i in range(3)]
        steps, digests, entries = [0, 4], ["a" * 64, "b" * 64], []
        for step, digest in zip(steps, digests):
            rows = []
            for i, task in enumerate(tasks):
                row = dict(
                    task=task,
                    digest=digest,
                    agent="a",
                    reward=0.5,
                    success=None,
                    truncated=None,
                    calls=1,
                    images=2,
                    tools=["secret-tool"],
                    episode=f"secret-{step}-{i}",
                )
                if not legacy:
                    row["seconds"] = i + 0.5
                if sampling:
                    key = case_key(sampling, task)
                    tail = dict(
                        reason="input_tokens", draw=1, sampling_seed=draw_seed(key, 1), captured_at_ns=5
                    )
                    row["sampling"] = dict(
                        case_key=key,
                        draws=[dict(seed=draw_seed(key, 0), prompt=None, reply="c" * 64)],
                        rejected_after_terminal=[tail],
                        terminal_ns=4,
                    )
                rows.append(row)
                self.case(step, i).parent.mkdir(exist_ok=True)
                self.case(step, i).write_text(json.dumps(row))
            entries.append(
                dict(
                    step=step, digest=digest, **summarize(rows), **({} if legacy else {"recovered_cases": 0})
                )
            )
        self.store("evaluation.json", entries)
        self.store(
            "evaluation-plan.json",
            dict(
                source="secret",
                tasks=tasks,
                steps=steps,
                digests=digests,
                **({"sampling": sampling} if sampling else {}),
            ),
        )

    def case(self, step, index):
        return self.root / f"step-{step}" / f"case-{index:05}.json"

    def store(self, name, value):
        (self.root / name).write_text(json.dumps(value))

    def edit(self, step, index, **changes):
        path = self.case(step, index)
        path.write_text(json.dumps(dict(json.loads(path.read_bytes()), **changes)))

    def snapshot(self):
        return {p: p.read_bytes() for p in self.root.rglob("*") if p.is_file()}

    def test_complete_panel_is_private_and_unchanged(self):
        self.write_panel(sampling=schedule(0))
        before = self.snapshot()
        result = inspect_panel(self.root)
        self.assertEqual(before, self.snapshot())
        self.assertTrue(result["complete"])
        step = result["steps"][1]
        self.assertEqual((step["draws"], step["rejected_after_terminal"]), (3, 3))
        self.assertEqual(step["slowest"], dict(index=2, seconds=2.5))
        text = json.dumps(result, allow_nan=False)
        self.assertNotIn("secret", text)
        self.assertNotIn(str(self.root), text)

    def test_legacy_optional_fields(self):
        self.write_panel(legacy=True)
        result = inspect_panel(self.root)
        self.assertTrue(result["complete"])
        self.assertIsNone(result["steps"][0]["slowest"])
        self.assertIsNone(result["steps"][0]["draws"])

    def test_partial_panel_separates_missing_invalid_and_recovered(self):
        self.case(0, 0).unlink()
        self.case(0, 1).write_text("{")
        for i in (0, 2):
            self.store(f"step-0/attempt-failed-{i:05}.json", {"index": i, "error": "OSError"})
        result = inspect_panel(self.root)
        step = result["steps"][0]
        self.assertFalse(result["complete"] or result["rebuildable"] or step["complete"])
        self.assertEqual((step["missing"], step["valid_cases"], step["summary"]), ([0], 1, "unverified"))
        self.assertEqual(step["invalid"], [dict(index=1, reason="unreadable")])
        self.assertEqual(step["failures"], dict(recovered=[2], unresolved=[0]))
        self.assertTrue(result["steps"][1]["complete"])

    def test_malformed_rows(self):
        original = self.case(0, 1).read_bytes()
        for change in (
            dict(success=1),
            dict(reward=float("nan")),
            dict(reward=True),
            dict(reward="1"),
            dict(seconds=-1),
            dict(seconds=None),
            dict(calls=1.5),
            dict(tools=[{}]),
            dict(episode=""),
            dict(task={}),
            dict(digest="b" * 64),
            dict(sampling={"draws": []}),
        ):
            with self.subTest(change=change):
                self.edit(0, 1, **change)
                step = inspect_panel(self.root)["steps"][0]
                self.assertEqual([r["index"] for r in step["invalid"]], [1])
                self.case(0, 1).write_bytes(original)
        self.assertTrue(inspect_panel(self.root)["complete"])

    def test_duplicate_episodes_across_steps_and_extra_cases(self):
        self.edit(4, 2, episode="secret-0-1")
        steps = inspect_panel(self.root)["steps"]
        self.assertEqual(
            [s["invalid"] for s in steps], [[dict(index=i, reason="duplicate_episode")] for i in (1, 2)]
        )
        self.write_panel()
        self.case(0, 3).write_text("{}")
        step = inspect_panel(self.root)["steps"][0]
        self.assertEqual((step["extra_case_files"], step["complete"]), (1, False))

    def test_summaries_are_checked_separately_from_cases(self):
        entries = json.loads((self.root / "evaluation.json").read_bytes())
        wrong = [dict(entries[0], mean_reward=1), entries[1]]
        for stored, state, first in (
            (wrong, "complete", "mismatch"),
            (entries[:1], "partial", "match"),
            (entries + [dict(entries[0], step=9)], "unexpected", "match"),
            ({}, "invalid", "missing"),
        ):
            with self.subTest(state=state, first=first):
                self.store("evaluation.json", stored)
                result = inspect_panel(self.root)
                self.assertEqual((result["summaries"], result["steps"][0]["summary"]), (state, first))
                self.assertEqual((result["complete"], result["rebuildable"]), (False, True))
        (self.root / "evaluation.json").unlink()
        self.assertEqual(inspect_panel(self.root)["summaries"], "missing")

    def test_unusable_plan_is_rejected(self):
        self.store("evaluation-plan.json", dict(tasks=[{}], steps=[0, 0], digests=["a", "b"]))
        with self.assertRaisesRegex(ValueError, "plan"):
            inspect_panel(self.root)

    def test_resume_prefix_checks_rows_before_resampling(self):
        stored = json.loads((self.root / "evaluation.json").read_bytes())
        self.store("evaluation.json", stored[:1])
        self.assertEqual(resume_prefix(self.root), stored)
        self.case(4, 1).unlink()
        self.assertEqual(resume_prefix(self.root), stored[:1])
        self.edit(4, 2, reward=True)
        with self.assertRaisesRegex(ValueError, "panel-status"):
            resume_prefix(self.root)

    def orphan(self, sid, digest="b" * 64, reward=0.5):
        folder = self.root / "step-4" / sid
        (folder / "gateway").mkdir(parents=True)
        task = json.loads((self.root / "evaluation-plan.json").read_bytes())["tasks"][1]
        self.store(
            folder / "episode.json",
            dict(
                identity=sid,
                case=json.dumps(task),
                policy_version="b" * 16,
                agent="a",
                metrics=dict(success=None, truncated=None),
                turns=["one"],
                image_counts=[2],
                reward=0.5,
                tool_calls=["secret-tool"],
                wall_seconds=1.5,
            ),
        )
        self.store(
            folder / "gateway/sessions.json",
            dict(
                sessions=[
                    dict(session_id=sid, kind="agent", status="closed", policy=dict(weight_sha256=digest))
                ]
            ),
        )
        self.store(
            folder / "gateway/resource-trace.jsonl",
            dict(kind="session.finalize", session_id=sid, reward=reward),
        )

    @unittest.skipUnless(os.name == "posix", "requires fcntl lock")
    def test_finalized_episode_recovered_without_resampling(self):
        original = json.loads(self.case(4, 1).read_bytes())
        self.case(4, 1).unlink()
        self.orphan(original["episode"])
        before = self.snapshot()
        status = inspect_panel(self.root)
        self.assertEqual(status["steps"][1]["recoverable_cases"], [1])
        self.assertFalse(status["complete"])
        self.assertEqual(self.snapshot(), before)
        self.assertTrue(finalize_panel(self.root)["complete"])
        self.assertEqual(
            json.loads(self.case(4, 1).read_bytes()), dict(original, recovered_from_episode=True)
        )

    def test_unverified_or_ambiguous_scores_never_resample(self):
        self.case(4, 1).unlink()
        for sid, kwargs in [("a", dict(reward=0)), ("b", dict(digest="b" * 16 + "f" * 48)), ("c", {})]:
            with self.subTest(sid=sid):
                self.orphan(sid, **kwargs)
                if sid == "c":
                    self.orphan("d")
                with self.assertRaisesRegex(ValueError, "panel-status"):
                    resume_prefix(self.root)
                self.assertFalse(self.case(4, 1).exists())
                (self.root / "step-4" / sid / "episode.json").unlink()

    @unittest.skipUnless(os.name == "posix", "requires fcntl lock")
    def test_finalize_rebuilds_only_missing_summaries(self):
        from roboareal.backends.journal import RunJournal

        stored = json.loads((self.root / "evaluation.json").read_bytes())
        self.store("evaluation.json", stored[:1])
        with RunJournal(self.root).lock(), self.assertRaises(RuntimeError):
            finalize_panel(self.root)
        self.assertTrue(finalize_panel(self.root)["complete"])
        self.assertEqual(json.loads((self.root / "evaluation.json").read_bytes()), stored)
        snapshot = self.snapshot()
        self.assertTrue(finalize_panel(self.root)["complete"])
        self.assertEqual(self.snapshot(), snapshot)
        self.store("evaluation.json", [dict(stored[0], hits=123)])
        with self.assertRaises(ValueError):
            finalize_panel(self.root)
        (self.root / "evaluation.json").unlink()
        self.case(4, 1).unlink()
        with self.assertRaises(ValueError):
            finalize_panel(self.root)
        self.assertFalse((self.root / "evaluation.json").exists())


if __name__ == "__main__":
    unittest.main()
