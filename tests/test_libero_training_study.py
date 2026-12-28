import json
import os
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from examples.blackbox_agent.libero_transfer import BowlTransfer
from recipes.libero.training_study import ARMS, SEEDS, STEPS, launch, make_plan, report
from roboareal.backends.journal import RunJournal, read_json
from roboareal.backends.publication import binding_path, make_binding
from roboareal.cli import job_plan
from roboareal.inference.draws import case_key, draw_seed
from roboareal.rollout.evaluate import summarize


def write(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record), encoding="utf-8")


class TrainingStudyTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve() / "study"
        with patch.dict(
            os.environ,
            MODEL=tmp.name,
            TRAIN_GPU="0",
            POLICY_GPU="1",
            LIBERO_DATA=tmp.name,
            LIBERO_PYTHON="python",
        ):
            self.plan = make_plan(self.root, 812, 731, 42)
        self.assertFalse(self.root.exists())

    def test_launch_failure_stops_pair_and_resume_checks_plan(self):
        with patch("subprocess.run", side_effect=subprocess.CalledProcessError(1, "train")) as call:
            with self.assertRaises(subprocess.CalledProcessError):
                launch(self.root, self.plan)
            self.assertEqual(call.call_count, 1)
            self.assertIn("train", call.call_args.args[0])
            with self.assertRaisesRegex(ValueError, "original"):
                launch(self.root, dict(self.plan, target_hits=43), resume=True)
            (self.root / "reference").mkdir()
            with self.assertRaises(subprocess.CalledProcessError):
                launch(self.root, self.plan, resume=True)
            self.assertIn("--resume", call.call_args.args[0])
        self.assertFalse((self.root / "fused.json").exists())

    def test_reverse_order_runs_identical_held_out_schedule(self):
        commands = []

        def record(command, check):
            self.assertTrue(check)
            commands.append(command[3:])
            if command[3] == "train":
                job = read_json(Path(command[5]))
                write(Path(job["output"]) / "result.json", dict(status="completed"))

        with patch("subprocess.run", side_effect=record):
            launch(self.root, dict(self.plan, order=list(reversed(ARMS))))
        self.assertEqual([c[0] for c in commands], ["train", "verify", "evaluate"] * 2)
        first, second = commands[2], commands[5]
        self.assertEqual(Path(first[1]).name, "fused")
        self.assertEqual(Path(second[1]).name, "reference")
        self.assertEqual(first[4:], second[4:])
        self.assertEqual(first[first.index("--sampling-seed") + 1], "731")
        self.assertEqual(
            first[first.index("--seeds") + 1 : first.index("--sampling-seed")], list(map(str, range(16, 50)))
        )

    def _run(self, arm, interval, hits):
        root = self.root / arm
        root.mkdir(parents=True)
        job = self.plan["jobs"][arm]
        _, args = job_plan(job)
        config = dict(
            job["training"],
            model=args.model,
            output=str(root),
            environment=args.environment,
            backend_options=args.backend_options,
            train_config=args.train_config,
        )
        journal = RunJournal(root)
        previous = make_binding("v0", 0, "0" * 64, root)
        journal.initialize(previous, config)
        digests = [previous["weight_sha256"]]
        for step in range(1, 37):
            digest = f"{step + (100 if arm == 'fused' else 0):064x}"
            digests.append(digest)
            active = make_binding(f"v{step}", step, digest, root)
            write(binding_path(journal.registry, active["alias"]), active)
            now = (step * interval + 10) * 10**9
            folder = journal.groups / f"{step:04}"
            admission = dict(group=step, policy=previous, admitted_ns=now - interval * 10**9)
            write(folder / "admission.json", admission)
            write(
                folder / "rollouts.json",
                dict(
                    admission,
                    completed_ns=now - 500,
                    episodes=[dict(turns=[f"private-{step}-{i}"]) for i in range(3)],
                ),
            )
            write(
                journal.checkpoint(step) / "native-update.json",
                dict(
                    group=step,
                    lag=0,
                    logp_mae=0,
                    source_revision=step - 1,
                    behavior_revision=step - 1,
                    parameter_sha256_after=digest,
                    behavior_sha256=previous["weight_sha256"],
                    masks=dict(turns=3, response_tokens=12, trained_tokens=10),
                    training_started_ns=now - 400,
                    optimizer_finished_ns=now - 200,
                    publication=dict(
                        previous=previous,
                        active=active,
                        publish_started_ns=now - 100,
                        routing_committed_ns=now,
                    ),
                ),
            )
            previous = active
        write(journal.registry / "active.json", dict(alias=previous["alias"]))
        write(root / "result.json", dict(status="completed", final=previous))
        panel = self.root / f"{arm}-panel"
        tasks = BowlTransfer(None, args.backend_options["adapter_options"]).evaluation_tasks(SEEDS)
        sampling = self.plan["sampling"]
        write(
            panel / "evaluation-plan.json",
            dict(
                source=str(root),
                steps=STEPS,
                tasks=tasks,
                agent_workspace=str(self.root / "cases"),
                sampling=sampling,
                digests=[digests[s] for s in STEPS],
            ),
        )
        entries = []
        for step, count in zip(STEPS, hits, strict=True):
            rows = []
            for i, task in enumerate(tasks):
                key = case_key(sampling, task)
                row = dict(
                    agent=task["agent"],
                    task=task,
                    digest=digests[step],
                    episode=f"{arm}-{step}-{i}",
                    success=i < count,
                    reward=float(i < count),
                    calls=1,
                    tools=[],
                    images=2,
                    truncated=False,
                    sampling=dict(
                        case_key=key, draws=[dict(seed=draw_seed(key, 0), prompt="a" * 64, reply="b" * 64)]
                    ),
                )
                write(panel / f"step-{step}/case-{i:05}.json", row)
                rows.append(row)
            entries.append(dict(step=step, digest=digests[step], **summarize(rows)))
        write(panel / "evaluation.json", entries)

    def test_matched_curves_include_rejections_and_first_observed_hit(self):
        self._run("reference", 2, [32, 39, 46, 40])
        self._run("fused", 1, [41, 42, 40, 43])
        late = self.root / "fused/groups/0037"
        write(late / "admission.json", dict(group=37, admitted_ns=45 * 10**9))
        write(late / "discard.json", dict(checked_ns=50 * 10**9, reason="stale"))
        result = report(self.root, self.plan, draws=0)
        self.assertNotIn(str(self.root), json.dumps(result))
        self.assertEqual(result["updates_per_hour_ratio"], 72 / 40)
        self.assertEqual(result["target_speedup"], 48 / 12)
        self.assertEqual(result["reference"]["first_target"]["step"], 24)
        fused = result["fused"]
        self.assertAlmostEqual(fused["allocated_gpu_hours"], 2 * 40 / 3600)
        self.assertEqual(fused["trained_tokens"], 360)
        self.assertEqual(fused["trained_tokens_s"], 9)
        self.assertEqual(fused["lag"], {"0": 36})
        self.assertEqual(fused["steps"][1]["gained"], 1)
        self.assertEqual(fused["steps"][1]["against"]["gained"], 3)
        for target in (40, 45):
            alternate = report(self.root, dict(self.plan, target_hits=target), draws=0)
            self.assertIsNone(alternate["target_speedup"])
        self.assertIsNone(alternate["fused"]["first_target"])

    def test_integrated_reuses_only_a_complete_matching_reference(self):
        write(self.root / "study.json", self.plan)
        write(self.root / "reference.json", self.plan["jobs"]["reference"])
        self._run("reference", 2, [36, 44, 54, 51])
        with patch.dict(
            os.environ,
            MODEL=str(self.root.parent),
            TRAIN_GPU="0",
            POLICY_GPU="1",
            LIBERO_DATA=str(self.root.parent),
            LIBERO_PYTHON="python",
        ):
            with self.assertRaisesRegex(ValueError, "original reference"):
                make_plan(self.root, 812, 732, 42, add_integrated=True)
            self.plan = make_plan(self.root, 812, 731, 42, add_integrated=True)
            case = self.root / "reference-panel/step-36/case-00046.json"
            data = read_json(case)
            case.unlink()
            with self.assertRaisesRegex(ValueError, "Missing"):
                make_plan(self.root, 812, 731, 42, add_integrated=True)
            write(case, data)
        options = self.plan["jobs"]["integrated"]["options"]
        self.assertTrue(options["adapter_options"]["execution"]["bundle_reads"])
        self.assertTrue(options["transition_options"]["share_views"])
        original = (self.root / "study.json").read_bytes()
        with patch("subprocess.run") as run:
            run.side_effect = [None, subprocess.CalledProcessError(1, "train")]
            with self.assertRaises(subprocess.CalledProcessError):
                launch(self.root, self.plan)
            verify, train = [call.args[0][3:] for call in run.call_args_list]
            self.assertEqual(verify, ["verify", "--all", str(self.root / "reference")])
            self.assertEqual(train[:3], ["train", "--config", str(self.root / "integrated.json")])
        self.assertEqual(original, (self.root / "study.json").read_bytes())
        self.assertEqual(read_json(self.root / "study-integrated.json"), self.plan)
        self._run("integrated", 1, [36, 43, 50, 52])
        with patch("subprocess.run") as run:
            launch(self.root, self.plan, resume=True)
            self.assertEqual([c.args[0][3] for c in run.call_args_list], ["verify", "verify", "evaluate"])
            self.assertIn(str(self.root / "integrated-panel"), run.call_args.args[0])
        result = report(self.root, self.plan, draws=0)
        self.assertEqual(result["integrated"]["steps"][-1]["hits"], 52)
        self.assertNotIn("fused", result)

    def test_reject_stale_panel_incomplete_run_and_invalid_clock(self):
        self._run("reference", 1, [30] * 4)
        plan = self.root / "reference-panel/evaluation-plan.json"
        original = read_json(plan)
        for mutation in (
            dict(source="other"),
            dict(digests=original["digests"][::-1]),
            dict(tasks=original["tasks"][:-1]),
            dict(agent_workspace="other"),
        ):
            write(plan, dict(original, **mutation))
            with self.assertRaisesRegex(ValueError, "Evaluation plan"):
                report(self.root, self.plan)
        write(plan, original)
        step = self.root / "reference/checkpoints/v2/native-update.json"
        record = read_json(step)
        record["publication"]["routing_committed_ns"] = 1
        write(step, record)
        with self.assertRaisesRegex(ValueError, "clock"):
            report(self.root, self.plan)
        write(self.root / "reference/result.json", dict(status="budget_exhausted"))
        with self.assertRaisesRegex(ValueError, "completed"):
            report(self.root, self.plan)
