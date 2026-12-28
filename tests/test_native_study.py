"""Archived policies, held-out evaluation inputs and paired native trials. No AReaL."""

import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from recipes.libero.execution_study import job_templates
from roboareal.cli import main
from roboareal.inference.draws import case_key, draw_seed, schedule
from roboareal.rollout.evaluate import committed_policies, summarize
from roboareal.rollout.policies import FILES, NATIVE_PANEL, archive_policy, policy_path, published_policies
from roboareal.rollout.training_report import load_trial
from roboareal.rollout.trial import _digest, model_manifest, option_digests
from roboareal.rollout.trial_compare import compare_trials

from test_training_ledger import SimulatedTrial

SAMPLING = schedule(731)


def adapter(root, text):
    root.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        (root / name).write_text(text)
    return root


class NativeStudyTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.tmp = Path(temp.name).resolve()
        self.model = self.tmp / "model"
        self.model.mkdir()
        (self.model / "config.json").write_text("{}")
        environment = patch.dict(
            os.environ, MODEL=str(self.model), LIBERO_DATA=str(self.tmp), LIBERO_PYTHON="python"
        )
        environment.start()
        self.addCleanup(environment.stop)

    def receipt(self, root, arm, **changes):
        options = job_templates()[arm]["options"]
        task = dict(
            adapter=options["adapter"],
            turn_limit=6,
            episode_timeout=480,
            groups_per_epoch=256,
            adapter_options=option_digests(
                dict(options["adapter_options"], stop_ura_on_terminal=True), libero=True
            ),
        )
        experiment = dict(learning=dict(seed=812), task=task, model=model_manifest(self.model), **changes)
        root.mkdir(parents=True, exist_ok=True)
        (root / "run.json").write_text(
            json.dumps(
                dict(
                    schema=1,
                    experiment=experiment,
                    experiment_sha256=_digest(experiment),
                    source_sha256="s",
                    treatment=dict(arm=arm, execution=options["adapter_options"].get("execution", {})),
                    deployment={},
                )
            )
        )

    def trial(self, arm, *, updates=2, salt=0, gpus=6, wait=0, **changes):
        root = self.tmp / arm
        self.receipt(root, arm, **changes)
        trial = SimulatedTrial(root, gpus=gpus)
        self.addCleanup(trial.close)
        trial.launch()
        trial.now += wait * 10**9
        for version in range(updates):
            trial.update(version, salt=salt)
        trial.finish()
        return trial

    def panel(self, trial, hits, steps=(0, 1, 2)):
        root = trial.root.with_name(trial.root.name + "-panel")
        digests = {0: "0" * 64, **{u.revision: u.weight_sha256 for u in load_trial(trial.root).updates}}
        tasks = [dict(agent="ura", seed=16 + i) for i in range(4)]
        entries = []
        for step, count in zip(steps, hits, strict=True):
            (root / f"step-{step}").mkdir(parents=True)
            rows = []
            for i, task in enumerate(tasks):
                key = case_key(SAMPLING, task)
                rows.append(
                    dict(
                        agent="ura",
                        task=task,
                        digest=digests[step],
                        episode=f"{trial.root.name}-{step}-{i}",
                        success=i < count,
                        reward=float(i < count),
                        calls=1,
                        tools=[],
                        images=2,
                        truncated=False,
                        sampling=dict(
                            case_key=key,
                            draws=[dict(seed=draw_seed(key, 0), prompt="a" * 64, reply="b" * 64)],
                        ),
                    )
                )
                (root / f"step-{step}/case-{i:05}.json").write_text(json.dumps(rows[-1]))
            entries.append(dict(step=step, digest=digests[step], **summarize(rows)))
        (root / "evaluation.json").write_text(json.dumps(entries))
        (root / "evaluation-plan.json").write_text(
            json.dumps(
                dict(
                    source=str(trial.root),
                    steps=steps,
                    tasks=tasks,
                    sampling=SAMPLING,
                    digests=[digests[s] for s in steps],
                    native_panel=NATIVE_PANEL,
                )
            )
        )
        return root

    def test_archive_is_atomic_and_keeps_superseded_weights(self):
        source, root = adapter(self.tmp / "transport", "one"), self.tmp / "trial"
        with (
            patch("roboareal.rollout.policies.sync_checkpoint", side_effect=OSError),
            self.assertRaises(OSError),
        ):
            archive_policy(root, source, 1, "a" * 64)
        self.assertEqual(list((root / "policies").iterdir()), [])
        first = archive_policy(root, source, 1, "a" * 64)
        adapter(source, "two")
        second = archive_policy(root, source, 1, "b" * 64)
        self.assertEqual(archive_policy(root, source, 1, "a" * 64), first)
        self.assertEqual([(p / FILES[1]).read_text() for p in (first, second)], ["one", "two"])

    def test_evaluation_serves_only_current_published_policies(self):
        self.receipt(self.tmp / "integrated", "integrated")
        root = self.tmp / "integrated"
        trial = SimulatedTrial(root)
        self.addCleanup(trial.close)
        trial.launch()
        for version in range(2):
            trial.update(version)
        trial.launch(recovered=1)
        trial.update(1, salt=100)
        policies = {0: "0" * 64, 1: f"{1:064x}", 2: f"{102:064x}"}
        for revision, digest in [*policies.items(), (2, f"{2:064x}")]:
            archive_policy(root, adapter(self.tmp / "transport", digest), revision, digest)
        configuration, bindings, retired = committed_policies(root)
        self.assertEqual({b["revision"]: b["weight_sha256"] for b in bindings}, policies)
        self.assertEqual((Path(bindings[2]["adapter"]) / FILES[1]).read_text(), policies[2])
        self.assertIsNone(retired(2))
        options = configuration["backend_options"]["adapter_options"]
        self.assertNotIn("execution", options)
        self.assertTrue(options["stop_ura_on_terminal"])
        chat = configuration["backend_options"]["chat_options"]
        self.assertEqual(chat.count("--gdn-prefill-backend"), 1)
        self.assertEqual(chat[chat.index("--gdn-prefill-backend") + 1], "triton")
        self.assertEqual(NATIVE_PANEL["gdn_prefill_backend"], "triton")
        self.assertEqual(NATIVE_PANEL["ura_tool_scope"], "episode_robot_mcp_v1")
        self.assertEqual(configuration["agent_generation"], dict(max_new_tokens=1024, context_window=24576))
        self.assertEqual((configuration["seed"], configuration["deployment"]), (812, {}))
        self.assertFalse({"port", "policy_gpu", "render_gpus", "memory_fraction"} & configuration.keys())
        # Lost worker records do not affect policy identity. Lost controller records do.
        trial.worker.close()
        trial.worker.path.unlink()
        self.assertEqual(len(published_policies(root, load_trial(root))), 3)
        policy_path(root, 2, policies[2]).rename(self.tmp / "moved")
        with self.assertRaisesRegex(ValueError, "Revision 2 has no archived"):
            committed_policies(root)
        lines = trial.controller.path.read_bytes().splitlines(keepends=True)
        trial.controller.path.write_bytes(b"".join(lines[:3] + lines[4:]))
        with self.assertRaisesRegex(ValueError, "does not identify"):
            committed_policies(root)

    def test_evaluation_rejects_another_model_or_task(self):
        root = self.trial("reference").root
        (self.model / "config.json").write_text('{"changed": 1}')
        with self.assertRaisesRegex(ValueError, "MODEL differs"):
            committed_policies(root)
        (self.model / "config.json").write_text("{}")
        record = json.loads((root / "run.json").read_text())
        record["experiment"]["task"]["turn_limit"] = 5
        record["experiment_sha256"] = _digest(record["experiment"])
        (root / "run.json").write_text(json.dumps(record))
        with self.assertRaisesRegex(ValueError, "task in this checkout"):
            committed_policies(root)

    def test_matched_trials_report_cost_and_time_to_score(self):
        reference = self.trial("reference", wait=20)
        candidate = self.trial("integrated", salt=100)
        panels = dict(
            reference_panels=[self.panel(reference, (1, 2, 3))],
            candidate_panels=[self.panel(candidate, (1, 3, 3))],
        )
        result = compare_trials(reference.root, candidate.root, target_hits=3, draws=0, **panels)
        text = json.dumps(result, allow_nan=False)
        self.assertNotIn(str(self.tmp), text)
        self.assertEqual(result["withheld"], [])
        self.assertIn("arm", result["treatment_differences"])
        # Each update takes ten seconds, after twenty idle seconds in the reference.
        self.assertEqual(result["updates_per_hour_ratio"], 2)
        self.assertEqual(result["gpu_hours_per_update_ratio"], 2)
        held_out = result["held_out"]
        self.assertEqual([r["training_s"] for r in held_out["reference"]["steps"]], [0, 30, 40])
        self.assertEqual(held_out["candidate"]["first_target"]["step"], 1)
        self.assertEqual(held_out["time_to_target_ratio"], 4)
        self.assertEqual([(r["gained"], r["lost"]) for r in held_out["paired"]], [(0, 0), (1, 0), (0, 0)])
        for target in (1, 4):  # Met before training, and never met.
            other = compare_trials(reference.root, candidate.root, target_hits=target, draws=0, **panels)
            self.assertIsNone(other["held_out"]["time_to_target_ratio"])
        with self.assertRaisesRegex(ValueError, "both trials"):
            compare_trials(reference.root, candidate.root, target_hits=3)
        wrong = panels["candidate_panels"][0] / "evaluation-plan.json"
        wrong.write_text(json.dumps(dict(json.loads(wrong.read_text()), source=str(reference.root))))
        wrong = panels["reference_panels"][0] / "evaluation-plan.json"
        wrong.write_text(json.dumps(dict(json.loads(wrong.read_text()), source=str(candidate.root))))
        with self.assertRaisesRegex(ValueError, "was not evaluated with this trial's published policy"):
            compare_trials(
                reference.root,
                candidate.root,
                draws=0,
                reference_panels=panels["candidate_panels"],
                candidate_panels=panels["reference_panels"],
            )

    def test_equal_gpu_budgets_compare_the_latest_evaluated_policy_not_the_best(self):
        ref = self.trial("reference", wait=20)
        opt = self.trial("integrated", salt=100)
        left, right = self.panel(ref, (1, 2, 3)), self.panel(opt, (1, 4, 2))
        # Six GPUs. The first candidate policy is published exactly at 1/60 GPU hour.
        with redirect_stdout(StringIO()) as output:
            main(
                [
                    "cluster-compare",
                    str(ref.root),
                    str(opt.root),
                    "--reference-panels",
                    str(left),
                    "--candidate-panels",
                    str(right),
                    "--gpu-hours",
                    ".05",
                    ".01",
                    str(1 / 60),
                    ".05",
                    "1",
                    "--draws",
                    "100",
                ]
            )
        held = json.loads(output.getvalue())["held_out"]
        budgets = held["gpu_budgets"]
        self.assertEqual(budgets["withheld"], [])
        self.assertEqual(budgets["requested"], [0.01, 1 / 60, 0.05, 1.0])
        points = budgets["points"]
        self.assertEqual(
            [(p["reference"]["step"], p["candidate"]["step"]) for p in points],
            [(0, 0), (0, 1), (1, 2), (2, 2)],
        )
        self.assertEqual(points[1]["candidate"]["remaining_gpu_hours"], 0)
        self.assertAlmostEqual(points[2]["candidate"]["gpu_hours"], 1 / 30)
        self.assertAlmostEqual(points[2]["candidate"]["remaining_gpu_hours"], 1 / 60)
        self.assertEqual(points[2]["candidate"]["hits"], 2)
        self.assertEqual([p["paired"]["delta_pp"] for p in points], [0, 75, 0, -25])
        self.assertEqual(points[1]["paired"]["seeds"], 4)
        self.assertIn("paired_seed_bootstrap_95_pp", points[1]["paired"])
        self.assertEqual(points[-1]["paired"]["lost"], 1)

    def test_budget_uses_published_cost_after_recovery_and_never_invents_scores(self):
        ref = self.trial("reference")
        opt = self.trial("integrated")
        opt.launch(recovered=1)
        opt.update(1, salt=100)
        opt.finish()
        panels = dict(
            reference_panels=[self.panel(ref, (1, 3), (0, 2))],
            candidate_panels=[self.panel(opt, (1, 4), (0, 2))],
        )
        result = compare_trials(ref.root, opt.root, draws=0, gpu_hours=[0.04, 0.05], **panels)
        first, last = result["held_out"]["gpu_budgets"]["points"]
        # The unevaluated step 1 is affordable. The republished step 2 costs 30s including rollback.
        self.assertEqual((first["reference"]["step"], first["candidate"]["step"]), (2, 0))
        self.assertEqual((last["candidate"]["step"], last["candidate"]["gpu_hours"]), (2, 0.05))
        self.assertNotIn("paired_seed_bootstrap_95_pp", last["paired"])
        for n in [True, -1.0, 0.0, float("nan"), float("inf")]:
            with self.subTest(n=n), self.assertRaisesRegex(ValueError, "positive finite"):
                compare_trials(ref.root, opt.root, gpu_hours=[n], **panels)
        with self.assertRaisesRegex(ValueError, "both trials"):
            compare_trials(ref.root, opt.root, gpu_hours=[1])

    def test_budget_requires_comparable_resources(self):
        ref, opt = self.trial("reference"), self.trial("integrated", gpus=3)
        result = compare_trials(
            ref.root,
            opt.root,
            gpu_hours=[1],
            draws=0,
            reference_panels=[self.panel(ref, (1, 2, 3))],
            candidate_panels=[self.panel(opt, (1, 2, 3))],
        )
        self.assertIn("allocated_gpus", result["withheld"][0])
        self.assertEqual(
            result["held_out"]["gpu_budgets"], dict(requested=[1], withheld=result["withheld"], points=[])
        )

    def test_initial_policy_disagreement_only_withholds_learning_speed(self):
        reference = self.trial("reference")
        candidate = self.trial("integrated", salt=100)
        left, right = self.panel(reference, (1, 2, 3)), self.panel(candidate, (0, 3, 3))
        panels = dict(reference_panels=[left], candidate_panels=[right])
        result = compare_trials(
            reference.root, candidate.root, target_hits=3, draws=0, gpu_hours=[1], **panels
        )
        self.assertIsNotNone(result["updates_per_hour_ratio"])
        held = result["held_out"]
        self.assertTrue(held["paired"][0]["same_policy"])
        self.assertEqual(held["paired"][0]["first_difference"], {"identical": 4})
        self.assertEqual(held["paired"][0]["equal_success"], 3)
        self.assertFalse(held["paired"][1]["same_policy"])
        self.assertIn("success outcomes", held["withheld"][0])
        self.assertEqual(held["gpu_budgets"], dict(requested=[1], withheld=held["withheld"], points=[]))
        self.assertIsNone(held["time_to_target_ratio"])
        plan = right / "evaluation-plan.json"
        changed = json.loads(plan.read_text())
        changed["native_panel"]["libero_arm"] = "integrated"
        plan.write_text(json.dumps(changed))
        with self.assertRaisesRegex(ValueError, "reference simulator"):
            compare_trials(reference.root, candidate.root, draws=0, **panels)

    def test_panels_cannot_be_swapped_even_if_every_weight_matches(self):
        left, right = self.trial("reference"), self.trial("integrated")
        panels = [self.panel(t, (1, 2, 3)) for t in (left, right)]
        with self.assertRaisesRegex(ValueError, "Panel source"):
            compare_trials(left.root, right.root, reference_panels=panels[1:], candidate_panels=panels[:1])
        plan = panels[0] / "evaluation-plan.json"
        data = json.loads(plan.read_text())
        plan.write_text(json.dumps(dict(data, source="/old/location", initial_launch=left.name)))
        self.assertIn(
            "held_out",
            compare_trials(
                left.root, right.root, draws=0, reference_panels=panels[:1], candidate_panels=panels[1:]
            ),
        )

    def test_crashed_launch_cannot_support_a_speedup_after_recovery(self):
        left, right = self.trial("reference"), self.trial("integrated")
        path = right.controller.path
        path.write_bytes(b"".join(path.read_bytes().splitlines(keepends=True)[:-1]))
        right.launch(recovered=2)
        right.finish()
        result = compare_trials(left.root, right.root)
        self.assertIn("candidate has an incomplete launch duration", result["withheld"])
        self.assertIsNone(result["updates_per_hour_ratio"])
        self.assertIsNone(result["gpu_hours_per_update_ratio"])

    def test_ratios_are_withheld_or_refused(self):
        reference = self.trial("reference", updates=1)
        candidate = self.trial("integrated", gpus=2)
        candidate.launch(recovered=2)
        result = compare_trials(reference.root, candidate.root)
        self.assertEqual(
            result["withheld"],
            ["candidate did not finish", "launches differ in allocated_gpus", "update counts differ"],
        )
        self.assertIsNone(result["updates_per_hour_ratio"])
        self.assertEqual((result["reference"]["updates"], result["candidate"]["updates"]), (1, 2))
        idle = [self.trial(arm, updates=0) for arm in ("whole", "physics")]
        result = compare_trials(idle[0].root, idle[1].root)
        self.assertEqual(
            (result["withheld"], result["updates_per_hour_ratio"]), (["no published updates"], None)
        )
        with self.assertRaisesRegex(ValueError, "itself"):
            compare_trials(reference.root, reference.root)
        self.receipt(candidate.root, "integrated", extra=1)
        with self.assertRaisesRegex(ValueError, "different experiments. Changed settings: extra"):
            compare_trials(reference.root, candidate.root)

    def test_recovered_time_includes_discarded_work(self):
        self.receipt(self.tmp / "reference", "reference")
        trial = SimulatedTrial(self.tmp / "reference")
        self.addCleanup(trial.close)
        trial.launch()
        for version in range(2):
            trial.update(version)
        trial.now += 3600 * 10**9  # Idle time between launches is not training time.
        trial.launch(recovered=1)
        trial.update(1, salt=5)
        self.assertEqual([u.active_s for u in load_trial(trial.root).updates], [10, 30])

    def test_smoke_check_exit_status(self):
        trial = self.trial("integrated")
        with redirect_stdout(StringIO()):
            main(["cluster-report", str(trial.root), "--require-updates", "2"])
        with redirect_stdout(StringIO()), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            main(["cluster-report", str(trial.root), "--require-updates", "-1"])
        trial.launch(recovered=2)
        trial.finish("failed", error="TimeoutError")
        for root, message in [
            (trial.root, "last launch is failed with TimeoutError; 2 of 3 updates"),
            (self.model, "no group accounting"),
        ]:
            with (
                redirect_stdout(StringIO()),
                redirect_stderr(StringIO()) as output,
                self.assertRaises(SystemExit) as end,
            ):
                main(["cluster-report", str(root), "--require-updates", "3"])
            self.assertEqual(end.exception.code, 1)
            self.assertIn(message, output.getvalue())

    def test_compare_command(self):
        roots = [self.trial(arm).root for arm in ("reference", "integrated")]
        with redirect_stdout(StringIO()) as output:
            main(["cluster-compare", *map(str, roots)])
        result = json.loads(output.getvalue())
        self.assertEqual((result["updates_per_hour_ratio"], result["candidate"]["arm"]), (1, "integrated"))


if __name__ == "__main__":
    unittest.main()
