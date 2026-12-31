"""The one-command native study across real processes, with injected failures. No AReaL or GPU."""

import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import native_study_fakes as fakes
from recipes.libero import devices, native_study
from roboareal.rollout.training_report import training_report

GPUS = ("5", "1", "2", "0", "4", "3")
TARGET = ("--target-hits", "6")


def wait_for(condition, seconds=30):
    deadline = time.monotonic() + seconds
    while not condition():
        if time.monotonic() > deadline:
            raise TimeoutError
        time.sleep(0.02)


@unittest.skipUnless(sys.platform.startswith("linux"), "requires Linux process and device locks")
class StudyCase(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.tmp = Path(temp.name).resolve()
        self.root, self.locks = self.tmp / "study", self.tmp / "locks"
        for name in ("model", "bin", "locks"):
            (self.tmp / name).mkdir()
        self.model = self.tmp / "model/config.json"
        self.model.write_text("{}")
        tool = self.tmp / "bin/nvidia-smi"
        tool.write_text(fakes.SMI.format(python=sys.executable))
        tool.chmod(0o755)
        self.smi(host="a")
        self.script()
        env = patch.dict(
            os.environ,
            MODEL=str(self.model.parent),
            LIBERO_DATA=str(self.tmp),
            LIBERO_PYTHON="python",
            FAKE_SMI=str(self.tmp / "smi.json"),
            FAKE_SCRIPT=str(self.tmp / "script.json"),
            PATH=f"{self.tmp / 'bin'}{os.pathsep}{os.environ.get('PATH', os.defpath)}",
        )
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop("CUDA_VISIBLE_DEVICES", None)

    def smi(self, **state):
        (self.tmp / "smi.json").write_text(json.dumps(state))

    def script(self, **actions):
        (self.tmp / "script.json").write_text(
            json.dumps({k.replace("__", " ").replace("_", "-"): v for k, v in actions.items()})
        )

    def calls(self):
        log = self.tmp / "script.log"
        rows = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
        log.unlink(missing_ok=True)
        return rows

    def names(self):
        return [" ".join(row[:2]) for row in self.calls()]

    def main(self, *args, gpus=GPUS, status=0):
        output, error = StringIO(), StringIO()
        code = 0
        with fakes.boundaries(self.locks), redirect_stdout(output), redirect_stderr(error):
            try:
                native_study.main([str(self.root), *(["--gpus", *gpus, *TARGET] if gpus else []), *args])
            except SystemExit as end:
                code = end.code
        self.assertEqual(code, status, error.getvalue())
        self.error = error.getvalue()
        return json.loads(output.getvalue()) if output.getvalue() else None

    def background(self, *args):
        """The study as its own process, so that signals reach the real handlers."""
        process = subprocess.Popen(
            [
                sys.executable,
                fakes.__file__,
                "study",
                str(self.locks),
                str(self.root),
                "--gpus",
                *GPUS,
                *TARGET,
                "--run",
                *args,
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        self.addCleanup(process.communicate)
        self.addCleanup(lambda: process.poll() is None and process.kill())
        ready = self.tmp / "script.ready"
        wait_for(ready.exists)
        pid = json.loads(ready.read_text())
        ready.unlink()
        return process, pid

    def trial(self, name):
        return self.root / native_study.TRIALS / name


class PairedStudyTests(StudyCase):
    def test_kernel_import_failure_blocks_launch_and_is_not_cached(self):
        study = native_study.Study(self.root, [0, 1])
        with patch.object(
            subprocess,
            "run",
            side_effect=[
                subprocess.CompletedProcess([], 1),
                subprocess.TimeoutExpired([], 300),
                subprocess.CompletedProcess([], 0),
            ],
        ) as run:
            self.assertIn("kernel", study._server_problems()[0])
            self.assertIn("timed out", study._server_problems()[0])
            self.assertEqual(
                study._server_problems([devices.Gpu(0, "gpu", "NVIDIA H100 80GB HBM3", "v", 0, ())]), []
            )
            self.assertIn("--hopper", run.call_args.args[0])
            self.assertEqual(study._server_problems(), [])
            self.assertEqual(run.call_count, 3)
            self.assertEqual(run.call_args.kwargs["env"]["CUDA_VISIBLE_DEVICES"], "")
        with patch.object(native_study.Study, "_server_problems", return_value=["kernel ABI mismatch"]):
            self.main("--run", status=1)
            self.assertIn("kernel ABI mismatch", self.error)
            self.assertFalse(self.root.exists())

    def test_seven_gpu_profile_does_not_sample_during_preview(self):
        with patch.object(native_study, "device_samples") as sample:
            plan = self.main("--profile-gpus", gpus=(*GPUS, "6"))
        sample.assert_not_called()
        self.assertTrue(plan["ready"])
        self.assertIn("libero-7gpu.yaml", plan["commands"][0])
        self.assertFalse(self.root.exists())

    def test_gpu_sampling_only_wraps_new_training_attempts(self):
        with patch.object(native_study, "device_samples") as sample:
            result = self.main("--run", "--profile-gpus", gpus=(*GPUS, "6"))
            self.assertTrue(result["study"]["profile_gpus"])
            self.main("--run", "--profile-gpus", gpus=(*GPUS, "6"))
        self.assertEqual(
            [call.args[0].name for call in sample.call_args_list],
            ["smoke-1.gpu", "reference-1.gpu", "integrated-1.gpu"],
        )
        self.assertEqual(sample.return_value.__exit__.call_count, 3)

    def test_plan_is_visible_and_touches_nothing(self):
        plan = self.main()
        self.assertTrue(plan["ready"])
        self.assertEqual(
            plan["budget"]["reference"], dict(updates=6, trained_episodes=144, held_out_cases=48)
        )
        self.assertEqual(plan["budget"]["smoke"]["updates"], 3)
        self.assertEqual(len(plan["commands"]), 6)
        self.assertIn("libero-6gpu.yaml", plan["commands"][0])
        self.smi(host="a", pids={"4": [123]}, used={"5": 9000})
        plan = self.main(status=1)
        self.assertEqual(len([b for b in plan["blockers"] if "GPU" in b]), 2)
        self.assertIn("123", json.dumps(plan["blockers"]))
        self.main("--run", status=1)
        self.assertIn("PIDs 123", self.error)
        self.smi(error="driver mismatch")
        self.assertIn("driver mismatch", self.main(status=1)["blockers"][0])
        self.main("--run", status=1)
        self.assertEqual(
            (self.names(), self.root.exists(), list(self.locks.iterdir()) != []), ([], False, True)
        )

    def test_external_input_drift_blocks_a_stage_on_the_same_host(self):
        study = native_study.Study(self.root, [0])
        with fakes.boundaries(self.locks):
            gpus = devices.inspect([0])
            plan, blockers = study.describe(gpus, ())
            self.assertEqual(blockers, [])
            with patch.object(
                native_study, "fingerprint_inputs", return_value=({"demonstrations": "b" * 64}, [])
            ):
                with self.assertRaisesRegex(native_study.StudyError, "external_inputs.demonstrations"):
                    study._verify(plan, gpus)
            self.assertFalse(self.root.exists())

    def test_invalid_choices_are_refused(self):
        self.main("--integrated-first", "--status", gpus=None, status=2)
        self.main("--frozen-inputs", "--report", gpus=None, status=2)
        self.main("--pack-prefix-calls", "--status", gpus=None, status=2)
        self.main("--reuse-train-logp", "--status", gpus=None, status=2)
        self.main("--status", status=2)
        self.main("--status", "--report", gpus=None, status=2)
        self.main("--status", gpus=None, status=1)
        self.assertIn("holds no study", self.error)
        for gpus, args in [
            (("0", "1", "2"), ()),
            (("0", "0"), ()),
            (("0", "1"), ("--target-hits", "69")),
            (("0", "1"), ("--eval-port", "0")),
            (("0", "1"), ("--new-attempt", "reference")),
            (None, ()),
            (("0", "1"), ("--report",)),
        ]:
            with self.subTest(gpus=gpus, args=args):
                code = 2 if gpus is None or args and args[0] in ("--new-attempt", "--report") else 1
                self.main(*args, gpus=gpus, status=code)
        with patch.dict(os.environ, CUDA_VISIBLE_DEVICES="0,1"):
            self.main(gpus=("1", "2"), status=1)
            self.assertIn("outside CUDA_VISIBLE_DEVICES", self.error)
        with patch.dict(os.environ, MODEL=""):
            self.main(status=1)
            self.assertIn("Set MODEL", self.error)
        self.root.mkdir()
        (self.root / "notes").touch()
        self.main("--run", status=1)
        self.assertIn("holds no study", self.error)
        self.assertEqual(self.names(), [])

    def test_complete_study_is_idempotent_and_reports_offline(self):
        result = self.main("--run")
        calls = self.calls()
        self.assertEqual(
            [" ".join(row[:2]) for row in calls],
            [
                "cluster smoke-1",
                "evaluate smoke-1",
                "cluster reference-1",
                "cluster integrated-1",
                "evaluate reference-1",
                "evaluate integrated-1",
            ],
        )
        self.assertEqual(
            [row[2] for row in calls], [",".join(GPUS), "5", ",".join(GPUS), ",".join(GPUS), "5", "5"]
        )
        left, right = (row[3][2:] for row in calls[2:4])
        self.assertEqual(
            {a for a, b in zip(left, right, strict=True) if a != b},
            {"trial_name=reference-1", "train_dataset.path=libero-reference.json"},
        )
        self.assertEqual((result["withheld"], result["updates_per_hour_ratio"]), ([], 1))
        self.assertEqual(result["held_out"]["reference"]["first_target"]["step"], 2)
        self.assertEqual(result["study"]["discarded_attempts"], [])
        self.assertEqual(result["study"]["prox_logp_method"], "recompute")
        self.assertFalse(result["study"]["frozen_inputs"])
        self.assertFalse(result["study"]["pack_prefix_calls"])
        self.assertEqual(result["study"]["external_inputs"], {"demonstrations": "a" * 64})
        self.assertNotIn(str(self.tmp), json.dumps(result))

        before = {p: p.read_bytes() for p in self.root.rglob("*") if p.is_file()}
        self.smi(host="a", pids={"0": [77]})  # Nothing is left that needs a GPU.
        self.assertEqual(self.main("--run"), result)
        with patch.dict(os.environ, {"PATH": ""}, clear=True):
            status = self.main("--status", gpus=None)
            self.assertTrue(status["stages_complete"])
            self.assertTrue(status["comparison_saved"])
            self.assertEqual(status["gpus"], 6)
            self.assertEqual(status["prox_logp_method"], "recompute")
            self.assertEqual([r["state"] for r in status["stages"]], ["complete"] * 6)
            self.assertEqual([r["valid_cases"] for r in status["stages"] if "valid_cases" in r], [4, 48, 48])
            self.assertNotIn(str(self.tmp), json.dumps(status))
            self.assertEqual(self.main("--report", gpus=None), result)
        self.assertEqual(self.names(), [])
        self.assertEqual({p: p.read_bytes() for p in self.root.rglob("*") if p.is_file()}, before)

        self.main("--run", "--training-seed", "813", status=1)
        self.assertIn("Changed: training_seed", self.error)
        self.main("--run", "--reuse-train-logp", status=1)
        self.assertIn("Changed: prox_logp_method", self.error)
        self.main("--run", "--new-attempt", "reference", status=1)
        self.assertIn("Only an unusable attempt", self.error)
        self.smi(host="b")
        self.main("--run", status=1)
        self.assertIn("Changed: gpus", self.error)
        with patch.object(native_study, "source_digest", return_value="other"):
            self.smi(host="a")
            self.main("--run", status=1)
        self.assertIn("Changed: source_sha256", self.error)
        case = self.root / "panels/integrated-1/step-6/case-00003.json"
        case.write_text(json.dumps(dict(json.loads(case.read_text()), success=False)))
        self.main("--report", gpus=None, status=1)
        self.assertIn("evaluate integrated-1 is unusable", self.error)

    def test_actor_options_are_fixed_for_both_arms_and_the_smoke_run(self):
        plan = self.main("--reuse-train-logp", "--frozen-inputs", "--pack-prefix-calls")
        self.assertEqual(plan["plan"]["prox_logp_method"], "reuse_train_logp")
        self.assertTrue(plan["plan"]["frozen_inputs"])
        self.assertTrue(plan["plan"]["pack_prefix_calls"])
        for flag in (
            "actor.prox_logp_method=reuse_train_logp",
            "+actor.frozen_inputs=true",
            "+actor.pack_prefix_calls=true",
        ):
            self.assertEqual(
                [flag in cmd for cmd in plan["commands"]], [True, False, True, True, False, False]
            )
        self.assertFalse(self.root.exists())

    def test_reversed_launch_order_survives_resume_and_keeps_the_comparison_direction(self):
        option = "--integrated-first"
        plan = self.main(option)
        self.assertTrue(plan["plan"]["integrated_first"])
        self.assertIn("trial_name=integrated-1", plan["commands"][2])
        self.assertIn("trial_name=reference-1", plan["commands"][3])
        self.script(cluster__reference_1="crash")
        self.main(option, "--run", status=1)
        self.assertEqual(
            self.names(),
            ["cluster smoke-1", "evaluate smoke-1", "cluster integrated-1", "cluster reference-1"],
        )
        status = self.main("--status", gpus=None)
        self.assertEqual(status["arm_order"], ["integrated", "reference"])
        self.assertEqual(status["stages"][-1]["stage"], "train reference-1")
        self.main("--run", status=1)
        self.assertIn("Changed: integrated_first", self.error)
        self.assertEqual(self.names(), [])
        result = self.main("--run", option)
        self.assertEqual(
            self.names(), ["cluster reference-1", "evaluate integrated-1", "evaluate reference-1"]
        )
        self.assertEqual(result["study"]["order"], ["integrated-1", "reference-1"])
        self.assertEqual(
            (result["reference"]["arm"], result["candidate"]["arm"]), ("reference", "integrated")
        )
        self.assertEqual(self.main("--report", gpus=None), result)

    def test_every_failure_stops_and_the_same_command_continues(self):
        self.script(cluster__smoke_1="crash")
        self.main("--run", status=1)
        self.assertIn("exited with status 1", self.error)
        self.assertEqual(self.names(), ["cluster smoke-1"])

        self.script(evaluate__smoke_2="early")
        self.main("--run", status=1)
        self.assertEqual(self.names(), ["cluster smoke-2", "evaluate smoke-2"])

        self.script(cluster__reference_1="crash")
        self.main("--run", status=1)
        self.assertEqual(self.names(), ["evaluate smoke-2", "cluster reference-1"])
        self.assertEqual(len(list((self.root / "interrupted").glob("*-smoke-2"))), 1)

        self.script(cluster__integrated_1="kill")
        self.main("--run", status=1)
        self.assertEqual(self.names(), ["cluster reference-1", "cluster integrated-1"])
        self.assertEqual(
            [e["status"] for e in training_report(self.trial("reference-1"))["launches"]],
            ["failed", "completed"],
        )
        self.main("--run", status=1)
        self.assertIn("a launch was killed", self.error)
        self.assertIn("--new-attempt integrated", self.error)
        self.assertEqual(self.names(), [])

        self.script(evaluate__reference_1="abandon")
        self.main("--run", "--new-attempt", "integrated", status=1)
        self.assertEqual(self.names(), ["cluster integrated-2", "evaluate reference-1"])
        partial = self.main("--status", gpus=None)
        self.assertFalse(partial["stages_complete"])
        last = partial["stages"][-1]
        self.assertEqual((last["state"], last["valid_cases"], last["planned_cases"]), ("resumable", 6, 48))
        self.assertEqual([s["valid_cases"] for s in last["steps"]], [6, 0, 0, 0])
        self.main("--report", gpus=None, status=1)
        self.assertIn("evaluate reference-1 is resumable", self.error)

        # The last evaluator scores every case but leaves no summary. That is
        # restored offline, so the study completes without sampling again.
        self.script(evaluate__integrated_2="summary")
        first = self.main("--run")
        calls = self.calls()
        self.assertEqual([row[1] for row in calls], ["reference-1", "integrated-2"])
        self.assertEqual([("--resume" in row[3]) for row in calls], [True, False])
        self.assertEqual(len(list((self.root / "interrupted").glob("*-case-0"))), 1)

        result = self.main("--run")
        self.assertEqual((self.names(), result), ([], first))
        self.assertEqual(result["study"]["discarded_attempts"], ["integrated-1", "smoke-1"])
        self.assertEqual(result["withheld"], [])
        self.assertEqual(len(result["reference"]["launches"]), 2)

    def test_changed_model_cannot_reach_the_second_arm(self):
        self.script(cluster__reference_1="drift")
        self.main("--run", status=1)
        self.assertEqual(self.names(), ["cluster smoke-1", "evaluate smoke-1", "cluster reference-1"])
        self.assertIn("Changed: stages.integrated.experiment_sha256", self.error)
        blockers = self.main(status=1)["blockers"]
        self.assertIn("stages.reference.experiment_sha256", " ".join(blockers))
        self.assertFalse(self.trial("integrated-1").exists())

    def test_smoke_gate_requires_policy_identity_and_every_agent(self):
        for action, reason in [
            ("stale", "behavior_policy_mismatch"),
            ("silent", "no scored episodes from qwen-code"),
        ]:
            self.script(**{f"cluster__smoke_{1 if action == 'stale' else 2}": action})
            self.main("--run", status=1)
            self.assertIn(reason, self.error)
            self.assertEqual(len(self.names()), 1)

    def test_colocated_study_uses_the_assigned_gpu_and_real_launch_names(self):
        result = self.main("--run", gpus=["1"])
        self.assertEqual(len(result["study"]["gpus"]), 1)
        self.assertEqual([row[2] for row in self.calls()], ["1"] * 6)
        self.assertEqual(result["reference"]["launches"][0]["deployment"]["allocated_gpus"], 1)
        self.assertEqual(result["withheld"], [])
        self.assertEqual(self.main("--report", gpus=None), result)

    def test_stop_request_reaches_the_controller_once_and_waits(self):
        self.script(cluster__reference_1="hang")
        process, _ = self.background()
        with patch.object(devices, "inspect", side_effect=AssertionError("GPU probe")):
            status = self.main("--status", gpus=None)
        self.assertFalse(status["stages_complete"] or status["comparison_saved"])
        last = status["stages"][-1]
        self.assertEqual(
            (last["stage"], last["state"], last["updates"], last["planned_updates"]),
            ("train reference-1", "running", 1, 6),
        )
        self.assertTrue(native_study._running(self.trial("reference-1")))
        for _ in range(2):  # An impatient second signal must not cut the cleanup short.
            process.send_signal(signal.SIGTERM)
            time.sleep(0.1)
        self.assertEqual(process.wait(timeout=30), 128 + signal.SIGTERM)
        (launch,) = training_report(self.trial("reference-1"))["launches"]
        self.assertEqual((launch["status"], launch["error"]), ("failed", "KeyboardInterrupt"))
        self.assertEqual(self.main("--status", gpus=None)["stages"][-1]["state"], "resumable")
        self.assertEqual(
            self.main()["recorded_progress"][-1],
            dict(
                stage="train reference-1", status="resumable (1 of 6 updates, stopped by KeyboardInterrupt)"
            ),
        )

    def test_surviving_stage_keeps_its_gpus_after_the_study_is_killed(self):
        self.script(cluster__smoke_1="hang")
        process, controller = self.background()
        self.addCleanup(lambda: Path(f"/proc/{controller}").exists() and os.kill(controller, signal.SIGKILL))
        process.kill()
        process.wait()
        self.main("--run", status=1)
        self.assertIn("still running after its study stopped", self.error)
        self.assertEqual(self.main()["recorded_progress"], [dict(stage="train smoke-1", status="running")])
        os.kill(controller, signal.SIGINT)
        wait_for(lambda: not native_study._running(self.trial("smoke-1")))
        self.assertEqual(training_report(self.trial("smoke-1"))["launches"][0]["status"], "failed")


class DeviceTests(StudyCase):
    def test_locks_exclude_other_studies_and_shared_devices(self):
        with patch.object(devices, "LOCKS", self.locks):
            first, second = devices.inspect([0, 1]), devices.inspect([1, 2])
            with devices.reserve(first), self.assertRaisesRegex(devices.DeviceError, "GPU 1 is reserved"):
                with devices.reserve(second):
                    self.fail("Two studies share a GPU")
            with devices.reserve(second):
                pass
            link = self.locks / "roboareal-GPU-a-7.lock"
            link.symlink_to(self.model)
            with (
                self.assertRaisesRegex(devices.DeviceError, "Cannot lock GPU 7"),
                devices.reserve(devices.inspect([7])),
            ):
                self.fail("Followed a planted link")

    def test_unknown_or_unreadable_devices_are_not_idle(self):
        with self.assertRaisesRegex(devices.DeviceError, r"does not list GPUs \[9\]"):
            devices.inspect([0, 9])
        self.smi(host="a", used={"0": "[N/A]"})
        self.assertEqual(devices.busy(devices.inspect([1])), [])
        with self.assertRaisesRegex(devices.DeviceError, "does not report"):
            devices.inspect([0])
        with (
            patch.dict(os.environ, PATH=str(self.locks)),
            self.assertRaisesRegex(devices.DeviceError, "Cannot query"),
        ):
            devices.inspect([0])
        for mask in ("GPU-abc", ""):
            with self.assertRaisesRegex(devices.DeviceError, "numeric"):
                devices.select([0], mask)


class RecipeTests(unittest.TestCase):
    def test_budget_matches_the_configured_tasks(self):
        folder = native_study.ROOT / "configs/cluster"
        for stage in native_study.STAGES.values():
            robot = json.loads((folder / stage.robot).read_text())
            self.assertLessEqual(stage.updates, robot["groups_per_epoch"] // 8)
            self.assertEqual(stage.steps[-1], stage.updates)
        left, right = (native_study.STAGES[arm] for arm in native_study.ARMS)
        self.assertEqual((left.updates, left.steps, left.seeds), (right.updates, right.steps, right.seeds))
        self.assertEqual((left.updates, len(native_study._adapter().evaluation_tasks(left.seeds))), (32, 68))


@unittest.skipUnless(os.getenv("ROBOAREAL_TEST_PROCESSOR"), "requires AReaL 2.1.1 and a local processor")
class NativePlanTests(unittest.TestCase):
    def test_real_cli_resolves_every_profile(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(
                os.environ,
                MODEL=os.environ["ROBOAREAL_TEST_PROCESSOR"],
                LIBERO_DATA=tmp,
                LIBERO_PYTHON=sys.executable,
            ),
        ):
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            for count in native_study.PROFILES:
                study = native_study.Study(
                    Path(tmp) / "study",
                    list(range(count)),
                    frozen_inputs=count in (1, 6),
                    reuse_train_logp=count == 1,
                    pack_prefix_calls=count in (1, 6),
                )
                kinds = native_study.STAGES if count in (6, 7) else ("reference",)
                stages = {kind: study._resolve(kind)[0] for kind in kinds}
                self.assertEqual(stages["reference"]["allocated_gpus"], count)
                self.assertEqual(stages["reference"]["optimizations"]["frozen_inputs"], count in (1, 6))
                self.assertEqual(stages["reference"]["optimizations"]["pack_prefix_calls"], count in (1, 6))
                self.assertEqual(stages["reference"]["samples_per_batch"], 24)
                self.assertFalse(set(native_study._PLACEMENT) - stages["reference"].keys())
                if "integrated" in stages:
                    fingerprint = stages["integrated"]["experiment_sha256"]
                    self.assertEqual(stages["reference"]["experiment_sha256"], fingerprint)
                    self.assertNotEqual(stages["smoke"]["experiment_sha256"], fingerprint)
            versions, problems = study._probe(sys.executable, ("areal", "torch"), "training")
            self.assertEqual(problems, [])
            self.assertTrue(versions["torch"])
            self.assertTrue(versions["areal"])
            self.assertFalse(study.root.exists())


if __name__ == "__main__":
    unittest.main()
