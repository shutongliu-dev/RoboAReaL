import os
import unittest
from unittest.mock import patch

from pathlib import Path

from roboareal.cli import job_args, job_plan, load_job, main


class JobTests(unittest.TestCase):
    def setUp(self):
        values = dict(
            MODEL=".",
            OUT="runs/some user/run",
            TRAIN_GPU="2",
            POLICY_GPU="3",
            MANISKILL_PYTHON="/opt/bin/sim python",
        )
        self.env = patch.dict(os.environ, values)
        self.env.start()
        self.addCleanup(self.env.stop)
        self.path = "configs/contact-train.json"
        self.job = load_job(self.path)

    def test_all_local_training_examples_can_be_planned_without_a_gpu(self):
        paths = dict(
            TRAIN_GPU_2="4",
            VLA_GPU="5",
            LIBERO_DATA=".",
            LIBERO_PYTHON="python",
            SGLANG_PYTHON="python",
            PI_ROOT=".",
            PI_PY="python",
            PI_CHECKPOINT=".",
        )
        with patch.dict(os.environ, paths):
            for path in sorted(Path("configs").glob("*.json")):
                with self.subTest(config=path):
                    if "model" not in load_job(path, expand=False):
                        continue
                    job = load_job(path)
                    plan, _ = job_plan(job)
                    self.assertEqual(plan["steps"], job["training"]["steps"])

    def test_config_is_the_same_as_the_contact_baseline(self):
        actors, args = job_args(self.job, resume=True)
        self.assertEqual(actors, [2])
        self.assertEqual((args.render_gpus, args.policy_gpu), ([2, 3], 3))
        self.assertEqual(args.maniskill_python, "/opt/bin/sim python")
        self.assertEqual(args.backend_options, load_job("configs/rua-contact.json"))
        self.assertTrue(args.profile_gpu and args.resume)
        self.assertEqual(args.turn_limit, 7)

    def test_no_implicit_hardware_changes_or_argument_injection(self):
        for kwargs in (
            dict(train_gpu=0),
            dict(actor_gpus=[2, 2]),
            dict(inference_gpus=[2]),
            dict(training={"policy_gpu": 4}),
            dict(training={"profile_gpu": "false"}),
            dict(actor_gpus=[False]),
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                job_args(dict(self.job, **kwargs))
        with patch.dict(os.environ, {"MODEL": ""}), self.assertRaisesRegex(ValueError, "MODEL"):
            load_job(self.path)

    def test_invalid_yaml_keys_give_configuration_errors(self):
        for job in ({**self.job, 1: "x"}, dict(self.job, training={1: "x"})):
            with self.assertRaises(ValueError):
                job_args(job)

    def test_no_shell_no_eval_and_job_is_pinned_across_launch(self):
        with patch("os.execve") as execute:
            main(["train", "--config", self.path, "--resume"])
            _, command, env = execute.call_args.args
            self.assertIn("--resume", command)
            self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "2")
            self.assertEqual(env["AREAL_SPMD_MODE"], "1")
            self.assertEqual(len(env["ROBOAREAL_JOB_SHA256"]), 64)
            with patch.dict(os.environ, env), patch("roboareal.trainer.__main__.start") as start:
                main(command[command.index("train") :])
                self.assertTrue(start.call_args.args[0].resume)

    def test_two_fsdp_ranks_one_controller(self):
        with patch.dict(os.environ, {"TRAIN_GPU_2": "6"}), patch("os.execve") as execute:
            main(["train", "--config", "configs/contact-dp.json"])
            _, command, env = execute.call_args.args
            self.assertEqual(command[command.index("--nproc-per-node") + 1], "2")
            self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "2,6")
            self.assertNotIn("--resume", command)

    def test_full_model_uses_the_standard_launcher(self):
        with patch("os.execve") as execute:
            main(["train", "--config", "configs/contact-full.json"])
            self.assertIn("roboareal.cli", execute.call_args.args[1])
            job = load_job("configs/contact-full.json")
            self.assertEqual(job_args(job)[1].train_config, {"method": "full"})

    def test_frozen_input_mode_requires_lora_and_a_boolean(self):
        for setting in ("false", 1, None):
            with self.assertRaisesRegex(ValueError, "frozen_inputs"):
                job_args(dict(self.job, options={"frozen_inputs": setting}))
        with self.assertRaisesRegex(ValueError, "LoRA"):
            job_args(dict(load_job("configs/contact-full.json"), options={"frozen_inputs": True}))
        self.assertTrue(
            job_args(dict(self.job, options={"frozen_inputs": True}))[1].backend_options["frozen_inputs"]
        )

    def test_restarts_are_bounded_and_keep_the_launch_identity(self):
        with patch("os.execve") as execute:
            main(["train", "--config", self.path, "--max-restarts", "2"])
            _, command, env = execute.call_args.args
            self.assertEqual(command.count("--max-restarts=2"), 2)
            with (
                patch.dict(os.environ, env, TORCHELASTIC_RESTART_COUNT="1"),
                patch("roboareal.trainer.__main__.start") as start,
            ):
                main(command[command.index("train") :])
                self.assertEqual(
                    start.call_args.kwargs, {"attempt": 1, "launch_id": env["ROBOAREAL_LAUNCH_ID"]}
                )

    def test_another_launch_fences_retries(self):
        from pathlib import Path
        import tempfile
        from roboareal.backends.journal import RunJournal

        with tempfile.TemporaryDirectory() as root:
            journal = RunJournal(Path(root))
            journal.begin_attempt("first", 0)
            journal.begin_attempt("first", 1)
            with self.assertRaises(RuntimeError):
                journal.begin_attempt("first", 1)
            journal.begin_attempt("manual", 0)
            with self.assertRaises(RuntimeError):
                journal.begin_attempt("first", 2)
            journal.end_launch()
            with self.assertRaises(FileNotFoundError):
                journal.begin_attempt("manual", 1)
