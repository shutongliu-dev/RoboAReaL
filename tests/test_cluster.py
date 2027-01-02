"""CPU contracts plus opt-in integration with AReaL's real HTTP proxy."""

import asyncio
import atexit
import json
import logging
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from roboareal.rollout import cluster
from roboareal.trainer import cluster as driver


def score(episode, process):
    return float(episode.task["score"])


def model_score(episode, process):
    return float(Path(process.stdout_path).read_text().strip())


def fixture(command):
    return dict(
        groups_per_epoch=8,
        episode_timeout=45,
        turn_limit=4,
        render_gpu=0,
        options=dict(
            adapter="roboareal.rollout.command:CommandAgent",
            adapter_options=dict(
                command=[sys.executable, "-c", command],
                tasks=[{"score": 1}, {"score": 0}],
                reward=__name__ + ":score",
            ),
        ),
    )


def cleanup():
    for pool in list(cluster._pools.values()):
        atexit.unregister(pool.close)
        pool.close()
    cluster._pools.clear()


class RobotTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.output = temp.name
        self.addCleanup(cleanup)

    def agent(self, robot):
        return cluster.RobotAgent(robot=robot, output=self.output, model_name="test")

    def test_gpu_selection(self):
        with patch.dict(os.environ, CUDA_VISIBLE_DEVICES="5,3"):
            self.assertEqual(cluster._device({}), 5)
            self.assertEqual(cluster._device({"render_gpu": 0}), 0)
        with patch.dict(os.environ, CUDA_VISIBLE_DEVICES=""):
            with self.assertRaises(ValueError):
                cluster._device({})

    def test_invalid_config(self):
        robot = fixture("pass")
        for item in [
            dict(robot, turn_limit=0),
            dict(robot, render_gpu=-1),
            dict(robot, unexpected=1),
            dict(robot, options=dict(robot["options"], provider="ignored")),
        ]:
            with self.assertRaises(ValueError):
                cluster.validate_robot(item)

    async def test_sessions_and_persistent_slots(self):
        robot = fixture("""
import os
assert os.environ["OPENAI_BASE_URL"] == "http://test/v1"
assert os.environ["OPENAI_API_KEY"] in {"sessionA", "sessionB"}
assert os.environ["ROBOAREAL_GATEWAY_TOKEN"] != os.environ["OPENAI_API_KEY"]
""")
        jobs = [
            self.agent(robot).run({"robot_group": i}, base_url=url, api_key=key)
            for i, url, key in [(0, "http://test", "sessionA"), (1, "http://test/v1/", "sessionB")]
        ]
        self.assertEqual(await asyncio.gather(*jobs), [1.0, 0.0])
        self.assertEqual(len(cluster._pools), 1)
        rows = [json.loads(f.read_text()) for f in Path(self.output).glob("*/*/episode.json")]
        self.assertEqual(sorted(row["worker_reused"] for row in rows), [False, True])

    async def test_failed_agent_is_not_zero_reward(self):
        agent = self.agent(fixture("raise SystemExit(1)"))
        with self.assertRaises(OSError):
            await agent.run({"robot_group": 1}, base_url="http://test", api_key="session")
        with self.assertRaises(ValueError):
            await agent.run({"robot_group": -1}, base_url="http://test", api_key="session")
        self.assertFalse(list(Path(self.output).rglob("episode.json")))


class RayWorkerTests(unittest.TestCase):
    def test_ray_preserves_explicit_worker_indices_under_srun(self):
        from types import SimpleNamespace

        cmd = "python3 -m areal.infra.rpc.rpc_server"
        worker = SimpleNamespace(cmd=cmd)
        custom = SimpleNamespace(cmd="launch-worker")
        role = SimpleNamespace(scheduling_spec=[worker, custom])
        config = SimpleNamespace(scheduler=SimpleNamespace(type="slurm"), actor=role, rollout=role)
        for scheduler in ("slurm", "local", "ray"):
            config.scheduler.type = scheduler
            driver._configure_ray_workers(config)
            self.assertEqual(worker.cmd, f"env -u SLURM_PROCID {cmd}" if scheduler == "ray" else cmd)
            self.assertEqual(custom.cmd, "launch-worker")


@unittest.skipUnless(os.getenv("ROBOAREAL_TEST_PROCESSOR"), "requires AReaL 2.1.1 and local processor")
class NativeTests(unittest.TestCase):
    def test_local_one_gpu_counts_a_shared_device_once_and_checks_offload(self):
        from areal.api.cli_args import GRPOConfig, parse_cli_args, to_structured_cfg
        from omegaconf import OmegaConf

        config = Path(__file__).resolve().parents[1] / "configs/cluster/libero-1gpu.yaml"
        with (
            tempfile.TemporaryDirectory() as root,
            patch.dict(
                os.environ,
                AREAL_ROOT=root,
                MODEL=os.environ["ROBOAREAL_TEST_PROCESSOR"],
                LIBERO_DATA=root,
                LIBERO_PYTHON=sys.executable,
            ),
        ):
            raw, _ = parse_cli_args(["--config", str(config)])
            cfg = OmegaConf.to_object(to_structured_cfg(raw, GRPOConfig))
            robot = driver.load_robot(config.parent / cfg.train_dataset.path)
            plan = driver.plan(cfg, robot)
            self.assertEqual((plan["allocated_gpus"], plan["actor_gpus"], plan["rollout_gpus"]), (1, 1, 1))
            self.assertEqual((plan["max_lag"], plan["samples_per_batch"]), (0, 24))
            logical = cfg.rollout.agent.engine_max_tokens
            self.assertEqual((logical, cfg.actor.mb_spec.max_tokens_per_mb), (24576, 24576))
            self.assertEqual(plan["optimizations"]["engine_max_tokens"], logical)
            self.assertEqual(plan["optimizations"]["sglang_context_length"], 24704)
            for limit in (None, logical - 1, logical, logical + 5):
                with (
                    self.subTest(limit=limit),
                    patch.object(cfg.sglang, "context_length", limit),
                    self.assertRaisesRegex(ValueError, "sglang.context_length"),
                ):
                    driver.plan(cfg, robot)
            with patch.object(cfg.sglang, "context_length", logical + 6):
                driver.plan(cfg, robot)
            self.assertTrue(cfg.actor.should_compute_prox_logp())
            with patch.object(cfg.actor, "prox_logp_method", "loglinear"):
                self.assertFalse(cfg.actor.should_compute_prox_logp())
                with (
                    patch.object(cfg.actor, "disable_dropout", False),
                    self.assertRaisesRegex(ValueError, "disable_dropout"),
                ):
                    driver.plan(cfg, robot)
            with patch.object(cfg.actor, "prox_logp_method", "reuse_train_logp"):
                self.assertFalse(cfg.actor.should_compute_prox_logp())
                driver.plan(cfg, robot)
                with (
                    patch.object(cfg.actor, "disable_dropout", False),
                    self.assertRaisesRegex(ValueError, "dropout"),
                ):
                    driver.plan(cfg, robot)
            from roboareal.trainer.sglang import configure_server

            configure_server(cfg)
            key = "AREAL_SGLANG_DROP_LD_PRELOAD"
            self.assertEqual(cfg.rollout.scheduling_spec[0].env_vars[key], "1")
            self.assertNotIn(key, cfg.actor.scheduling_spec[0].env_vars)
            from areal.api.cli_args import SGLangConfig, conf_as_dict

            cmd = SGLangConfig.build_cmd_from_args(conf_as_dict(cfg.sglang))
            self.assertIn("--enable-memory-saver", cmd)
            self.assertIn("--enable-weights-cpu-backup", cmd)
            self.assertEqual(int(cmd[cmd.index("--context-length") + 1]), 24704)
            strategy = cfg.rollout.scheduling_strategy
            for obj, key, value in (
                (cfg, "enable_offload", False),
                (cfg.sglang, "enable_memory_saver", False),
                (cfg.rollout, "max_head_offpolicyness", 1),
                (strategy, "target", "other"),
                (strategy, "fork", False),
                (cfg.scheduler, "type", "ray"),
                (cfg.actor, "backend", "fsdp:d2"),
                (strategy, "type", "separation"),
            ):
                with self.subTest(key=key), patch.object(obj, key, value), self.assertRaises(ValueError):
                    driver.plan(cfg, robot)
            with patch("areal.utils.offload.get_tms_env_vars", side_effect=RuntimeError("missing library")):
                self.assertTrue(any("missing library" in p for p in driver.preflight(cfg, robot)))
            with (
                patch("areal.utils.offload.get_tms_env_vars", return_value={"LD_PRELOAD": "hook.so"}),
                patch(
                    "recipes.libero.native_runtime.subprocess.run",
                    side_effect=FileNotFoundError("libcudart.so.12"),
                ) as launch,
            ):
                self.assertTrue(any("libcudart.so.12" in p for p in driver.preflight(cfg, robot)))
                self.assertEqual(launch.call_args.kwargs["env"]["CUDA_VISIBLE_DEVICES"], "")
                self.assertEqual(launch.call_args.kwargs["env"]["LD_PRELOAD"], "hook.so")

    def test_local_gpu_pairs(self):
        for width in (6, 7):
            with self.subTest(width=width):
                self.check_local_pair(width)

    def check_local_pair(self, width):
        from areal.api.cli_args import GRPOConfig, parse_cli_args, to_structured_cfg
        from omegaconf import OmegaConf

        config = Path(__file__).resolve().parents[1] / f"configs/cluster/libero-{width}gpu.yaml"
        with (
            tempfile.TemporaryDirectory() as root,
            patch.dict(
                os.environ,
                AREAL_ROOT=root,
                MODEL=os.environ["ROBOAREAL_TEST_PROCESSOR"],
                LIBERO_DATA=root,
                LIBERO_PYTHON=sys.executable,
            ),
        ):
            for arm, overrides in [
                ("integrated", []),
                ("reference", ["train_dataset.path=libero-reference.json"]),
            ]:
                raw, _ = parse_cli_args(["--config", str(config), "+total_train_steps=2", *overrides])
                cfg = OmegaConf.to_object(to_structured_cfg(raw, GRPOConfig))
                robot = driver.load_robot(config.parent / cfg.train_dataset.path)
                plan = driver.plan(cfg, robot)
                self.assertEqual(
                    (plan["scheduler"], plan["nodes"], plan["gpus_per_node"]), ("local", 1, width)
                )
                self.assertEqual((plan["actor_gpus"], plan["rollout_gpus"]), (2, width - 2))
                self.assertEqual(
                    (plan["samples_per_batch"], cfg.rollout.max_concurrent_rollouts), (24, 2 * (width - 2))
                )
                self.assertEqual(plan["optimizations"]["arm"], arm)
                self.assertEqual(plan["optimizations"]["prefetch"], arm == "integrated")
                self.assertTrue(plan["optimizations"]["stop_ura_on_terminal"])
                self.assertEqual((cfg.seed, cfg.total_train_steps), (812, 2))
                with (
                    patch.object(cfg.cluster, "n_gpus_per_node", 5),
                    self.assertRaisesRegex(ValueError, "capacity"),
                ):
                    driver.plan(cfg, robot)

    def test_trial_identity_separates_learning_arm_and_placement(self):
        from areal.api.cli_args import parse_cli_args, to_structured_cfg
        from roboareal.trainer.robot_config import RobotGRPOConfig
        from omegaconf import OmegaConf
        from roboareal.rollout.trial import differences, trial_record

        configs = Path(__file__).resolve().parents[1] / "configs/cluster"

        def record(name, *overrides):
            with (
                tempfile.TemporaryDirectory() as root,
                patch.dict(
                    os.environ,
                    AREAL_ROOT=root,
                    MODEL=os.environ["ROBOAREAL_TEST_PROCESSOR"],
                    LIBERO_DATA=root,
                    LIBERO_PYTHON=sys.executable,
                ),
            ):
                raw, _ = parse_cli_args(["--config", str(configs / name), *overrides])
                cfg = OmegaConf.to_object(to_structured_cfg(raw, RobotGRPOConfig))
                cfg.rollout.agent.admin_api_key = "private-admin-value"
                robot = driver.load_robot(configs / cfg.train_dataset.path)
                result = trial_record(cfg, robot, driver.plan(cfg, robot))
                text = json.dumps(result)
                for private in ("private-admin-value", root, os.environ["MODEL"], sys.executable):
                    self.assertNotIn(private, text)
                return result

        local = record("libero-6gpu.yaml", "trial_name=a")
        ray = record("libero.yaml", "trial_name=b", "sglang.mem_fraction_static=0.5")
        self.assertEqual(ray["deployment"]["allocated_gpus"], 4)
        resized = record("libero.yaml", "cluster.n_gpus_per_node=4")
        self.assertEqual(resized["deployment"]["allocated_gpus"], 8)
        self.assertEqual(resized["experiment_sha256"], ray["experiment_sha256"])
        self.assertEqual(differences(local["experiment"], ray["experiment"]), [])
        self.assertEqual(local["experiment_sha256"], ray["experiment_sha256"])
        self.assertNotEqual(local["deployment"], ray["deployment"])
        for name, gpus in [("libero-2gpu.yaml", 2), ("libero-4gpu.yaml", 4)]:
            for overrides in ([], ["train_dataset.path=libero-reference.json"]):
                small = record(name, *overrides)
                self.assertEqual(small["experiment_sha256"], local["experiment_sha256"])
                self.assertEqual(
                    (small["deployment"]["allocated_gpus"], small["deployment"]["gpus_per_node"]),
                    (gpus, gpus),
                )
        reference = record("libero-6gpu.yaml", "train_dataset.path=libero-reference.json")
        self.assertEqual(reference["experiment_sha256"], local["experiment_sha256"])
        changed = differences(reference["treatment"], local["treatment"])
        self.assertIn("arm", changed)
        self.assertIn("execution.fused_osc", changed)
        self.assertNotIn("actor.frozen_inputs", local["experiment"]["learning"])
        self.assertNotIn("actor.pack_prefix_calls", local["experiment"]["learning"])
        for invalid in (
            "+actor.importance_sampling_level=sequence",
            "+actor.rejection_sampling.level=sequence",
            "actor.disable_dropout=false",
            "+actor.m2_threshold=0.2",
        ):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "Prefix packing requires"):
                record("libero-6gpu.yaml", "+actor.pack_prefix_calls=true", invalid)
        with self.assertRaisesRegex(ValueError, "Frozen inputs require"):
            record("libero-6gpu.yaml", "+actor.frozen_inputs=true", "actor.gradient_checkpointing=false")
        for override, key in [
            ("actor.optimizer.lr=0.001", "learning.actor.optimizer.lr"),
            ("seed=1", "learning.seed"),
            ("+actor.frozen_inputs=true", "learning.actor.frozen_inputs"),
            ("+actor.pack_prefix_calls=true", "learning.actor.pack_prefix_calls"),
            ("train_dataset.batch_size=4", "learning.train_dataset.batch_size"),
            ("+total_train_steps=2", "learning.total_train_steps"),
        ]:
            other = record("libero-6gpu.yaml", override)
            self.assertIn(key, differences(other["experiment"], local["experiment"]))
            self.assertNotEqual(other["experiment_sha256"], local["experiment_sha256"])

    def test_launch_claims_the_trial_and_records_failure(self):
        from roboareal.rollout.training_report import training_report

        class Interrupted(Exception):
            pass

        config = Path(__file__).resolve().parents[1] / "configs/cluster/libero.yaml"
        with (
            tempfile.TemporaryDirectory() as root,
            patch.dict(
                os.environ,
                AREAL_ROOT=root,
                MODEL=os.environ["ROBOAREAL_TEST_PROCESSOR"],
                LIBERO_DATA=root,
                LIBERO_PYTHON=sys.executable,
            ),
            patch("roboareal.trainer.robot_actor.RobotTrainer") as trainer,
        ):
            folder = Path(root, "transport")
            folder.mkdir()
            receipts = [folder / f"weight_update_v{i}.robot.json" for i in range(4)]
            for path in receipts:
                path.write_text("{}")
            handle = trainer.return_value.__enter__.return_value
            handle.weight_update_meta.path = str(folder / "weight_update")
            handle.recover_info.last_step_info.global_step = 1
            handle.train.side_effect = Interrupted
            args = ["--config", str(config), "trial_name=one"]
            with self.assertRaises(Interrupted):
                driver.launch(args)
            trial = Path(root, "robot/robo_libero/one")
            self.assertEqual(training_report(trial)["launches"][0]["status"], "failed")
            before = sorted(trial.rglob("*"))
            for dry_run in (True, False):
                with self.assertRaisesRegex(ValueError, "already exists"):
                    driver.launch(args, dry_run=dry_run)
            with self.assertRaisesRegex(ValueError, "freq_steps"):
                driver.launch([*args, "recover.mode=on"])
            resume = [*args, "recover.mode=on", "+recover.freq_steps=1"]
            with self.assertRaisesRegex(ValueError, "learning.seed"):
                driver.launch([*resume, "seed=3"])
            self.assertEqual(sorted(trial.rglob("*")), before)
            handle.train.side_effect = None
            driver.launch(resume)
            self.assertEqual([p.exists() for p in receipts], [True, True, True, False])
            self.assertEqual(
                [e["status"] for e in training_report(trial)["launches"]], ["failed", "completed"]
            )

    def test_local_gpu_visibility(self):
        with (
            patch.dict(os.environ, CUDA_VISIBLE_DEVICES="5,1,2,0,4,3"),
            patch("torch.cuda.device_count", return_value=6),
        ):
            driver.check_local_devices(6)
            with self.assertRaisesRegex(ValueError, "CUDA sees 6"):
                driver.check_local_devices(7)
            for mask in ("", "0,1,2,3,4,0", "0,1,2,3,4,-1"):
                with (
                    patch.dict(os.environ, CUDA_VISIBLE_DEVICES=mask),
                    self.assertRaisesRegex(ValueError, "unique"),
                ):
                    driver.check_local_devices(6)

    def test_gated_qwen_lora_targets_the_modules_sglang_executes(self):
        from importlib.util import find_spec
        from types import SimpleNamespace

        if not find_spec("sglang"):
            self.skipTest("requires the native SGLang installation")
        from roboareal.inference.sglang_models.qwen3_5 import EntryClass
        from sglang.srt.lora.utils import get_hidden_dim
        from torch import nn

        model = EntryClass.__new__(EntryClass)
        nn.Module.__init__(model)
        model.model = nn.Module()
        model.config = SimpleNamespace(
            hidden_size=2560, head_dim=256, num_attention_heads=16, num_key_value_heads=4
        )
        # Match the registered module names, which differ from the HF weight prefixes.
        for name in ("qkv_proj", "o_proj"):
            self.assertTrue(model.should_apply_lora(f"model.layers.19.{name}"))
            self.assertFalse(model.should_apply_lora(f"visual.blocks.19.{name}"))
            self.assertFalse(model.should_apply_lora(f"model.layers.19.linear_attn.{name}"))
            self.assertFalse(model.should_apply_lora(f"model.layers.19.{name}.base_layer"))
        self.assertTrue(model.should_apply_lora("model.layers.19.mlp.down_proj"))
        self.assertEqual(get_hidden_dim("qkv_proj", model.config, model, 19), (2560, 10240))
        self.assertEqual(get_hidden_dim("o_proj", model.config, model, 19), (4096, 2560))
        model.config.attn_output_gate = False
        self.assertEqual(get_hidden_dim("qkv_proj", model.config, model, 19), (2560, 6144))

    def test_sglang_lora_dimensions(self):
        from areal.api.cli_args import SchedulingSpec, SGLangConfig, conf_as_dict
        from types import SimpleNamespace
        from roboareal.trainer.sglang import configure_server, server_config

        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "config.json"
            model = dict(model_type="qwen3_5", hidden_size=32, text_config=dict(hidden_size=16, head_dim=8))
            path.write_text(json.dumps(model))
            cfg = server_config(SGLangConfig(model_path=root, enable_lora=True))
            self.assertIs(server_config(cfg), cfg)
            cmd = SGLangConfig.build_cmd_from_args(conf_as_dict(cfg))
            self.assertNotIn("--enable-weights-cpu-backup", cmd)
            self.assertEqual(json.loads(cmd[cmd.index("--json-model-override-args") + 1]), {"head_dim": 8})
            self.assertEqual(json.loads(path.read_text()), model)
            actor = SchedulingSpec(env_vars={"WORKER": "kept"})
            rollout = SimpleNamespace(scheduling_spec=(actor,))
            job = SimpleNamespace(rollout=rollout, sglang=cfg)
            key = "SGLANG_EXTERNAL_MODEL_PACKAGE"
            env = configure_server(job)
            self.assertEqual(env[key], "roboareal.inference.sglang_models")
            self.assertEqual(rollout.scheduling_spec[0].env_vars, {"WORKER": "kept", **env})
            self.assertEqual(actor.env_vars, {"WORKER": "kept"})
            self.assertEqual(configure_server(job), env)
            rollout.scheduling_spec[0].env_vars[key] = "user_package"
            with self.assertRaisesRegex(ValueError, key):
                configure_server(job)
            job.sglang = SGLangConfig(model_path=root, enable_lora=False)
            self.assertEqual(configure_server(job), {})
            path.write_text(json.dumps(dict(model, model_type="another_model")))
            job.sglang = SGLangConfig(model_path=root, enable_lora=True)
            self.assertEqual(configure_server(job), {})

    def test_native_controller_reaches_actor_start(self):
        from areal import PPOTrainer
        from areal.infra.controller.train_controller import TrainController
        from roboareal.cli import main

        class WorkerStart(Exception):
            pass

        config = Path(__file__).resolve().parents[1] / "configs/cluster/libero.yaml"
        with (
            tempfile.TemporaryDirectory() as root,
            patch.dict(
                os.environ,
                AREAL_ROOT=root,
                MODEL=os.environ["ROBOAREAL_TEST_PROCESSOR"],
                LIBERO_DATA=root,
                LIBERO_PYTHON=sys.executable,
            ),
            patch.object(PPOTrainer, "_init_scheduler"),
            patch("areal.trainer.rl_trainer.logging.setup_file_logging"),
            patch.object(TrainController, "initialize", side_effect=WorkerStart) as init,
            self.assertRaises(WorkerStart),
        ):
            main(
                [
                    "cluster",
                    "--config",
                    str(config),
                    "cluster.n_nodes=16",
                    "cluster.n_gpus_per_node=8",
                    "actor.backend=fsdp:d32",
                    "rollout.backend=sglang:d96",
                    "train_dataset.batch_size=64",
                    "rollout.max_concurrent_rollouts=128",
                ]
            )
        self.assertEqual(init.call_args.kwargs["role"], "actor")
        self.assertEqual(init.call_args.kwargs["ft_spec"].train_batch_size, 64)

    def test_native_plan_and_controller(self):
        import areal
        from areal.api.cli_args import GRPOConfig, parse_cli_args, to_structured_cfg
        from omegaconf import OmegaConf

        config = Path(__file__).resolve().parents[1] / "configs/cluster/libero.yaml"
        robot = fixture("pass")
        robot["groups_per_epoch"] = 256
        with (
            tempfile.TemporaryDirectory() as root,
            patch.dict(os.environ, AREAL_ROOT=root, MODEL=os.environ["ROBOAREAL_TEST_PROCESSOR"]),
        ):
            raw, _ = parse_cli_args(
                [
                    "--config",
                    str(config),
                    "cluster.n_nodes=16",
                    "cluster.n_gpus_per_node=8",
                    "actor.backend=fsdp:d32",
                    "rollout.backend=sglang:d96",
                    "train_dataset.batch_size=64",
                    "rollout.max_concurrent_rollouts=128",
                ]
            )
            cfg = OmegaConf.to_object(to_structured_cfg(raw, GRPOConfig))
            self.assertEqual(driver.plan(cfg, robot)["allocated_gpus"], 128)
            self.assertFalse(cfg.rollout.agent.prm.enabled)
            with patch.object(cfg.rollout.agent.prm, "enabled", True):
                with self.assertRaisesRegex(ValueError, "prm.enabled=false"):
                    driver.plan(cfg, robot)
            with (
                patch.object(cfg.actor, "backend", "fsdp:d65"),
                patch.object(cfg.rollout, "backend", "sglang:d63"),
            ):
                with self.assertRaisesRegex(ValueError, "one group"):
                    driver.plan(cfg, robot)
            with patch.object(areal, "PPOTrainer") as trainer:
                driver.train(cfg, robot)
                self.assertNotEqual(cfg.rollout.agent.admin_api_key, "areal-admin-key")
                self.assertEqual(trainer.call_args.kwargs["train_dataset"][255], {"robot_group": 255})
                call = trainer.return_value.__enter__.return_value.train.call_args
                self.assertEqual(call.kwargs["workflow"], driver.WORKFLOW)
            with patch.dict(os.environ, AREAL_SPMD_MODE="1"), self.assertRaises(ValueError):
                driver.plan(cfg, robot)
            cfg.scheduler.type = "local"
            with self.assertRaises(ValueError):
                driver.plan(cfg, robot)
            cfg.scheduler.type = "slurm"
            self.assertEqual(driver.plan(cfg, robot)["actor_gpus"], 32)
            with (
                patch.object(cfg.rollout, "backend", "vllm:d96"),
                self.assertRaisesRegex(ValueError, "SGLang"),
            ):
                driver.plan(cfg, robot)
            cfg.cluster.n_nodes = 15
            with self.assertRaises(ValueError):
                driver.plan(cfg, robot)

    def test_inline_agent_with_upstream_session(self):
        self.exercise_proxy(False)

    def test_native_group_pins_all_requests_across_publication(self):
        self.exercise_proxy(True)

    def exercise_proxy(self, pinned):
        from areal.api.cli_args import AgentConfig, InferenceEngineConfig
        from areal.api.io_struct import ModelResponse
        from areal.engine.sglang_remote import SGLangBackend
        from areal.infra import workflow_context
        from areal.infra.remote_inf_engine import RemoteInfEngine
        from roboareal.inference.areal_proxy import ProxyRoutes, serve_proxy

        class Source:
            logger = logging.getLogger(__name__)
            requests = []
            config = InferenceEngineConfig(
                backend="sglang:d1",
                tokenizer_path=os.environ["ROBOAREAL_TEST_PROCESSOR"],
                experiment_name="test",
                trial_name="proxy",
                use_lora=True,
                lora_name="libero",
                agent=AgentConfig(
                    tool_call_parser="qwen3_coder",
                    reasoning_parser="qwen3",
                    agent_cls_path=driver.WORKFLOW,
                    mode="inline",
                    admin_api_key=os.urandom(32).hex(),
                    chat_template_kwargs={"enable_thinking": False},
                    engine_max_tokens=4096,
                ),
            )
            _wrap_openai_agent = RemoteInfEngine._wrap_openai_agent
            _proxy_gateway_addr = None

            def get_version(self):
                return 4 if pinned and self.requests else 3

            async def agenerate(self, req):
                version = self.get_version()
                wire = SGLangBackend().build_generation_request(req, with_lora=True, version=version)
                self.requests.append((len(wire.payload["image_data"]), wire.payload["lora_path"]))
                answer = req.tokenizer.encode(str(len(self.requests) - 1), add_special_tokens=False)
                answer.append(req.tokenizer.eos_token_id)
                return ModelResponse(
                    input_tokens=req.input_ids,
                    input_images=req.image_data,
                    output_tokens=answer,
                    output_versions=[version] * len(answer),
                    latency=0.01,
                    ttft=0.01,
                    output_logprobs=[-0.1] * len(answer),
                    tokenizer=req.tokenizer,
                    processor=req.processor,
                )

        robot = fixture("""
import base64, io, json, os, urllib.request
from PIL import Image
buf = io.BytesIO()
Image.new("RGB", (128, 128), "orange").save(buf, format="PNG")
image = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
content = [{"type":"text","text":"Look at the robot."},{"type":"image_url","image_url":{"url":image}}]
payload = {"model":"default","max_tokens":12,"messages":[{"role":"user","content":content}]}
req = urllib.request.Request(os.environ["OPENAI_BASE_URL"]+"/chat/completions",
    json.dumps(payload).encode(), {"Authorization":"Bearer "+os.environ["OPENAI_API_KEY"],
                                   "Content-Type":"application/json"})
with urllib.request.urlopen(req, timeout=30) as reply:
    print(json.load(reply)["choices"][0]["message"]["content"])
""")
        robot["options"]["workers_per_gpu"] = 3
        robot["options"]["adapter_options"]["reward"] = __name__ + ":model_score"
        engine = Source()
        if pinned:
            from areal.experimental.openai.types import concat_tensor_interactions
            from transformers import AutoTokenizer
            from roboareal.rollout.pinned import close_proxy, informative_group
            from roboareal.trainer.robot_actor import episode_advantages

            robot["options"]["adapter_options"]["command"][-1] += """
with urllib.request.urlopen(req, timeout=30) as second:
    assert json.load(second)["choices"]
"""
            engine = RemoteInfEngine(engine.config, SGLangBackend())
            engine.logger = logging.getLogger(__name__)
            engine.config.max_head_offpolicyness = 1
            engine.set_version(3)
            engine.addresses = ["127.0.0.1:1"]
            engine.workflow_executor = type("Running", (), {"is_paused": lambda self: False})()
            requests = []
            tokenizer = AutoTokenizer.from_pretrained(engine.config.tokenizer_path)

            async def server(**kwargs):
                payload = kwargs["payload"]
                self.assertLessEqual(payload["sampling_params"]["max_new_tokens"], 8)
                requests.append((len(payload["image_data"]), payload["lora_path"]))
                engine.set_version(4)
                # Force a real RemoteInfEngine abort/resubmit across publication.
                if len(requests) == 1:
                    return {
                        "meta_info": {"finish_reason": {"type": "abort", "message": "Abort before prefill"}}
                    }
                tokens = tokenizer.encode(str(len(requests)), add_special_tokens=False) + [
                    tokenizer.eos_token_id
                ]
                return {
                    "meta_info": {
                        "finish_reason": {"type": "stop"},
                        "output_token_logprobs": [[-0.1, t, None] for t in tokens],
                    }
                }

            with tempfile.TemporaryDirectory() as root:
                Path(root, "weight_update_v3.robot.json").write_text(
                    json.dumps(dict(revision=3, weight_sha256="a" * 64))
                )
                wf = RemoteInfEngine._resolve_workflow(
                    engine,
                    driver.PINNED,
                    dict(
                        robot=robot,
                        output=root,
                        model_name="default",
                        generation=dict(max_new_tokens=8, context_window=4096),
                        update_path=str(Path(root, "weight_update")),
                    ),
                    group_size=3,
                    drop_incomplete_group=True,
                    reward_normalization=False,
                )
                try:
                    workflow_context.set(workflow_context.WorkflowContext(task_id=7, group_size=3))
                    with patch("areal.infra.remote_inf_engine.arequest_with_retry", server):
                        records = asyncio.run(wf.arun_episode(engine, {"robot_group": 0}))
                    self.assertEqual(engine.get_version(), 4)
                    self.assertEqual(requests, [(1, "libero-v3")] * 7)
                    group = concat_tensor_interactions(records)
                    self.assertEqual(group["rollout_group"].row_counts, (2, 2, 2))
                    self.assertTrue(informative_group(group))
                    episode_advantages([group], 4, 1)
                    with self.assertRaisesRegex(ValueError, "stale"):
                        episode_advantages([group], 5, 1)
                    rows = [json.loads(f.read_text()) for f in Path(root).glob("*/*/episode.json")]
                    self.assertEqual([r["policy"]["weight_sha256"] for r in rows], ["a" * 64] * 3)
                    from roboareal.rollout.cluster_report import cluster_report

                    report = cluster_report(Path(root))
                    self.assertEqual(report["sampled_groups"]["complete"], 1)
                    self.assertEqual(report["sampled_groups"]["equal_reward"], 0)
                    self.assertEqual(report["workers"]["worker-0"]["render_gpus"], [0])
                    self.assertEqual(report["overall"]["timed_episodes"], 3)
                    # The identity survives AReaL's grouping, and the worker ledger
                    # settles the same dispatch exactly once.
                    from roboareal.rollout.consumption import group_ticket
                    from roboareal.rollout.ledger import WORKER_FILE, read_ledger

                    (path,) = Path(root).glob(f"*/{WORKER_FILE}")
                    (_, settled), damage = read_ledger(path)
                    self.assertFalse(any(damage.values()))
                    self.assertEqual(group_ticket(group), (settled["dispatch"], 3))
                    self.assertEqual({r["dispatch"]["id"] for r in rows}, {settled["dispatch"]})
                    self.assertEqual(
                        (settled["reason"], settled["version"], settled["samples"]["scored"]), (None, 4, 3)
                    )
                finally:
                    engine._run_destroy_callbacks()
                    close_proxy()
                self.assertFalse(cluster._pools)
            return

        async def collect():
            workflow_context.set(workflow_context.WorkflowContext(task_id=17, group_size=3))
            wf = RemoteInfEngine._resolve_workflow(
                engine,
                driver.WORKFLOW,
                dict(robot=robot, output=root, model_name="default"),
                proxy_addr=proxy.address,
                group_size=3,
                drop_incomplete_group=True,
                reward_normalization=True,
            )
            return await wf.arun_episode(engine, {"robot_group": 0})

        # Exercise the upstream session-key routes but keep the real proxy lifecycle.
        async def upstream(routes, scope, receive, send):
            return await routes.app(scope, receive, send)

        with (
            tempfile.TemporaryDirectory() as root,
            patch.object(ProxyRoutes, "__call__", upstream),
            serve_proxy(engine) as proxy,
        ):
            try:
                self.assertFalse(proxy.routes.closing.is_set())
                records = asyncio.run_coroutine_threadsafe(collect(), proxy.loop).result(timeout=90)
                self.assertEqual(engine.requests, [(1, "libero-v3")] * 3)
                self.assertEqual(sorted(r.rollout_index for r in records.values()), [0, 1, 2])
                rewards = sorted(r.reward for r in records.values())
                self.assertLess(rewards[0], 0.0)
                self.assertGreater(rewards[-1], 0.0)
                self.assertAlmostEqual(sum(rewards), 0.0, places=5)
                scores = [json.loads(f.read_text())["reward"] for f in Path(root).glob("*/*/episode.json")]
                self.assertEqual(sorted(scores), [0.0, 1.0, 2.0])
            finally:
                cleanup()
        self.assertTrue(proxy.routes.closing.is_set())
