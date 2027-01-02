"""Check physical execution and episode semantics at the native AReaL boundary."""

import atexit
from dataclasses import asdict
from datetime import timedelta
import json
import logging
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from roboareal.trainer.cluster import load_robot
from roboareal.rollout.cluster import _pool, _pools, validate_robot

CONFIG = Path(__file__).resolve().parents[1] / "configs/cluster/libero-robot.json"


class ExecutionTests(unittest.TestCase):
    def test_libero_agent_subset_uses_the_same_integrated_arm(self):
        with (
            tempfile.TemporaryDirectory() as root,
            patch.dict(os.environ, LIBERO_DATA=root, LIBERO_PYTHON=sys.executable),
        ):
            path = Path(root) / "robot.json"
            spec = json.loads(CONFIG.read_text())
            path.write_text(json.dumps(dict(spec, agents=["qwen-code"])))
            robot = load_robot(path)
            validate_robot(robot)
            default = load_robot(CONFIG)
            adapter = default["options"]["adapter_options"]
            self.assertEqual(adapter["agents"], ["ura", "qwen-code"])
            adapter["agents"] = ["qwen-code"]
            self.assertEqual(robot, default)
            for invalid in ([], "ura", ["unknown"]):
                path.write_text(json.dumps(dict(spec, agents=invalid)))
                with self.assertRaisesRegex(ValueError, "LIBERO agents"):
                    load_robot(path)

    def test_cluster_uses_integrated_study_arm(self):
        from recipes.libero.execution import Execution
        from recipes.libero.execution_study import job_templates

        with patch.dict(os.environ, LIBERO_DATA="/dataset", LIBERO_PYTHON="/sim"):
            robot = load_robot(CONFIG)
        validate_robot(robot)
        options = robot["options"]
        self.assertTrue(robot["prefetch"])
        execution = Execution.parse(options["adapter_options"]["execution"])
        self.assertEqual(execution.backend, "native")
        for flag in (
            "compact_kinematics",
            "split_step",
            "native_actuation",
            "direct_controller",
            "fused_osc",
            "rigid_pipeline",
            "lazy_render",
            "cache_render",
            "bundle_reads",
        ):
            self.assertTrue(asdict(execution)[flag], flag)
        reference = job_templates()["integrated"]["options"]
        for key in (
            "transition_options",
            "transition_cache_bytes",
            "reset_cache_bytes",
            "reset_cache_images",
            "workers_per_gpu",
        ):
            self.assertEqual(options[key], reference[key])
        self.assertTrue(options["transition_options"]["share_views"])
        with self.assertRaises(ValueError):
            validate_robot(dict(robot, options=dict(options, reset_cache_bytes=0)))

    @unittest.skipUnless(
        os.getenv("ROBOAREAL_TEST_LIBERO") and os.getenv("ROBOAREAL_TEST_NATIVE"),
        "requires LIBERO data, EGL and the native extension",
    )
    def test_live_prefetch_and_repeated_physical_action(self):
        from roboareal.blackbox import AgentLaunchSpec

        script = """
import json, os, urllib.request
def tool(name, arguments):
    url = os.environ["ROBOAREAL_GATEWAY_URL"] + "/v1/tools/" + name + "/call"
    body = dict(arguments=arguments, session_id=os.environ["ROBOAREAL_SESSION_ID"])
    req = urllib.request.Request(url, json.dumps(body).encode(), {
        "Authorization": "Bearer " + os.environ["ROBOAREAL_GATEWAY_TOKEN"],
        "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as f:
        return json.load(f)["result"]
assert tool("observe_robot", {})["images"]
assert tool("run_program", {"code":"lift()"})["images"]
tool("finish_task", {})
"""
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(os.environ, LIBERO_DATA=os.environ["ROBOAREAL_TEST_LIBERO"]),
        ):
            robot = load_robot(CONFIG)
            robot["render_gpu"] = int(os.getenv("LIBERO_GPU", "0"))
            robot["options"]["workers_per_gpu"] = 1
            pool = _pool(robot, tmp)
            atexit.unregister(pool.close)
            try:
                pool.prefetch.submit(pool.adapter.preview_reset, 1)
                pool.prefetch.future.result(timeout=150)
                self.assertIsNone(pool.prefetch.error)
                spec = AgentLaunchSpec("test", [sys.executable, "-c", script], timeout_s=120)
                with patch.object(pool.adapter, "agent", return_value=spec):
                    for _ in range(2):
                        pool.run_proxy_episode(1, "http://unused/v1", "test", "key")
                rows = [json.loads(p.read_text()) for p in Path(tmp).glob("*/*/episode.json")]
                self.assertEqual(len(rows), 2)
                self.assertTrue(all(r["metrics"]["reset"]["images_reused"] for r in rows))
                self.assertTrue(all(r["metrics"]["physics_steps"] > 0 for r in rows))
                self.assertEqual(sum(r["worker_reused"] for r in rows), 1)
                self.assertGreater(pool.transition_cache.entries.stats().get("hits", 0), 0)
            finally:
                pool.close()
                _pools.clear()


def toy_group(lengths, counts, rewards, revision=3):
    import torch
    from areal.utils.data import RolloutGroup

    mask = torch.zeros(len(lengths), 2 + max(lengths), dtype=torch.int)
    for i, n in enumerate(lengths):
        mask[i, 2 : 2 + n] = 1
    return dict(
        input_ids=mask.long() + 5,
        attention_mask=mask.bool() | (torch.arange(mask.size(1)) < 2),
        loss_mask=mask,
        logprobs=mask.float() * -0.5,
        versions=torch.where(mask.bool(), revision, -1),
        rollout_group=RolloutGroup(tuple(counts), tuple(rewards)),
    )


def distributed_case(rank, url):
    import torch
    import torch.distributed as dist
    from areal.utils.data import MicroBatchList
    from roboareal.trainer.robot_actor import episode_advantages, lockstep

    dist.init_process_group("gloo", rank=rank, world_size=2, init_method=url, timeout=timedelta(seconds=60))
    try:
        cpu = dist.group.WORLD
        group = toy_group([1, 1] if rank == 0 else [2, 4], [1, 1], [0.0, 1.0])
        (result,) = episode_advantages([group], 3, 1, cpu)
        # Global token/episode ratio = 8/4, not this rank's 2/2 or 6/2.
        from roboareal.trajectory import group_advantages

        torch.testing.assert_close(result["advantages"].sum(1), torch.tensor(group_advantages([0, 1])) * 2)
        text = {"input_ids": torch.tensor([[1, 2]])}
        image = dict(text, pixel_values=torch.tensor([3.0]))
        items = [text, text] if rank == 0 else [image]
        layout = MicroBatchList(
            data={},
            mb_spec=None,
            mbs=items,
            padded_mbs=items,
            group_lens=[2] * len(items),
            padding_lengths=[0] * len(items),
        )
        work, active = lockstep(layout, cpu, "cpu")
        assert ["pixel_values" in x.padded_mb for x in work] == [False, False, True]
        assert list(active) == ([True, True, False] if rank == 0 else [False, False, True])

        # Exercise AReaL's real pack, projection and backward loop on CPU.
        from areal.api.cli_args import MicroBatchSpec
        from roboareal.trainer.robot_actor import RobotActor

        actor = object.__new__(RobotActor)
        actor._initialized = True
        actor._cpu_group = cpu
        actor.logger = logging.getLogger(__name__)
        actor.device = torch.device("cpu")
        actor.is_vision_model = True
        actor.enable_tree_training = False
        actor.model_config = SimpleNamespace(model_type="test")
        actor.parallel_helper = SimpleNamespace(sp_size=1, tp_size=1)
        actor.config = SimpleNamespace(mb_spec=MicroBatchSpec(), pad_to_maximum=False, is_critic=False)
        data = dict(result)
        data.pop("rollout_group")
        data["multi_modal_input"] = [{}, {}] if rank == 0 else [{"pixel_values": torch.ones(1)}] * 2
        work = actor._prepare_mb_list(data, allow_transport_padding=True)
        weight = torch.tensor(1.0, requires_grad=True)
        forwards, supervised = [], []

        def model(**inputs):
            forwards.append("pixel_values" in inputs)
            n = len(inputs["logits_to_keep"])
            return SimpleNamespace(logits=weight * torch.ones(1, n, 2))

        def loss(logits, context):
            supervised.append(len(logits))
            return logits.sum()

        # One receipt covers both ranks. Only the primary rank writes it.
        from roboareal.trainer.robot_actor import batch_receipt

        ticket = [dict(id=f"{rank:032x}", revision=3)] * 2
        (batch,) = episode_advantages([dict(group, robot_dispatch=ticket)], 3, 1, cpu)
        receipt = batch_receipt([batch], 3, cpu)
        assert "robot_dispatch" not in batch
        assert receipt["rank_tokens"] == [2, 6] and receipt["revision"] == 4
        assert [g["dispatch"] for g in receipt["groups"]] == [f"{r:032x}" for r in range(2)]
        for bad, message in [
            ([dict(id="a" * 32, revision=3)] * 2, "same robot group"),
            (ticket if rank == 0 else None, "valid identity"),
        ]:
            try:
                batch_receipt([dict(batch, robot_dispatch=bad)], 3, cpu)
            except ValueError as error:
                assert message in str(error), error
            else:
                raise AssertionError("Both ranks must reject " + message)

        actor.model = model
        actor.forward_backward_batch(work, loss)
        assert forwards == [False, False, True, True]
        assert sum(supervised) == (2 if rank == 0 else 6)
        assert weight.grad.item() == 2 * sum(supervised)
        if rank == 0:
            group["versions"][0, 2] = 9
        try:
            episode_advantages([group], 3, 1, cpu)
        except ValueError:
            pass
        else:
            raise AssertionError("All peers must reject a bad rank together")
    finally:
        dist.destroy_process_group()


@unittest.skipUnless(os.getenv("ROBOAREAL_TEST_PROCESSOR"), "requires AReaL and torch")
class ActorTests(unittest.TestCase):
    def test_recipe_dispatch_and_real_qwen_peft_scope(self):
        import torch
        from transformers import AutoConfig, AutoModelForImageTextToText
        from roboareal.trainer import cluster
        from roboareal.trainer.robot_actor import RobotActor

        path = os.environ["ROBOAREAL_TEST_PROCESSOR"]
        model_cfg = AutoConfig.from_pretrained(path)
        if model_cfg.model_type != "qwen3_5" or model_cfg.text_config.num_hidden_layers < 32:
            self.skipTest("requires the recipe's Qwen3.5 model configuration")
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(os.environ, LIBERO_DATA=tmp, LIBERO_PYTHON=sys.executable, MODEL=path, AREAL_ROOT=tmp),
            patch("roboareal.trainer.robot_actor.RobotTrainer") as trainer,
        ):
            cluster.launch(["--config", str(CONFIG.with_name("libero.yaml"))])
            cfg = trainer.call_args.args[0]
            call = trainer.return_value.__enter__.return_value.train.call_args
            self.assertEqual(call.kwargs["workflow"], cluster.PINNED)
            self.assertTrue(call.kwargs["workflow_kwargs"]["controller_managed"])
            self.assertEqual(
                call.kwargs["workflow_kwargs"]["generation"], dict(max_new_tokens=1024, context_window=24576)
            )
            self.assertTrue(call.kwargs["dynamic_filter_fn"].endswith(".informative_group"))
            self.assertEqual(cfg.sglang.cuda_graph_bs, list(range(1, 9)))
            self.assertFalse(cfg.sglang.disable_cuda_graph)
            self.assertEqual(cfg.actor.rejection_sampling.action, "clamp")
            actor = object.__new__(RobotActor)
            actor.config, actor.rank = cfg.actor, 0
            with torch.device("meta"):
                actor.model = AutoModelForImageTextToText.from_config(model_cfg)
                actor._apply_peft_wrapper()
            trainable = [k for k, p in actor.model.named_parameters() if p.requires_grad]
            self.assertEqual(len(trainable), 24)
            self.assertEqual({int(k.split(".layers.")[1].split(".")[0]) for k in trainable}, {19, 23, 27, 31})

    def test_two_rank_global_weight_and_modality_order(self):
        import torch.multiprocessing as mp

        with tempfile.TemporaryDirectory() as root:
            mp.spawn(distributed_case, args=((Path(root) / "store").as_uri(),), nprocs=2)

    def test_equal_episode_weights_match_legacy_collation(self):
        import torch
        from roboareal.trainer.native import training_batch
        from roboareal.trainer.robot_actor import episode_advantages
        from roboareal.rollout.pinned import informative_group

        group = toy_group([1, 2, 4], [2, 1], [0.0, 1.0])
        self.assertTrue(informative_group(group))
        self.assertFalse(informative_group(toy_group([1, 2], [1, 1], [0.0, 0.0])))
        (batch,) = episode_advantages([group], 3, 0)
        with tempfile.TemporaryDirectory() as tmp:
            files = []
            for i, n in enumerate([1, 2, 4]):
                path = Path(tmp) / f"{i}.pt"
                torch.save(
                    dict(
                        prompt_ids=[5, 5],
                        response_ids=[6] * n,
                        old_logps=[-0.5] * n,
                        vision={},
                        vision_layout={},
                        policy_version="test",
                    ),
                    path,
                )
                files.append(path)
            episodes = [
                dict(identity=i, case="same", reward=float(i), policy_version="test", turns=turns)
                for i, turns in enumerate([files[:2], files[2:]])
            ]
            old, _, _ = training_batch(episodes, None, 3)
            for i, item in enumerate(old):
                for key in ("loss_mask", "logprobs", "advantages", "tot_rewards", "kl_rewards"):
                    expected = item[key][0]
                    torch.testing.assert_close(batch[key][i, : len(expected)], expected)
                    self.assertFalse(batch[key][i, len(expected) :].any())
        group["prox_logp"] = torch.zeros_like(group["logprobs"])
        with self.assertRaisesRegex(ValueError, "parity"):
            episode_advantages([group], 3, 0)
        group["versions"][0, 2] = 2
        with self.assertRaisesRegex(ValueError, "Mixed"):
            episode_advantages([group], 3, 1)

    def test_dispatch_identity_must_match_sampled_versions(self):
        from roboareal.trainer.robot_actor import episode_advantages

        group = dict(
            toy_group([1, 2], [1, 1], [0.0, 1.0]), robot_dispatch=[dict(id="a" * 32, revision=2)] * 2
        )
        with self.assertRaisesRegex(ValueError, "disagrees"):
            episode_advantages([group], 3, 1)

    def test_only_an_applied_update_is_recorded_as_one(self):
        from areal.engine.fsdp_engine import FSDPPPOActor
        from roboareal.rollout.ledger import Ledger, read_ledger
        from roboareal.trainer.robot_actor import RobotActor

        with tempfile.TemporaryDirectory() as tmp:
            actor = object.__new__(RobotActor)
            actor.ledger = Ledger(Path(tmp) / "learner.jsonl", "learner", durable=True)
            self.addCleanup(actor.ledger.close)
            for norm, successful, applied in [
                (1.5, True, True),
                (float("nan"), False, False),
                (0.0, True, False),
            ]:
                actor.receipt = dict(version=0, revision=1, groups=[])
                stats = dict(update_successful=successful, grad_norm=norm, lr=1e-4)
                with patch.object(FSDPPPOActor, "optimizer_step", return_value=stats) as step:
                    if applied:
                        self.assertIs(actor.optimizer_step(), stats)
                        with self.assertRaisesRegex(RuntimeError, "one optimizer step"):
                            actor.optimizer_step()
                    else:
                        with self.assertRaisesRegex(ValueError, "did not change"):
                            actor.optimizer_step()
                    step.assert_called_once()
            actor.receipt = dict(version=1, revision=2, groups=[dict(revision=1)])
            with patch.object(FSDPPPOActor, "optimizer_step") as step:
                with self.assertRaisesRegex(ValueError, "Missing current-policy"):
                    actor.optimizer_step()
                step.assert_not_called()
            events, _ = read_ledger(actor.ledger.path)
            self.assertEqual([e["applied"] for e in events[1:]], [True, False, False])
            self.assertIsNone(events[2]["grad_norm"])

    def test_group_expiring_in_the_ready_queue_is_replaced(self):
        from areal.infra.controller.train_controller import TrainController
        from areal.infra.staleness_manager import StalenessManager
        from roboareal.rollout.ledger import Ledger, read_ledger
        from roboareal.trainer.robot_actor import RobotController

        version = SimpleNamespace(value=0, get_version=lambda: version.value)
        manager = StalenessManager(
            version_provider=version, max_concurrent_rollouts=8, consumer_batch_size=2, max_staleness=1
        )
        controller = object.__new__(RobotController)
        controller.rollout = SimpleNamespace(
            config=SimpleNamespace(consumer_batch_size=2, max_head_offpolicyness=1), staleness_manager=manager
        )
        cleared, order, count = [], iter([1, 2, 3, 4, 5, 6, 7, 8]), 0

        def deliver(self, dataloader, workflow, group_size):
            nonlocal count
            assert (dataloader, workflow, group_size) == ("data", "flow", 3)
            rows = []
            for i in (next(order), next(order)):
                # AReaL would block forever here if expired groups kept their slots.
                assert manager.get_capacity() > 0
                manager.on_rollout_submitted()
                manager.on_rollout_accepted()
                count += 1
                # Group 4 started at revision zero and finished last.
                rows.append(
                    dict(
                        index=i,
                        robot_dispatch=[dict(id=f"{i:032x}", revision=0 if i == 4 else version.value)],
                    )
                )
            return rows

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(TrainController, "prepare_batch", deliver),
            patch.object(TrainController, "get_version", lambda self: version.value),
            patch.object(TrainController, "clear_batches", lambda self, *items: cleared.extend(items)),
        ):
            controller.ledger = Ledger(Path(tmp) / "controller.jsonl", "controller", durable=True)
            self.addCleanup(controller.ledger.close)
            batches = []
            for value in (0, 2, 3):
                version.value = value
                batches.append(
                    [g["index"] for g in controller.prepare_batch("data", workflow="flow", group_size=3)]
                )
            events, _ = read_ledger(controller.ledger.path)
        self.assertEqual(batches, [[1, 2], [3, 5], [6, 7]])
        self.assertEqual([[g["index"] for g in items] for items in cleared], [[4]])
        stats = manager.get_stats()
        self.assertEqual((stats.accepted, stats.rejected, stats.running), (count - 1, 1, 0))
        self.assertEqual([len(e["expired"]) for e in events[1:]], [0, 1, 0])
        self.assertEqual([e["held"] for e in events[1:]], [0, 1, 1])
        self.assertEqual([e["completed_groups"] for e in events[1:]], [2, 6, 8])

    def test_publication_is_recorded_after_replicas_load_it(self):
        from areal import PPOTrainer
        from roboareal.rollout.ledger import Ledger, read_ledger
        from roboareal.trainer.robot_actor import RobotTrainer, adapter_receipt

        trainer = object.__new__(RobotTrainer)
        stats = SimpleNamespace(accepted=2, rejected=1, running=3)
        trainer.rollout = SimpleNamespace(staleness_manager=SimpleNamespace(get_stats=lambda: stats))
        with tempfile.TemporaryDirectory() as tmp:
            trainer.weight_update_meta = SimpleNamespace(path=str(Path(tmp) / "weight_update"))
            trainer.ledger = Ledger(Path(tmp) / "controller.jsonl", "controller", durable=True)
            self.addCleanup(trainer.ledger.close)
            adapter_receipt(trainer.weight_update_meta.path, 1).write_text(
                json.dumps(dict(revision=1, weight_sha256="b" * 64))
            )
            with patch.object(
                PPOTrainer, "_update_weights_and_publish_version", side_effect=[RuntimeError, None]
            ):
                with self.assertRaises(RuntimeError):
                    trainer._update_weights_and_publish_version("meta", 1)
                self.assertEqual(len(read_ledger(trainer.ledger.path)[0]), 1)
                trainer._update_weights_and_publish_version("meta", 1)
            event = read_ledger(trainer.ledger.path)[0][-1]
            self.assertEqual(
                (event["kind"], event["revision"], event["weight_sha256"]), ("published", 1, "b" * 64)
            )
            self.assertEqual(event["queue"], dict(accepted=2, rejected=1, running=3))
            self.assertEqual(event["completed_before_publish"], 3)

    def test_exported_adapters_outlive_the_transport_directory(self):
        import shutil

        import torch
        from areal import PPOTrainer
        from areal.engine.fsdp_engine import FSDPPPOActor
        from safetensors.torch import save_file
        from roboareal.backends.publication import adapter_digest
        from roboareal.rollout.ledger import Ledger, role_path
        from roboareal.rollout.policies import policy_path
        from roboareal.trainer.robot_actor import RobotActor, RobotTrainer

        def export(path, value):
            Path(path).mkdir(parents=True, exist_ok=True)
            (Path(path) / "adapter_config.json").write_text("{}")
            save_file({"q.lora_A.weight": torch.full((2,), value)}, Path(path) / "adapter_model.safetensors")
            return str(path)

        with tempfile.TemporaryDirectory() as tmp:
            root, transport = Path(tmp) / "trial", Path(tmp) / "transport"
            name = f"{1:020d}-{'0' * 8}"
            trainer = object.__new__(RobotTrainer)
            trainer.learner_path = role_path(root, "learner", name)
            trainer.ledger = Ledger(role_path(root, "controller", name), "controller", durable=True)
            self.addCleanup(trainer.ledger.close)
            trainer.config = SimpleNamespace(
                experiment_name="e", trial_name="t", cluster=SimpleNamespace(fileroot=tmp)
            )
            trainer.actor = SimpleNamespace()
            initial = transport / "initial"
            with (
                patch.object(PPOTrainer, "_save_initial_lora_weights", lambda self: export(initial, 0.0)),
                patch(
                    "roboareal.trainer.robot_actor.WeightUpdateMeta.from_disk",
                    return_value=SimpleNamespace(path=str(transport / "weight_update")),
                ),
            ):
                trainer._save_initial_lora_weights()
            self.assertEqual(trainer.actor.initial_adapter, str(initial))
            actor = object.__new__(RobotActor)
            with (
                patch.object(FSDPPPOActor, "_save_lora_to_hf", lambda self, path: export(path, 1.0)),
                patch("roboareal.trainer.robot_actor.dist.get_rank", return_value=1) as rank,
            ):
                actor.trial = root
                actor._save_lora_to_hf(str(transport / "weight_update_v1"))
                self.assertEqual(len(list((root / "policies").iterdir())), 1)
                rank.return_value = 0
                actor._save_lora_to_hf(str(transport / "weight_update_v1"))
                # Recovery exports before any batch has named the trial.
                actor.trial = None
                actor._save_lora_to_hf(str(transport / "weight_update_v1"))
            digests = [adapter_digest(p) for p in (initial, transport / "weight_update_v1")]
            shutil.rmtree(transport)
            for revision, digest in enumerate(digests):
                self.assertEqual(adapter_digest(policy_path(root, revision, digest)), digest)

    def test_terminal_summary_is_excluded(self):
        from roboareal.inference.areal_proxy import Capture
        from roboareal.rollout.pinned import select_interactions

        capture = Capture(3)
        records = {}
        for idx, start in enumerate([12, 25]):
            group = toy_group([2], [1], [1.0])
            group["rewards"] = group["logprobs"].new_ones(1)
            records[idx] = SimpleNamespace(to_tensor_dict=lambda row=group: row)
            capture.append(
                SimpleNamespace(
                    input_tokens=[5, 5],
                    output_tokens=[6, 6],
                    output_versions=[3, 3],
                    output_logprobs=[-0.5, -0.5],
                ),
                start,
                start + 3,
            )
        selected = select_interactions(
            records, capture, dict(timing=dict(start_ns=10, end_ns=30, terminal_ns=20), reward=1.0)
        )
        self.assertEqual(list(selected), [0])

    def test_digest_is_persisted_before_transport_cleanup(self):
        import torch
        from safetensors.torch import save_file
        from roboareal.trainer.robot_actor import record_adapter
        from roboareal.rollout.pinned import read_policy
        from roboareal.backends.publication import adapter_digest

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "weight_update"
            with tempfile.TemporaryDirectory(dir=tmp) as folder:
                path = Path(folder)
                save_file({"q.lora_A.weight": torch.ones(2)}, path / "adapter_model.safetensors")
                digest = adapter_digest(path)
                record_adapter(path, base, 1)
                record_adapter(path, base, 1)  # idempotent on recovery
                save_file({"q.lora_A.weight": torch.zeros(2)}, path / "adapter_model.safetensors")
                with self.assertRaisesRegex(ValueError, "Different LoRA"):
                    record_adapter(path, base, 1)
            self.assertEqual(read_policy(base, "arm", 1)["weight_sha256"], digest)
