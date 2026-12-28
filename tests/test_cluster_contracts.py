"""Pin the AReaL 2.1.1 boundaries used by native group accounting."""

import asyncio
import importlib.util
import inspect
from io import BytesIO
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from recipes.libero import native_runtime


def names(function):
    return list(inspect.signature(function).parameters)


class RuntimeTests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("packaging"), "requires version comparison")
    def test_gated_delta_backward_check_follows_fla_dispatch(self):
        with (
            patch.dict(native_runtime.os.environ, clear=True),
            patch.object(native_runtime, "find_spec", return_value=True) as available,
            patch.object(native_runtime, "version", return_value="3.5.0") as version,
            patch.object(
                native_runtime, "import_module", side_effect=ValueError("TVM registry conflict")
            ) as load,
        ):
            native_runtime.check_tilelang(False)
            load.assert_not_called()
            with self.assertRaisesRegex(RuntimeError, "FLA backward"):
                native_runtime.check_tilelang(True)
            load.assert_called_once_with("tilelang")
            load.reset_mock()
            version.return_value = "3.3.0"
            native_runtime.check_tilelang(True)
            native_runtime.os.environ["FLA_TILELANG"] = "0"
            version.return_value = "3.5.0"
            native_runtime.check_tilelang(True)
            native_runtime.os.environ["FLA_TILELANG"] = "1"
            available.return_value = None
            native_runtime.check_tilelang(True)
            load.assert_not_called()

    def test_gated_query_needs_a_larger_lora_buffer_but_output_does_not(self):
        def linear(inputs, outputs):
            return SimpleNamespace(in_features=inputs, out_features=outputs)

        layer = SimpleNamespace(
            q_proj=linear(2560, 8192),
            k_proj=linear(2560, 1024),
            v_proj=linear(2560, 1024),
            o_proj=linear(4096, 2560),
        )
        dims = dict(qkv_proj=(2560, 6144), o_proj=(4096, 2560))
        with self.assertRaisesRegex(RuntimeError, "qkv_proj.*10240.*6144"):
            native_runtime.check_lora_shapes(layer, dims.get)
        dims["qkv_proj"] = (2560, 10240)
        native_runtime.check_lora_shapes(layer, dims.get)
        dims["o_proj"] = (8192, 2560)
        with self.assertRaisesRegex(RuntimeError, "o_proj"):
            native_runtime.check_lora_shapes(layer, dims.get)

    def test_compiler_probe_builds_only_an_object_and_reports_missing_cxx20(self):
        def compile_command(command, **kwargs):
            source = Path(command[command.index("-c") + 1])
            self.assertIn("<concepts>", source.read_text())
            self.assertTrue(kwargs["check"])
            self.assertIn("-std=c++20", command)
            self.assertTrue(command[-1].endswith(".o"))
            raise FileNotFoundError

        with (
            patch.dict(native_runtime.os.environ, CUDA_HOME="/test/cu"),
            patch.object(native_runtime.subprocess, "run", side_effect=compile_command),
            self.assertRaisesRegex(RuntimeError, "C\\+\\+20"),
        ):
            native_runtime.check_compiler()

    def test_scheduler_contract_is_checked_without_launching(self):
        def configure(a, b, c, d, e, f, g):
            self.fail("the scheduler must not run in preflight")

        scheduler = SimpleNamespace(Scheduler=object, configure_scheduler_process=configure)
        with self.assertRaisesRegex(RuntimeError, "configure_scheduler"):
            native_runtime.check_scheduler(scheduler)
        scheduler.configure_scheduler = lambda a, b: None
        with self.assertRaisesRegex(RuntimeError, "0.5.10.post1"):
            native_runtime.check_scheduler(scheduler)
        scheduler.configure_scheduler = configure
        native_runtime.check_scheduler(scheduler)

    @unittest.skipUnless(importlib.util.find_spec("packaging"), "requires the native training environment")
    def test_cutlass_jit_signature(self):
        ffi = SimpleNamespace(make_kwargs_wrapper=lambda target, arg_names: None)
        with (
            patch.object(native_runtime, "version", return_value="4.9.0") as release,
            patch.object(native_runtime, "import_module", return_value=ffi) as load,
        ):
            with self.assertRaisesRegex(RuntimeError, "map_dataclass_to_tuple"):
                native_runtime.check_cutlass()
            ffi.make_kwargs_wrapper = lambda target, arg_names, map_dataclass_to_tuple=None: None
            native_runtime.check_cutlass()
            release.return_value = "4.4.2"
            load.reset_mock()
            native_runtime.check_cutlass()
            load.assert_not_called()


@unittest.skipUnless(importlib.util.find_spec("areal"), "requires AReaL v2.1.1")
class ControllerContractTests(unittest.TestCase):
    def test_destroy_restores_only_paused_single_rank_allocations_before_freeing(self):
        from roboareal.trainer.robot_actor import FSDPPPOActor, RobotActor

        actor = RobotActor.__new__(RobotActor)
        calls = []
        with (
            patch.object(FSDPPPOActor, "onload", side_effect=lambda: calls.append("resume")),
            patch.object(FSDPPPOActor, "destroy", side_effect=lambda: calls.append("free")),
        ):
            for ranks, paused in [(1, True), (1, False), (2, True)]:
                actor.world_size, actor.is_offload = ranks, paused
                actor.destroy()
        self.assertEqual(calls, ["resume", "free", "free", "free"])

    def test_duplicate_single_rank_actor_offload_does_not_pause_twice(self):
        from roboareal.trainer.robot_actor import FSDPPPOActor, RobotActor

        actor = RobotActor.__new__(RobotActor)
        actor.world_size, actor.is_offload = 1, False
        with patch.object(
            FSDPPPOActor, "offload", side_effect=lambda: setattr(actor, "is_offload", True)
        ) as pause:
            actor.offload()
            actor.offload()
            pause.assert_called_once()
            actor.is_offload = False  # Onload before the next training step.
            actor.offload()
            self.assertEqual(pause.call_count, 2)

    def test_only_the_offloaded_single_rank_uses_gloo_for_control_rpcs(self):
        from areal.infra.rpc.guard.engine_blueprint import resolve_broadcast_target
        from roboareal.trainer.robot_actor import RobotActor

        actor = RobotActor.__new__(RobotActor)
        actor._initialized = True
        actor._cpu_group, actor.mp_group = object(), object()
        actor.world_size, actor.is_offload = 1, True
        for method in ("connect_engine", "onload", "set_version", "destroy"):
            self.assertEqual(resolve_broadcast_target(actor, "cuda", method), (actor._cpu_group, "cpu"))
        actor.is_offload = False
        self.assertEqual(resolve_broadcast_target(actor, "cuda", "compute_logp"), (actor.mp_group, "cuda"))
        actor.world_size, actor.is_offload = 2, True
        self.assertIsNone(actor.cpu_model_parallel_group)
        self.assertEqual(resolve_broadcast_target(actor, "cuda", "onload"), (actor.mp_group, "cuda"))

    def test_ready_queue_refunds_do_not_starve_the_worker(self):
        from areal.infra.staleness_manager import StalenessManager
        from roboareal.rollout.groups import reject_ready_group
        from roboareal.rollout.pinned import _worker_admission

        engine = Mock()
        engine.get_version.return_value = 0
        controller, worker = [
            StalenessManager(engine, max_concurrent_rollouts=2, consumer_batch_size=2, max_staleness=1)
            for _ in range(2)
        ]
        engine.workflow_executor.staleness_manager = worker
        _worker_admission(engine)
        for _ in range(10):
            for manager in (controller, worker):
                self.assertEqual(manager.get_capacity(), 2)
                manager.on_rollout_submitted()
                manager.on_rollout_submitted()
                self.assertEqual(manager.get_capacity(), 0)
                manager.on_rollout_accepted()
                manager.on_rollout_accepted()
            reject_ready_group(controller)
            reject_ready_group(controller)
        for _ in range(4):
            controller.on_rollout_submitted()
            controller.on_rollout_accepted()
        self.assertEqual(controller.get_capacity(), 0)
        self.assertEqual(worker.get_capacity(), 2)
        self.assertEqual(controller.max_staleness, 1)

    def test_broken_groups_escalate_once_per_dispatch_and_valid_groups_reset_the_streak(self):
        from areal.infra import workflow_context
        from areal.infra.remote_inf_engine import GroupedRolloutWorkflow
        from areal.infra.workflow_executor import WorkflowContractError
        from roboareal.rollout import pinned

        async def run():
            engine = Mock()
            engine.get_version.return_value = 0
            robot = dict(groups_per_epoch=4, max_failed_groups=2)
            pool = SimpleNamespace(ledger=Mock())

            async def group(fail):
                wf = pinned.PinnedRobotWorkflow(
                    robot=robot, output="unused", model_name="default", update_path="test"
                )

                async def sample(engine, pool, ctx, index):
                    await wf._binding
                    if fail:
                        raise OSError("simulator unavailable")
                    return {"valid": True}, 0.0

                wf._sample = sample
                workflow_context.set(workflow_context.WorkflowContext(task_id=5, group_size=3))
                with patch.object(pinned, "_pool", return_value=pool), patch.object(pinned, "read_policy"):
                    if fail:
                        grouped = GroupedRolloutWorkflow(wf, 3, Mock(), drop_incomplete_group=True)
                        await grouped.arun_episode(engine, {"robot_group": 0})
                    else:
                        # Equal-reward samples are valid even though the
                        # dynamic filter later rejects this entire group.
                        for idx in range(3):
                            workflow_context.set(
                                workflow_context.WorkflowContext(task_id=5, group_size=3, sample_idx=idx)
                            )
                            await wf.arun_episode(engine, {"robot_group": 0})
                        self.assertEqual(pool.ledger.append.call_args.kwargs["reason"], "equal_reward")

            with self.assertRaises(OSError):
                await group(True)
            for _ in range(4):
                await group(False)
            with self.assertRaises(OSError):
                await group(True)
            with self.assertRaisesRegex(WorkflowContractError, "2 consecutive robot groups"):
                await group(True)

        asyncio.run(run())

    def test_partial_start_releases_only_this_local_scheduler(self):
        from areal import PPOTrainer
        from areal.infra.scheduler.local import LocalScheduler
        from roboareal.trainer.robot_actor import RobotTrainer

        for local, failure in [(True, RuntimeError), (True, KeyboardInterrupt), (False, RuntimeError)]:
            scheduler = Mock(spec=LocalScheduler) if local else Mock()
            actor = Mock()

            def partial_start(trainer, *args):
                trainer.scheduler, trainer.actor = scheduler, actor
                raise failure("rollout launch failed")

            with (
                self.subTest(local=local, failure=failure),
                patch.object(PPOTrainer, "_init_impl", partial_start),
                self.assertRaisesRegex(failure, "rollout launch failed"),
            ):
                RobotTrainer(None, ledger=None, learner_path=None)
            actor.destroy.assert_called_once_with()
            if local:
                scheduler.delete_workers.assert_called_once_with(reverse_order=True)
            else:
                scheduler.delete_workers.assert_not_called()

    def test_batches_flow_through_the_actor_controller(self):
        from areal.infra.controller.rollout_controller import RolloutController
        from areal.trainer.ppo.actor import PPOActorController

        expected = [
            "self",
            "dataloader",
            "workflow",
            "workflow_kwargs",
            "should_accept_fn",
            "group_size",
            "dynamic_bs",
        ]
        self.assertEqual(names(PPOActorController.prepare_batch)[:7], expected)
        self.assertEqual(names(RolloutController.prepare_batch), names(PPOActorController.prepare_batch))

    def test_controller_owns_the_acceptance_counters(self):
        from areal.infra.controller.rollout_controller import RolloutController
        from areal.infra.staleness_manager import StalenessManager

        self.assertIsInstance(inspect.getattr_static(RolloutController, "staleness_manager", None), property)
        manager = StalenessManager(
            version_provider=type("V", (), {"get_version": lambda self: 0})(),
            max_concurrent_rollouts=16,
            consumer_batch_size=8,
            max_staleness=1,
        )
        self.assertEqual(manager.get_capacity(), 16)
        # An accepted group holds its slot until the policy advances. A result
        # dropped after acceptance must be returned or capacity leaks away.
        for _ in range(16):
            manager.on_rollout_submitted()
            manager.on_rollout_accepted()
        self.assertEqual(manager.get_capacity(), 0)
        stats = manager.get_stats()
        self.assertEqual((stats.accepted, stats.rejected, stats.running), (16, 0, 0))

    def test_publication_precedes_statistics_in_the_trainer(self):
        from areal import PPOTrainer

        self.assertEqual(
            names(PPOTrainer._update_weights_and_publish_version), ["self", "meta", "new_version"]
        )

    def test_best_effort_load_must_be_visible_on_every_replica_before_version_advance(self):
        from areal.api.io_struct import WeightUpdateMeta
        from areal.trainer.ppo.actor import PPOActorController
        from roboareal.trainer.robot_actor import RobotController, RobotTrainer, adapter_receipt

        with tempfile.TemporaryDirectory() as tmp:
            meta = WeightUpdateMeta.from_disk("experiment", "trial", tmp, use_lora=True, lora_name="libero")
            new = meta.with_version(1)
            receipt = adapter_receipt(meta.path, 1)
            receipt.parent.mkdir(parents=True, exist_ok=True)
            receipt.write_text(json.dumps(dict(revision=1, weight_sha256="c" * 64)))
            actor = object.__new__(RobotController)
            actor.initial_adapter = str(Path(tmp) / "initial_lora")
            actor.set_version = Mock()
            trainer = object.__new__(RobotTrainer)
            trainer.actor, trainer.critic, trainer.eval_rollout = actor, None, None
            trainer.config, trainer.ledger, trainer.weight_update_meta = Mock(), Mock(), meta
            rollout = actor.rollout = trainer.rollout = Mock()
            rollout.workers = [Mock(), Mock()]
            rollout.server_infos = [SimpleNamespace(host="127.0.0.1", port=p) for p in (8001, 8002)]
            initial = dict(id="libero-v0", root=actor.initial_adapter)
            loaded = dict(id="libero-v1", root=new.path)
            replicas = {8001: [initial, loaded], 8002: [initial]}

            def registry(url, *, timeout):
                self.assertTrue(url.endswith("/v1/models"))
                port = int(url.split(":")[-1].split("/")[0])
                return BytesIO(json.dumps(dict(data=replicas[port])).encode())

            with (
                patch("roboareal.backends.publication.urlopen", side_effect=registry),
                patch.object(PPOActorController, "connect_engine"),
                patch.object(PPOActorController, "update_weights"),
                patch.object(trainer, "_is_v1_awex_colocate", return_value=False),
            ):
                actor.connect_engine(rollout, meta)
                # AReaL can return successfully for both a failed load and a
                # retry after a successful load. The two GETs disambiguate.
                for wrong in ([], [dict(loaded, root=actor.initial_adapter)], [loaded, loaded]):
                    replicas[8002] = [initial, *wrong]
                    with self.assertRaisesRegex(ValueError, "libero-v1"):
                        trainer._update_weights_and_publish_version(new, 1)
                actor.set_version.assert_not_called()
                rollout.set_version.assert_not_called()
                trainer.ledger.append.assert_not_called()
                replicas[8002] = [initial, loaded]
                trainer._update_weights_and_publish_version(new, 1)
                actor.set_version.assert_called_once_with(1)
                rollout.set_version.assert_called_once_with(1)
                self.assertEqual(trainer.ledger.append.call_args.args, ("published",))
                rollout.server_infos[1] = rollout.server_infos[0]
                with self.assertRaisesRegex(RuntimeError, "duplicate"):
                    actor.connect_engine(rollout, meta)

    def test_group_metadata_crosses_the_remote_tensor_boundary(self):
        import torch
        from areal.experimental.openai.types import concat_tensor_interactions
        from areal.infra.rpc.rtensor import RTensor

        records = {}
        for sample in range(2):
            mask = torch.tensor([[0, 1, 1]])
            row = dict(
                input_ids=mask + 5,
                attention_mask=mask.bool() | True,
                loss_mask=mask,
                logprobs=mask.float(),
                versions=mask,
                rewards=torch.tensor([float(sample)]),
                robot_dispatch=[dict(id="a" * 32, revision=3)],
            )
            records[str(sample)] = SimpleNamespace(
                to_tensor_dict=lambda row=row: row,
                rollout_index=sample,
                rollout_reward=float(sample),
                reward=float(sample),
                original_reward=float(sample),
            )
        group = concat_tensor_interactions(records)
        self.assertEqual(group["robot_dispatch"], [dict(id="a" * 32, revision=3)] * 2)
        remote = RTensor.remotize(group, node_addr="127.0.0.1:1")
        self.assertIsInstance(remote["versions"], RTensor)
        self.assertEqual(remote["robot_dispatch"], group["robot_dispatch"])
        self.assertEqual(remote["rollout_group"].rewards, (0.0, 1.0))
        from areal.infra.rpc.serialization import deserialize_value, serialize_value

        wire = deserialize_value(serialize_value(group))
        self.assertEqual(wire["robot_dispatch"], group["robot_dispatch"])
        # Tuples arrive as lists at the actor.
        self.assertEqual(list(wire["rollout_group"].rewards), [0.0, 1.0])

    def test_actor_controller_version_and_release_calls(self):
        from areal.trainer.ppo.actor import PPOActorController

        self.assertEqual(names(PPOActorController.get_version), ["self"])
        release = inspect.signature(PPOActorController.clear_batches)
        self.assertEqual(
            [p.kind for p in release.parameters.values()][1:], [inspect.Parameter.VAR_POSITIONAL]
        )

    def test_recovery_reports_the_last_completed_step(self):
        import dataclasses
        from areal.api.io_struct import StepInfo
        from areal.utils.recover import RecoverInfo

        self.assertIn("last_step_info", {f.name for f in dataclasses.fields(RecoverInfo)})
        self.assertIn("global_step", {f.name for f in dataclasses.fields(StepInfo)})


if __name__ == "__main__":
    unittest.main()
