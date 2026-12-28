import asyncio
import importlib.util
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from roboareal.backends.publication import store_json


@unittest.skipUnless(importlib.util.find_spec("areal"), "requires AReaL v2.1.1")
class AsyncTrainerTests(unittest.TestCase):
    def test_full_update_waits_for_an_agent_between_calls(self):
        from roboareal.rollout.groups import RolloutGroups

        async def exercise(root):
            started, release = asyncio.Event(), asyncio.Event()
            current = {"revision": 0, "weight_sha256": "a" * 64}
            versions = []

            async def backend(group, binding, *args):
                if group == 0:
                    started.set()
                    await release.wait()
                versions.append(binding["revision"])
                return [
                    dict(identity=str(i), policy_version=binding["weight_sha256"][:16], reward=i)
                    for i in range(2)
                ]

            args = SimpleNamespace(
                output=root, render_gpus=[1], max_groups=2, max_lag=1, group_size=2, episode_timeout=1
            )
            flow = RolloutGroups(args, root, None, backend=backend)
            with patch("roboareal.rollout.groups.active_binding", side_effect=lambda _: dict(current)):
                first = asyncio.create_task(flow.arun_episode(None, {}))
                await started.wait()
                barrier = asyncio.create_task(asyncio.to_thread(flow.quiesce))
                while not flow.paused:
                    await asyncio.sleep(0.001)
                self.assertFalse(barrier.done())
                second = asyncio.create_task(flow.arun_episode(None, {}))
                release.set()
                await first
                await barrier
                self.assertEqual(flow.collecting, set())
                self.assertFalse(second.done())
                current.update(revision=1, weight_sha256="b" * 64)
                flow.reopen()
                await asyncio.wait_for(second, 1)
                self.assertEqual(versions, [0, 1])

        with tempfile.TemporaryDirectory() as directory:
            asyncio.run(exercise(Path(directory)))

    def test_failed_agent_drains_before_publication(self):
        from roboareal.rollout.groups import RolloutGroups

        async def backend(*args):
            raise OSError("worker lost")

        with (
            tempfile.TemporaryDirectory() as directory,
            patch(
                "roboareal.rollout.groups.active_binding",
                return_value={"revision": 0, "weight_sha256": "a" * 64},
            ),
        ):
            args = SimpleNamespace(
                output=Path(directory),
                render_gpus=[1],
                max_groups=1,
                max_lag=1,
                group_size=2,
                episode_timeout=0.1,
            )
            flow = RolloutGroups(args, None, None, backend=backend)
            self.assertIsNone(asyncio.run(flow.arun_episode(None, {})))
            flow.quiesce()
            self.assertEqual(flow.collecting, set())
            self.assertEqual(flow.reserved, set())

    def test_budget_drains_last_group_before_sending_end_of_input(self):
        from roboareal.rollout.groups import RolloutGroups

        async def exercise(root):
            async def backend(*args):
                return [dict(identity=str(i), policy_version="a" * 16, reward=i) for i in range(2)]

            args = SimpleNamespace(output=root, render_gpus=[1], max_groups=1, max_lag=2, group_size=2)
            with patch(
                "roboareal.rollout.groups.active_binding",
                return_value={"revision": 0, "weight_sha256": "a" * 64},
            ):
                flow = RolloutGroups(args, root, None, backend=backend, budget=2)
                first = await flow.arun_episode(None, {})
                self.assertTrue(flow.accept(first))
                waiting = asyncio.create_task(flow.arun_episode(None, {}))
                await asyncio.sleep(0.08)
                self.assertFalse(waiting.done())
                self.assertFalse(flow.has_capacity())
                flow.check(first, "consumption")
                self.assertEqual(await asyncio.wait_for(waiting, 1), {"exhausted": True})

        with tempfile.TemporaryDirectory() as directory:
            asyncio.run(exercise(Path(directory)))

    def test_rollout_budget_replaces_equal_rewards_and_stops_after_final_acceptance(self):
        from roboareal.rollout.groups import RolloutGroups

        async def exercise(root):
            async def backend(group, binding, *unused):
                return [dict(identity=str(i), policy_version="a" * 16, reward=group * i) for i in range(2)]

            args = SimpleNamespace(output=root, render_gpus=[1], max_groups=4, max_lag=1, group_size=2)
            policy = {"revision": 1, "weight_sha256": "a" * 64}
            with patch("roboareal.rollout.groups.active_binding", return_value=policy):
                flow = RolloutGroups(args, root, None, backend=backend, budget=1)
                first = await flow.arun_episode(None, {})
                self.assertFalse(flow.has_capacity())
                self.assertFalse(flow.accept(first))
                self.assertTrue(flow.has_capacity())
                second = await flow.arun_episode(None, {})
                self.assertTrue(flow.accept(second))
                waiting = asyncio.create_task(flow.arun_episode(None, {}))
                await asyncio.sleep(0.1)
                self.assertFalse(waiting.done())
                self.assertFalse((root / "groups/0002").exists())
                flow.stopping.set()
                self.assertIsNone(await asyncio.wait_for(waiting, 1))
                self.assertFalse(flow.has_capacity())

        with tempfile.TemporaryDirectory() as directory:
            asyncio.run(exercise(Path(directory)))

    def test_resumed_group_uses_saved_episodes_without_calling_worker(self):
        from roboareal.rollout.groups import RolloutGroups

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "groups" / "0003"
            output.mkdir(parents=True)
            stored = {"group": 3, "episodes": [{"identity": "saved"}]}
            store_json(output / "rollouts.json", stored)
            backend = Mock(side_effect=AssertionError("Saved groups must never restart the simulator"))
            args = SimpleNamespace(output=root, render_gpus=[], max_groups=20)
            workflow = RolloutGroups(args, root, None, backend=backend, backlog=([3], 4))
            self.assertEqual(asyncio.run(workflow.arun_episode(None, {})), stored)
            backend.assert_not_called()

    def test_agent_trainer_drives_two_updates_through_native_train(self):
        from areal.api.cli_args import PPOConfig
        from areal.trainer.rl_trainer import PPOTrainer

        from roboareal.rollout.groups import RolloutGroups
        from roboareal.trainer.async_train import AgentTrainer

        self.assertIs(AgentTrainer.train, PPOTrainer.train)
        config = PPOConfig(total_train_epochs=1, total_train_steps=2, dynamic_bs=True)
        actor = Mock()
        actor.prepare_batch.side_effect = [[{"batch": 1}], [{"batch": 2}]]
        actor.compute_advantages.side_effect = lambda rows, **kwargs: rows
        rollout = Mock()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            workflow = RolloutGroups(SimpleNamespace(render_gpus=[]), root, None, backend=Mock())
            trainer = AgentTrainer(config, actor, rollout, "", root, root, 2, 3)
            with (
                patch.object(trainer, "_update_weights_and_publish_version") as publish,
                patch.object(trainer, "_export_and_commit_stats"),
                patch("areal.trainer.rl_trainer.is_single_controller", return_value=False),
            ):
                trainer.train(workflow=workflow)
            self.assertEqual([entry.args[1] for entry in publish.call_args_list], [1, 2])
            self.assertEqual(actor.ppo_update.call_count, 2)
            self.assertEqual(actor.step_lr_scheduler.call_count, 2)
            self.assertEqual(rollout.pause.call_count, 2)
            rollout.resume.assert_called_once_with()

    def test_native_queue_rejects_late_group_and_reclaims_expired_ready_slot(self):
        from areal.api.cli_args import InferenceEngineConfig
        from areal.infra.workflow_executor import WorkflowExecutor

        from roboareal.rollout.groups import RolloutGroups, reject_ready_group

        class VersionProvider:
            revision = 3

            def get_version(self):
                return self.revision

        admitted = threading.Event()
        release = threading.Event()

        class DelayedGroup:
            async def arun_episode(self, engine, data):
                if data["group"] == 0:
                    admitted.set()
                    if not await asyncio.to_thread(release.wait, 10):
                        raise TimeoutError("The test never released the pending group")
                return data

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for index in range(3):
                (root / "groups" / f"{index:04d}").mkdir(parents=True)
            provider = VersionProvider()

            def publish(revision):
                alias = f"v{revision}"
                store_json(
                    root / f"{alias}.json", {"alias": alias, "revision": revision, "weight_sha256": "a" * 64}
                )
                store_json(root / "active.json", {"alias": alias})
                provider.revision = revision

            def group(index, revision):
                return {"group": index, "policy": {"revision": revision}, "rewards": [0.0, 1.0]}

            publish(3)
            args = SimpleNamespace(output=root, max_lag=1, render_gpus=[])
            workflow = RolloutGroups(args, root, None, backend=Mock())
            executor = WorkflowExecutor(
                InferenceEngineConfig(
                    consumer_batch_size=1, max_head_offpolicyness=1, check_trajectory_format=False
                ),
                provider,
            )
            executor.initialize(train_data_parallel_size=1)
            manager = executor.staleness_manager
            manager.on_version_recovered(3)
            delayed = DelayedGroup()
            try:
                task = executor.submit(group(0, 3), delayed, should_accept_fn=workflow.accept)
                self.assertTrue(admitted.wait(5))
                publish(5)
                release.set()
                self.assertIsNone(executor.wait_for_task(task, timeout=5))
                self.assertEqual(manager.get_stats().rejected, 1)
                task = executor.submit(group(1, 4), delayed, should_accept_fn=workflow.accept)
                ready = executor.wait_for_task(task, timeout=5)
                self.assertEqual(workflow.check(ready, "consumption")["lag"], 1)
                self.assertTrue(workflow.check(ready, "consumption")["accepted"])
                before = manager.get_stats().accepted
                publish(6)
                self.assertEqual(workflow.check(ready, "consumption")["reason"], "stale")
                reject_ready_group(manager)
                self.assertEqual(manager.get_stats().accepted, before - 1)
                self.assertEqual(manager.get_stats().rejected, 2)
                tied = group(2, 6)
                tied["rewards"] = [0.0, 0.0]
                self.assertEqual(workflow.check(tied, "completion")["reason"], "equal_rewards")
            finally:
                release.set()
                executor.destroy()
