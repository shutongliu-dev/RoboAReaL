"""Pin the AReaL 2.1.1 boundaries used by native group accounting."""

import importlib.util
import inspect
from types import SimpleNamespace
import unittest


def names(function):
    return list(inspect.signature(function).parameters)


@unittest.skipUnless(importlib.util.find_spec("areal"), "requires AReaL v2.1.1")
class ControllerContractTests(unittest.TestCase):
    def test_batches_flow_through_the_actor_controller(self):
        from areal.infra.controller.rollout_controller import RolloutController
        from areal.trainer.ppo.actor import PPOActorController

        expected = ["self", "dataloader", "workflow", "workflow_kwargs", "should_accept_fn", "group_size", "dynamic_bs"]
        self.assertEqual(names(PPOActorController.prepare_batch)[:7], expected)
        self.assertEqual(names(RolloutController.prepare_batch), names(PPOActorController.prepare_batch))

    def test_controller_owns_the_acceptance_counters(self):
        from areal.infra.controller.rollout_controller import RolloutController
        from areal.infra.staleness_manager import StalenessManager

        self.assertIsInstance(inspect.getattr_static(RolloutController, "staleness_manager", None), property)
        manager = StalenessManager(version_provider=type("V", (), {"get_version": lambda self: 0})(),
                                   max_concurrent_rollouts=16, consumer_batch_size=8, max_staleness=1)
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

        self.assertEqual(names(PPOTrainer._update_weights_and_publish_version), ["self", "meta", "new_version"])

    def test_group_metadata_crosses_the_remote_tensor_boundary(self):
        import torch
        from areal.experimental.openai.types import concat_tensor_interactions
        from areal.infra.rpc.rtensor import RTensor

        records = {}
        for sample in range(2):
            mask = torch.tensor([[0, 1, 1]])
            row = dict(input_ids=mask + 5, attention_mask=mask.bool() | True, loss_mask=mask,
                       logprobs=mask.float(), versions=mask, rewards=torch.tensor([float(sample)]),
                       robot_dispatch=[dict(id="a" * 32, revision=3)])
            records[str(sample)] = SimpleNamespace(
                to_tensor_dict=lambda row=row: row, rollout_index=sample, rollout_reward=float(sample),
                reward=float(sample), original_reward=float(sample))
        group = concat_tensor_interactions(records)
        self.assertEqual(group["robot_dispatch"], [dict(id="a" * 32, revision=3)] * 2)
        remote = RTensor.remotize(group, node_addr="127.0.0.1:1")
        self.assertIsInstance(remote["versions"], RTensor)
        self.assertEqual(remote["robot_dispatch"], group["robot_dispatch"])
        self.assertEqual(remote["rollout_group"].rewards, (0., 1.))
        from areal.infra.rpc.serialization import deserialize_value, serialize_value

        wire = deserialize_value(serialize_value(group))
        self.assertEqual(wire["robot_dispatch"], group["robot_dispatch"])
        # Tuples arrive as lists at the actor.
        self.assertEqual(list(wire["rollout_group"].rewards), [0., 1.])

    def test_actor_controller_version_and_release_calls(self):
        from areal.trainer.ppo.actor import PPOActorController

        self.assertEqual(names(PPOActorController.get_version), ["self"])
        release = inspect.signature(PPOActorController.clear_batches)
        self.assertEqual([p.kind for p in release.parameters.values()][1:], [inspect.Parameter.VAR_POSITIONAL])

    def test_recovery_reports_the_last_completed_step(self):
        import dataclasses
        from areal.api.io_struct import StepInfo
        from areal.utils.recover import RecoverInfo

        self.assertIn("last_step_info", {f.name for f in dataclasses.fields(RecoverInfo)})
        self.assertIn("global_step", {f.name for f in dataclasses.fields(StepInfo)})


if __name__ == "__main__":
    unittest.main()
