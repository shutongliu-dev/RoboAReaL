"""Compare two AReaL PPO updates on CPU FSDP2 with the dense episode objective."""

from collections import namedtuple
from datetime import timedelta
import logging
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from test_cluster_semantics import toy_group


def exercise_actor(rank, world_size, folder):
    import torch
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import fully_shard
    from areal.api.cli_args import GRPOConfig, parse_cli_args, to_structured_cfg
    from omegaconf import OmegaConf

    from roboareal.trainer.robot_actor import RobotActor

    # FSDP registers its backward hooks on tensors in a pytree, as with HF ModelOutput.
    Output = namedtuple("Output", ["logits"])

    class TinyPolicy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.head = torch.nn.Embedding(8, 8)
            torch.nn.init.zeros_(self.head.weight)

        def forward(self, input_ids, logits_to_keep, **kwargs):
            return Output(logits=self.head(input_ids.reshape(-1)[logits_to_keep]).unsqueeze(0))

    root = Path(folder)
    dist.init_process_group("gloo", init_method=(root / "store").as_uri(),
                            rank=rank, world_size=world_size, timeout=timedelta(seconds=80))
    try:
        cfg = Path(__file__).resolve().parents[1] / "configs/cluster/libero-6gpu.yaml"
        raw, _ = parse_cli_args(["--config", str(cfg)])
        actor = RobotActor(OmegaConf.to_object(to_structured_cfg(raw, GRPOConfig)).actor)
        actor._initialized = True
        actor.rank = actor.dp_rank = rank
        actor._cpu_group = actor.dp_group = dist.group.WORLD
        actor.logger = logging.getLogger(__name__)
        actor.device = torch.device("cpu")
        actor.parallel_helper = SimpleNamespace(sp_size=1, tp_size=1, dp_size=world_size)
        mesh = init_device_mesh("cpu", (world_size, 1), mesh_dim_names=("dp_sp", "tp"))
        actor.world_mesh = mesh
        actor.model = fully_shard(TinyPolicy(), mesh=mesh["dp_sp"], reshard_after_forward=True)
        actor.optimizer = torch.optim.SGD(actor.model.parameters(), lr=.1)
        actor.lr_scheduler = torch.optim.lr_scheduler.LambdaLR(actor.optimizer, lambda _: 1.)

        for version in range(2):
            actor.set_version(version)
            lengths = [1, 2] if rank == 0 else [1, 2, 3]
            group = toy_group(lengths, [1, len(lengths) - 1], [0., 1.], revision=version)
            group["input_ids"][0, 2] = 7
            group["robot_dispatch"] = [dict(id=f"{rank + world_size * version:032x}", revision=version)] * len(lengths)
            group["multi_modal_input"] = [{} for _ in lengths]
            logp, = actor.compute_logp([group])
            group["prox_logp"] = logp
            group["logprobs"] = logp.reshape_as(group["loss_mask"]).roll(1, -1)
            data = actor.compute_advantages([group], max_lag=1, ledger=root / "learner.jsonl")
            before = actor.model.head.weight.full_tensor().detach().clone()
            actor.ppo_update(data)
            after = actor.model.head.weight.full_tensor().detach()
            # Independent dense objective over all four episodes. At the behavior
            # policy the PPO ratio is one. The winning episodes use 2 and 5
            # supervised tokens respectively, the latter split across two calls.
            dense = before.requires_grad_()
            scores = dense.log_softmax(-1)
            advantage = .5 / (2 ** -.5 + 1e-6)
            good = (scores[5, 6] + scores[6, 6]) / 2 + (2 * scores[5, 6] + 3 * scores[6, 6]) / 5
            loss = advantage * (2 * scores[5, 7] - good) / 4
            grad, = torch.autograd.grad(loss, dense)
            torch.testing.assert_close(after, before - .1 * grad, rtol=1e-5, atol=1e-6)
        if rank == 0:
            actor.ledger.close()
    finally:
        dist.destroy_process_group()


@unittest.skipUnless(os.getenv("ROBOAREAL_TEST_PROCESSOR"), "requires AReaL and the Qwen processor")
class NativeUpdateTests(unittest.TestCase):
    def test_two_sharded_updates(self):
        import torch.multiprocessing as mp
        from roboareal.rollout.ledger import read_ledger

        with tempfile.TemporaryDirectory() as tmp, patch.dict(
            os.environ, TORCH_COMPILE_DISABLE="1", MODEL=os.environ["ROBOAREAL_TEST_PROCESSOR"], AREAL_ROOT=tmp
        ):
            mp.spawn(exercise_actor, args=(2, tmp), nprocs=2)
            events, damage = read_ledger(Path(tmp) / "learner.jsonl")
            self.assertFalse(any(damage.values()))
            self.assertEqual([e["kind"] for e in events], ["open", "step", "step"])
            self.assertEqual([e["revision"] for e in events[1:]], [1, 2])
            for step in events[1:]:
                self.assertTrue(step["applied"])
                self.assertEqual(step["rank_tokens"], [3, 6])
                self.assertGreater(step["grad_norm"], 0.)
