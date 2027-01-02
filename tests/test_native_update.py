"""Compare both AReaL proximal log-probability methods with the dense episode objective."""

from collections import namedtuple
from datetime import timedelta
from importlib.util import find_spec
import logging
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from test_cluster_semantics import toy_group


@unittest.skipUnless(find_spec("torch"), "requires torch")
class ParityTests(unittest.TestCase):
    def check_groups(self, current, stale, *, omit=False):
        import torch
        from roboareal.trainer.logprob_parity import TrainingLogprobs

        audit = TrainingLogprobs()
        batches = []
        for version, values in [(3, current), (2, stale)]:
            raw = torch.tensor([[False] + [True] * len(values)])
            batches.append(
                dict(
                    input_token_loss_mask=raw,
                    loss_mask=raw.roll(-1, -1).float(),
                    versions=torch.where(raw, version, -1),
                    logprobs=torch.zeros_like(raw).float(),
                )
            )
        tagged = audit.label(batches, version=3)
        self.assertNotIn("robot_logp_group", batches[0])
        loss = audit.wrap(lambda logp, entropy, inputs, *, factor: logp.sum() * factor)
        # FSDP reorders microbatches. Unsupervised positions must be ignored.
        for group, values in [(1, stale), (0, current)]:
            if omit and not group:
                continue
            logits = torch.tensor([*values, 20.0], requires_grad=True)
            loss(logits, None, tagged[group], factor=2).backward()
            torch.testing.assert_close(logits.grad, torch.full_like(logits, 2.0))
        return audit.verify(None)

    def test_checks_current_groups_and_tolerates_finite_policy_lag(self):
        mean, p95 = self.check_groups([0.10, 0.12], [1.0, 2.0])
        self.assertAlmostEqual(mean, 0.11)
        self.assertAlmostEqual(p95, 0.119)
        # A tiny failing group cannot be hidden by another group's many tokens.
        with self.assertRaisesRegex(ValueError, "parity"):
            self.check_groups([0.16], [0.0] * 100)
        with self.assertRaisesRegex(ValueError, "parity"):
            self.check_groups([0.0] * 9 + [1.0], [0.0])
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            self.check_groups([0.0], [float("nan")])
        with self.assertRaisesRegex(ValueError, "cover"):
            self.check_groups([0.0], [0.0], omit=True)


def exercise_recovery(actor, mesh, root):
    """Resume the same next AdamW step from compact and stock DCP."""
    import torch
    from torch.distributed.checkpoint import FileSystemReader
    from torch.distributed.fsdp import fully_shard
    from areal.engine.fsdp_engine import FSDPPPOActor

    class Policy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.base = torch.nn.Embedding(8, 8)
            self.tied = torch.nn.Linear(8, 8, bias=False)
            self.tied.weight = self.base.weight
            self.base.requires_grad_(False)
            self.adapter = torch.nn.Linear(8, 8, bias=False)
            self.register_buffer("count", torch.tensor(0))

        def forward(self, x):
            return self.adapter(self.base(x))

    def initialize():
        torch.manual_seed(45)
        actor.model = fully_shard(Policy(), mesh=mesh, reshard_after_forward=True)
        actor.optimizer = torch.optim.AdamW(actor.model.adapter.parameters(), lr=0.01)

    def advance(index):
        actor.optimizer.zero_grad()
        actor.model(torch.tensor([index, 2, 3], device=actor.device)).square().sum().backward()
        actor.optimizer.step()
        actor.model.count.add_(1)
        return actor.model.adapter.weight.full_tensor().detach().clone()

    initialize()
    first = advance(1)
    full, compact = str(root / "full"), str(root / "compact")
    FSDPPPOActor._save_to_dcp(actor, full, True)
    actor._save_to_dcp(compact, True)
    keys = FileSystemReader(compact).read_metadata().state_dict_metadata
    assert {k for k in keys if k.startswith("dcp.model.")} == {"dcp.model.adapter.weight", "dcp.model.count"}
    assert any(k.startswith("dcp.optim.") for k in keys)
    expected = advance(6)
    assert not torch.equal(first, expected)
    for path in (compact, full):
        initialize()
        base = actor.model.base.weight.full_tensor().clone()
        actor._load_from_dcp(path, True)
        assert actor.model.count.item() == 1
        torch.testing.assert_close(actor.model.base.weight.full_tensor(), base, rtol=0, atol=0)
        torch.testing.assert_close(actor.model.adapter.weight.full_tensor(), first, rtol=0, atol=0)
        torch.testing.assert_close(advance(6), expected, rtol=0, atol=0)


def exercise_frozen_lora(rank, mesh, config, root):
    """Run ragged visual PPO updates across a frozen and a trainable FSDP block."""
    import copy
    import json
    import torch
    import torch.distributed as dist
    from areal.infra.rpc.serialization import deserialize_value, serialize_value
    from test_native_prefixes import visual_group
    from torch.distributed.fsdp import fully_shard
    from transformers import AutoModelForImageTextToText
    from roboareal.trainer.robot_actor import RobotActor
    from roboareal.trainer.robot_config import RobotActorConfig
    from test_native_visual import small_qwen_config

    def steps(frozen, packed=False):
        torch.manual_seed(41)
        cfg = copy.deepcopy(config)
        cfg.frozen_inputs = frozen
        cfg.pack_prefix_calls = packed
        cfg.prox_logp_method = "reuse_train_logp"
        cfg.target_modules = ["layers.1.self_attn.q_proj", "layers.1.self_attn.v_proj"]
        # Exercise the same RPC boundary as TrainController.create_engine.
        cfg = deserialize_value(json.loads(json.dumps(serialize_value({"config": cfg}))))["config"]
        assert isinstance(cfg, RobotActorConfig) and cfg.frozen_inputs is frozen
        assert cfg.pack_prefix_calls is packed
        actor = RobotActor(cfg)
        actor._initialized = True
        actor.rank = actor.dp_rank = rank
        actor._cpu_group = actor.dp_group = dist.group.WORLD
        actor.world_mesh = mesh
        actor.device = torch.device("cpu")
        actor.parallel_helper = SimpleNamespace(sp_size=1, tp_size=1, dp_size=dist.get_world_size())
        actor.logger = logging.getLogger(__name__)
        base = AutoModelForImageTextToText.from_config(small_qwen_config(), attn_implementation="eager")
        actor.model_config = base.config
        actor.is_vision_model = True
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        actor.model = base
        actor._apply_peft_wrapper()
        assert (actor.removed_input_hooks > 0) is frozen
        for layer in base.model.language_model.layers:
            fully_shard(layer, mesh=mesh["dp_sp"])
        actor.model = fully_shard(actor.model, mesh=mesh["dp_sp"]).train()
        params = [p for p in actor.model.parameters() if p.requires_grad]
        assert len(params) == 4
        actor.optimizer = torch.optim.SGD(params, lr=0.1)
        actor.lr_scheduler = torch.optim.lr_scheduler.LambdaLR(actor.optimizer, lambda _: 1.0)
        values = []

        def collect(*_):
            grads = torch.cat([p.grad.full_tensor().reshape(-1) for p in params])
            assert grads.norm() > 0
            values.append(grads)

        actor.optimizer.register_step_pre_hook(collect)
        for step in range(2):
            actor.set_version(step)
            # Only the independent path needs an extra dummy visual forward on rank zero.
            group = visual_group(rank, step, packed)
            mask = group["loss_mask"]
            assert mask.sum() == 2 + rank
            assert len(mask) == (2 if packed else 2 + rank)
            (logp,) = actor.compute_logp([group])
            group["logprobs"] = logp.reshape_as(mask).roll(1, -1)
            data = actor.compute_advantages(
                [group], max_lag=1, ledger=root / f"visual-{frozen}-{packed}.jsonl"
            )
            if packed:
                last = actor.receipt["groups"][-1]
                assert (last["calls"], last["learner_rows"]) == (3, 2)
                assert (last["unpacked_input_tokens"], last["input_tokens"]) == (33, 23)
            actor.ppo_update(data)
            values.append(torch.cat([p.detach().full_tensor().reshape(-1) for p in params]))
        if rank == 0:
            actor.ledger.close()
        assert len(values) == 4
        return values

    independent = steps(False)
    torch.testing.assert_close(independent, steps(True), rtol=0, atol=0)
    torch.testing.assert_close(independent, steps(True, packed=True), rtol=1e-5, atol=1e-6)


def exercise_actor(rank, world_size, folder, method, *, cuda=False):
    import torch
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import fully_shard
    from areal.api.cli_args import parse_cli_args, to_structured_cfg
    from omegaconf import OmegaConf

    from roboareal.trainer.robot_actor import RobotActor
    from roboareal.trainer.robot_config import RobotGRPOConfig

    # FSDP registers its backward hooks on tensors in a pytree, as with HF ModelOutput.
    Output = namedtuple("Output", ["logits"])

    class TinyPolicy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.head = torch.nn.Embedding(16, 8)
            torch.nn.init.zeros_(self.head.weight)

        def forward(self, input_ids, logits_to_keep, **kwargs):
            return Output(logits=self.head(input_ids.reshape(-1)[logits_to_keep]).unsqueeze(0))

    root = Path(folder)
    if cuda:
        from roboareal.trainer.distributed import init_actor_collectives

        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        init_actor_collectives(dist, timedelta(minutes=5))
    else:
        dist.init_process_group(
            "gloo",
            init_method=(root / "store").as_uri(),
            rank=rank,
            world_size=world_size,
            timeout=timedelta(seconds=80),
        )
    try:
        cfg = Path(__file__).resolve().parents[1] / "configs/cluster/libero-6gpu.yaml"
        reuse = method != "recompute"
        raw, _ = parse_cli_args(["--config", str(cfg), f"actor.prox_logp_method={method}"])
        actor = RobotActor(OmegaConf.to_object(to_structured_cfg(raw, RobotGRPOConfig)).actor)
        assert actor.config.should_compute_prox_logp() is not reuse
        actor._initialized = True
        actor.rank = actor.dp_rank = rank
        actor.dp_group = dist.group.WORLD
        actor._cpu_group = dist.new_group(backend="gloo") if cuda else dist.group.WORLD
        actor.logger = logging.getLogger(__name__)
        actor.device = torch.device("cuda", torch.cuda.current_device()) if cuda else torch.device("cpu")
        actor.parallel_helper = SimpleNamespace(sp_size=1, tp_size=1, dp_size=world_size)
        mesh = init_device_mesh(actor.device.type, (world_size, 1), mesh_dim_names=("dp_sp", "tp"))
        actor.world_mesh = mesh
        actor.model = fully_shard(TinyPolicy(), mesh=mesh["dp_sp"], reshard_after_forward=True)
        actor.optimizer = torch.optim.SGD(actor.model.parameters(), lr=0.1)
        actor.lr_scheduler = torch.optim.lr_scheduler.LambdaLR(actor.optimizer, lambda _: 1.0)

        for version in range(3 if reuse else 2):
            actor.set_version(version)
            lengths = [1, 2] if rank < world_size // 2 else [1, 2, 3]
            group = toy_group(lengths, [1, len(lengths) - 1], [0.0, 1.0], revision=version)
            if cuda:
                group = {k: v.to(actor.device) if torch.is_tensor(v) else v for k, v in group.items()}
            group["input_ids"][0, 2] = 7
            group["robot_dispatch"] = [
                dict(id=f"{rank + world_size * version:032x}", revision=version)
            ] * len(lengths)
            group["multi_modal_input"] = [{} for _ in lengths]
            (logp,) = actor.compute_logp([group])
            if not reuse:
                group["prox_logp"] = logp
            group["logprobs"] = logp.reshape_as(group["loss_mask"]).roll(1, -1)
            if version == 2 and rank == world_size - 1:
                # One bad shard must prevent every optimizer from stepping.
                group["logprobs"] += 0.3
            data = actor.compute_advantages([group], max_lag=1, ledger=root / "learner.jsonl")
            before = actor.model.head.weight.full_tensor().detach().clone()
            if version == 2:
                try:
                    actor.ppo_update(data)
                except ValueError as exc:
                    assert ("parity" if rank == world_size - 1 else "Another actor rank") in str(exc)
                else:
                    raise AssertionError("Bad behavior probabilities reached the optimizer")
                torch.testing.assert_close(actor.model.head.weight.full_tensor(), before, rtol=0, atol=0)
                assert actor._training_logprobs is None
                break
            actor.ppo_update(data)
            after = actor.model.head.weight.full_tensor().detach()
            if rank == 0:
                torch.save(after, root / f"weights-{version}.pt")
            # Each half of the mesh repeats one pair of episodes. At the behavior
            # policy the PPO ratio is one. The winning episodes use 2 and 5
            # supervised tokens respectively, the latter split across two calls.
            dense = before.requires_grad_()
            scores = dense.log_softmax(-1)
            advantage = 0.5 / (2**-0.5 + 1e-6)
            good = (scores[5, 6] + scores[6, 6]) / 2 + (2 * scores[5, 6] + 3 * scores[6, 6]) / 5
            loss = advantage * (2 * scores[5, 7] - good) / 4
            (grad,) = torch.autograd.grad(loss, dense)
            torch.testing.assert_close(after, before - 0.1 * grad, rtol=1e-5, atol=1e-6)
        if rank == 0:
            actor.ledger.close()
        if cuda or not reuse:
            exercise_recovery(actor, mesh["dp_sp"], root)
        if not reuse:
            exercise_frozen_lora(rank, mesh, actor.config, root)
            from roboareal.trainer.logprob_parity import TrainingLogprobs

            for current, expected in [(True, (0.12, 0.36)), (rank == 1, (0.11, 0.36)), (False, None)]:
                audit = TrainingLogprobs()
                audit.expected = [(5, current)]
                audit.indices = [torch.ones(5, dtype=torch.int32)]
                audit.deltas = [torch.tensor([0.12] * 5 if rank == 0 else [0.425, 0.1, 0.0, 0.0, 0.025])]
                observed = audit.verify(dist.group.WORLD)
                if expected is None:
                    assert observed is None
                else:
                    torch.testing.assert_close(torch.tensor(observed), torch.tensor(expected))
    finally:
        dist.destroy_process_group()


class NativeUpdateTests(unittest.TestCase):
    def check_updates(self, root, world):
        from roboareal.rollout.ledger import read_ledger

        events, damage = read_ledger(root / "learner.jsonl")
        self.assertFalse(any(damage.values()))
        self.assertEqual([e["kind"] for e in events], ["open", "step", "step"])
        half = world // 2
        for revision, step in enumerate(events[1:], 1):
            self.assertTrue(step["applied"])
            self.assertEqual(step["revision"], revision)
            self.assertEqual(step["rank_tokens"], [3] * half + [6] * half)
            self.assertEqual(step["logp_error"], [0.0, 0.0])
            self.assertGreater(step["grad_norm"], 0.0)
            self.assertEqual(
                [(g["rank"], g["calls"], g["input_tokens"]) for g in step["groups"]],
                [(r, 2, 7) if r < half else (r, 3, 12) for r in range(world)],
            )

    @unittest.skipUnless(os.getenv("ROBOAREAL_TEST_MESH"), "requires a torchrun GPU job")
    def test_native_actor(self):
        rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
        self.assertEqual(world % 2, 0, "The dense reference needs two equal halves")
        root = Path(os.environ["ROBOAREAL_TEST_MESH"])
        exercise_actor(rank, world, root, "reuse_train_logp", cuda=True)
        if rank == 0:
            self.check_updates(root, world)

    @unittest.skipUnless(os.getenv("ROBOAREAL_TEST_PROCESSOR"), "requires AReaL and the Qwen processor")
    def test_two_sharded_updates(self):
        import torch
        import torch.multiprocessing as mp

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(
                os.environ,
                TORCH_COMPILE_DISABLE="1",
                MODEL=os.environ["ROBOAREAL_TEST_PROCESSOR"],
                AREAL_ROOT=tmp,
            ),
        ):
            methods = ("recompute", "reuse_train_logp", "loglinear")
            for name in methods:
                root = Path(tmp) / name
                root.mkdir()
                mp.spawn(exercise_actor, args=(2, str(root), name), nprocs=2)
                self.check_updates(root, 2)
            for version in range(2):
                weights = [
                    torch.load(Path(tmp) / name / f"weights-{version}.pt", weights_only=True)
                    for name in methods
                ]
                for other in weights[1:]:
                    torch.testing.assert_close(weights[0], other, rtol=0, atol=0)
