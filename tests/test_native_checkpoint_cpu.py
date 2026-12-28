"""Optional full-checkpoint CPU test for native Qwen3.5 robot learning."""

import hashlib
import logging
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch


@unittest.skipUnless(
    os.getenv("ROBOAREAL_TEST_CPU_MODEL") == "1",
    "requires the local Qwen3.5-4B checkpoint",
)
class CheckpointTests(unittest.TestCase):
    def test_visual_update_and_adapter_export(self):
        reference = self.visual_update("recompute")
        self.assertEqual(reference, self.visual_update("reuse_train_logp"))
        self.assertEqual(reference, self.visual_update("reuse_train_logp", frozen=True))

    def check_shared_history(self, model, params, prompt, payload):
        """Compare independent and shared causal histories on the restored BF16 adapter."""
        import torch

        first = prompt + [17]
        second = first + [19, 21, 22]
        targets = [len(first) - 1, len(second) - 1]
        model.train()

        def compute(groups):
            model.zero_grad(set_to_none=True)
            scores = []
            for tokens, columns in groups:
                ids = torch.tensor([tokens])
                labels = torch.tensor(columns)
                logits = (
                    model(
                        input_ids=ids,
                        mm_token_type_ids=(ids == prompt[2]).long(),
                        use_cache=False,
                        logits_to_keep=labels - 1,
                        **payload,
                    )
                    .logits[0]
                    .float()
                )
                logp = logits.log_softmax(-1).gather(-1, ids[:, labels].T).flatten()
                scores.append(logp.detach())
                (-logp.sum() / len(targets)).backward()
            gradients = torch.cat([p.grad.float().flatten() for p in params])
            return torch.cat(scores), gradients

        separate, expected = compute([(first, targets[:1]), (second, targets[1:])])
        shared, actual = compute([(second, targets)])
        model.zero_grad(set_to_none=True)
        self.assertGreater(expected.norm().item(), 0.0)
        relative = float((actual - expected).norm() / expected.norm())
        print(
            "shared history BF16 max logp gap",
            float((shared - separate).abs().max()),
            "relative gradient error",
            relative,
            flush=True,
        )
        torch.testing.assert_close(shared, separate, rtol=0.0, atol=0.15)
        self.assertLess(relative, 0.03)

    def visual_update(self, method, frozen=False):
        import torch
        import torch.distributed as dist
        from torch.distributed.device_mesh import init_device_mesh
        from transformers import AutoModelForImageTextToText
        from areal.api.cli_args import parse_cli_args, to_structured_cfg
        from areal.utils.data import RolloutGroup
        from omegaconf import OmegaConf
        from roboareal.trainer.cluster import libero_settings, load_robot
        from roboareal.trainer.robot_actor import RobotActor
        from roboareal.trainer.robot_config import RobotGRPOConfig
        from roboareal.rollout.ledger import read_ledger
        from roboareal.rollout.policies import policy_path
        from roboareal.backends.publication import adapter_digest

        import roboareal

        configs = Path(roboareal.__file__).resolve().parents[1] / "configs/cluster"
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(
                os.environ,
                MODEL=os.environ["ROBOAREAL_TEST_PROCESSOR"],
                AREAL_ROOT=tmp,
                LIBERO_DATA=tmp,
                LIBERO_PYTHON="python",
            ),
        ):
            root = Path(tmp)
            dist.init_process_group("gloo", rank=0, world_size=1, init_method=(root / "store").as_uri())
            try:
                raw, _ = parse_cli_args(
                    [
                        "--config",
                        str(configs / "libero-2gpu.yaml"),
                        f"actor.prox_logp_method={method}",
                        f"+actor.frozen_inputs={frozen}",
                    ]
                )
                cfg = OmegaConf.to_object(to_structured_cfg(raw, RobotGRPOConfig))
                robot = load_robot(configs / cfg.train_dataset.path)
                layers = libero_settings(cfg, robot)["lora_layers"]
                cfg.actor.target_modules = [
                    f"layers.{i}.self_attn.{s}" for i in layers for s in cfg.actor.target_modules
                ]
                torch.manual_seed(42)
                actor = RobotActor(cfg.actor)
                # Keep native packing, PEFT, PPO and publication. Bypass CUDA-only setup.
                actor._initialized = True
                actor.rank = actor.dp_rank = 0
                actor._cpu_group = actor.dp_group = dist.group.WORLD
                actor.logger = logging.getLogger(__name__)
                actor.device = torch.device("cpu")
                actor.parallel_helper = SimpleNamespace(sp_size=1, tp_size=1, dp_size=1)
                actor.world_mesh = init_device_mesh("cpu", (1, 1), mesh_dim_names=("dp_sp", "tp"))
                actor.model = AutoModelForImageTextToText.from_pretrained(
                    cfg.actor.path,
                    attn_implementation="sdpa",
                    dtype=torch.bfloat16,
                    local_files_only=True,
                )
                # Match the upstream FSDP initialization order.
                actor.model.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False}
                )
                actor._apply_peft_wrapper()
                self.assertEqual(actor.removed_input_hooks > 0, frozen)
                self.assertEqual(
                    actor.model.get_input_embeddings()(torch.tensor([1])).requires_grad, not frozen
                )
                params = [p for p in actor.model.parameters() if p.requires_grad]
                self.assertEqual(len(params), 2 * len(cfg.actor.target_modules))
                actor.optimizer = torch.optim.AdamW(params, lr=cfg.actor.optimizer.lr, weight_decay=0.0)
                gradients = []

                def save_gradients(*_):
                    digest = hashlib.sha256()
                    for param in params:
                        self.assertIsNotNone(param.grad)
                        digest.update(param.grad.contiguous().view(torch.uint8).numpy().tobytes())
                    gradients.append(digest.hexdigest())

                actor.optimizer.register_step_pre_hook(save_gradients)
                actor.lr_scheduler = torch.optim.lr_scheduler.LambdaLR(actor.optimizer, lambda _: 1.0)
                model = actor.model_config
                prompt = [
                    42,
                    model.vision_start_token_id,
                    *([model.image_token_id] * 4),
                    model.vision_end_token_id,
                    45,
                ]
                ids = torch.tensor([prompt + [t] for t in (17, 22, 31)])
                mask = torch.zeros_like(ids)
                mask[:, -1] = 1
                types = (ids == model.image_token_id).long()
                pixels = torch.linspace(-1.0, 1.0, 16 * 1536).reshape(16, 1536)
                payload = dict(pixel_values=pixels, image_grid_thw=torch.tensor([[1, 4, 4]]))
                group = dict(
                    input_ids=ids,
                    attention_mask=torch.ones_like(ids, dtype=torch.bool),
                    loss_mask=mask,
                    mm_token_type_ids=types,
                    multi_modal_input=[payload] * 3,
                    versions=mask - 1,
                    rollout_group=RolloutGroup((1, 1, 1), (0.0, 1.0, 0.0)),
                    robot_dispatch=[dict(id="a" * 32, revision=0)] * 3,
                )
                actor.model.eval()
                with torch.no_grad():
                    direct = (
                        actor.model(
                            input_ids=ids[:1],
                            mm_token_type_ids=types[:1],
                            use_cache=False,
                            logits_to_keep=2,
                            **payload,
                        )
                        .logits[0, 0]
                        .float()
                        .log_softmax(-1)
                    )
                    expected = direct[ids[:, -1]]
                self.assertEqual(cfg.actor.should_compute_prox_logp(), method == "recompute")
                if cfg.actor.should_compute_prox_logp():
                    (logp,) = actor.compute_logp([group])
                    observed = logp.reshape_as(mask)[:, -2]
                    print("logp", expected.tolist(), observed.tolist(), flush=True)
                    torch.testing.assert_close(observed.float(), expected, rtol=0.0, atol=0.15)
                    group["prox_logp"] = logp
                group["logprobs"] = torch.zeros_like(mask, dtype=torch.float32)
                group["logprobs"][:, -1] = expected
                data = actor.compute_advantages([group], max_lag=1, ledger=root / "ledger" / "learner.jsonl")
                initial = root / "initial"
                actor._save_lora_to_hf(str(initial))
                try:
                    actor.ppo_update(data)
                finally:
                    actor.ledger.close()
                actor._save_lora_to_hf(str(root / "weight_update_v1"))
                digest = adapter_digest(root / "weight_update_v1")
                self.assertNotEqual(adapter_digest(initial), digest)
                self.assertEqual(adapter_digest(policy_path(root, 1, digest)), digest)
                from torch.distributed.checkpoint import FileSystemReader

                compact = str(root / "recovery")
                actor._save_to_dcp(compact, with_optim=True)
                keys = FileSystemReader(compact).read_metadata().state_dict_metadata
                saved = {k for k in keys if k.startswith("dcp.model.")}
                self.assertEqual(len([k for k in saved if ".lora_" in k]), len(params))
                self.assertFalse(any(k.endswith(("embed_tokens.weight", "lm_head.weight")) for k in saved))
                with torch.no_grad():
                    for param in params:
                        param.zero_()
                actor._load_from_dcp(compact, with_optim=True)
                actor._save_lora_to_hf(str(root / "restored"))
                self.assertEqual(adapter_digest(root / "restored"), digest)
                events, _ = read_ledger(actor.ledger.path)
                self.assertTrue(events[-1]["applied"])
                self.assertGreater(events[-1]["grad_norm"], 0.0)
                mean, p95 = events[-1]["logp_error"]
                self.assertTrue(0 <= mean <= 0.15 and 0 <= p95 <= 0.50)
                print(
                    "grad_norm",
                    events[-1]["grad_norm"],
                    "new_digest",
                    digest,
                    flush=True,
                )
                self.assertEqual(len(gradients), 1)
                if frozen:
                    self.check_shared_history(actor.model, params, prompt, payload)
                return digest, gradients[0]
            finally:
                dist.destroy_process_group()
