import importlib.util
import tempfile
import unittest
from pathlib import Path


@unittest.skipUnless(
    all(importlib.util.find_spec(name) for name in ("torch", "transformers", "safetensors")),
    "requires the Qwen training environment",
)
class NativeTrajectoryTests(unittest.TestCase):
    def test_only_sampled_tokens_are_eligible_for_the_actor_loss(self):
        import torch

        from roboareal.trainer.native import encode_turn

        raw = {
            "prompt_ids": [5, 43, 43, 6],
            "response_ids": [9, 10],
            "old_logps": [-0.2, -0.4],
            "policy_version": "v0",
            "vision_layout": {"image": [[1, 2]]},
            "vision": {"pixel_values": torch.ones(8, 4), "image_grid_thw": torch.tensor([[1, 2, 4]])},
        }
        _, row = encode_turn(raw, 43, "v0")
        self.assertEqual(row["input_ids"].tolist(), [[5, 43, 43, 6, 9, 10]])
        self.assertEqual(row["loss_mask"].tolist(), [[0, 0, 0, 1, 1, 0]])
        torch.testing.assert_close(row["logprobs"], torch.tensor([[0, 0, 0, -0.2, -0.4, 0]]))
        raw["vision_layout"]["image"] = [[2, 2]]
        with self.assertRaises(ValueError):
            encode_turn(raw, 43, "v0")

    def test_native_token_mean_preserves_episode_mean_weight(self):
        import torch

        from roboareal.trainer.native import training_batch

        with tempfile.TemporaryDirectory() as directory:
            records = []
            for index, response in enumerate(([9], [7, 8], [10, 11, 12, 13])):
                path = Path(directory) / f"{index}.pt"
                torch.save(
                    {
                        "prompt_ids": [2, 3],
                        "response_ids": response,
                        "old_logps": [-0.4] * len(response),
                        "policy_version": "v0",
                        "vision_layout": {},
                        "vision": {},
                    },
                    path,
                )
                records.append(str(path))
            episodes = [
                {
                    "identity": "success",
                    "case": "same-snapshot",
                    "policy_version": "v0",
                    "reward": 1.0,
                    "turns": records[:2],
                },
                {
                    "identity": "failure",
                    "case": "same-snapshot",
                    "policy_version": "v0",
                    "reward": -0.1,
                    "turns": records[2:],
                },
            ]
            batch, stats, advantages = training_batch(episodes, 43, 0)
        self.assertEqual(stats["response_tokens"], 7)
        self.assertEqual(stats["context_tokens_in_loss"], 0)
        total = stats["response_tokens"]
        for indices, identity in [((0, 1), "success"), ((2,), "failure")]:
            effective_weight = sum(batch[index]["advantages"].sum().item() for index in indices) / total
            self.assertAlmostEqual(effective_weight, advantages[identity] / 2, places=6)

    def test_zero_pruning_preserves_gradient_weights(self):
        import torch
        from roboareal.trainer.native import training_batch

        with tempfile.TemporaryDirectory() as folder:
            episodes = []
            for i, reward in enumerate((0.0, 0.0, 1.0, 0.0)):
                path = Path(folder) / f"trace{i}.pt"
                torch.save(
                    dict(
                        prompt_ids=[2, 3],
                        response_ids=[7] * (1 + i),
                        old_logps=[-0.5] * (1 + i),
                        policy_version="test",
                        vision_layout={},
                        vision={},
                    ),
                    path,
                )
                episodes.append(
                    dict(
                        identity=str(i),
                        state_key="root",
                        policy_version="test",
                        reward=reward,
                        case="same",
                        inclusion=1.0 if i < 2 else 0.5,
                        pair=i // 2,
                        target=0.4,
                        proposal=0.5,
                        turns=[str(path)],
                    )
                )
            full, a, adv = training_batch(episodes, 43, 0)
            pruned, b, _ = training_batch(episodes, 43, 0, skip_zero=True)
            self.assertEqual(len(pruned), 2)
            with self.assertRaisesRegex(ValueError, "counted twice"):
                training_batch([*episodes[:3], dict(episodes[-1], turns=episodes[0]["turns"])], 43, 0)
            self.assertEqual(b["skipped_episodes"], 2)
            for left, right in zip(full[2:], pruned, strict=True):
                torch.testing.assert_close(
                    left["advantages"] / a["trained_tokens"], right["advantages"] / b["trained_tokens"]
                )

    def test_served_adapter_reloads_peft_keys(self):
        import torch
        from safetensors.torch import save_file

        from roboareal.trainer.native import load_served_adapter

        model = torch.nn.Module()
        layer = torch.nn.Linear(2, 1, bias=False)
        model.lora_A = torch.nn.ModuleDict({"default": layer})
        expected = torch.tensor([[1.0, -2.0]])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            save_file({"lora_A.weight": expected}, path / "adapter_model.safetensors")
            load_served_adapter(model, path)
            torch.testing.assert_close(layer.weight, expected)
            save_file({"wrong.weight": expected}, path / "adapter_model.safetensors")
            with self.assertRaises(ValueError):
                load_served_adapter(model, path)
