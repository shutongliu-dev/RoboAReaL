import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

from roboareal.parameterization import LoRASpec, TrainingSpec, ParameterizationError, load_training_spec
from roboareal.backends.publication import make_binding, weight_kind, weight_path


class SpecTests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("fcntl"), "requires POSIX file locks")
    def test_inplace_publication_requires_a_durable_receipt(self):
        from roboareal.backends.journal import RunJournal
        from roboareal.backends.publication import active_binding, store_json
        from roboareal.synchronization import commit_full_publication

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            journal = RunJournal(root)
            old = make_binding("roboareal-v0", 0, "a" * 64, root, kind="full")
            journal.initialize(old, {})
            checkpoint = journal.checkpoint(1) / "model"
            checkpoint.mkdir(parents=True)

            def fail(pub):
                self.assertEqual(active_binding(journal.registry), old)
                raise OSError("disk full")

            with self.assertRaises(OSError):
                commit_full_publication(
                    journal.registry, 1, "b" * 64, checkpoint=checkpoint, prepare_commit=fail
                )
            self.assertEqual(active_binding(journal.registry), old)
            journal.recover({})
            checkpoint.mkdir(parents=True)

            def stage(pub):
                store_json(
                    checkpoint.parent / "native-update.json",
                    {"group": 0, "publication": pub, "parameter_sha256_after": "b" * 64},
                )

            commit_full_publication(
                journal.registry, 1, "b" * 64, checkpoint=checkpoint, prepare_commit=stage
            )
            _, active, rows = journal.recover({})
            self.assertEqual(weight_path(active), checkpoint)
            self.assertEqual(len(rows), 1)

    def test_full_and_custom_lora_are_explicit_configurations(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            full = root / "full.json"
            full.write_text(json.dumps({"method": "full"}))
            self.assertEqual(load_training_spec(full).to_dict(), {"method": "full"})
            lora = root / "lora.json"
            lora.write_text(
                json.dumps(
                    {
                        "method": "lora",
                        "rank": 16,
                        "alpha": 32,
                        "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
                        "layers": {"start": 4, "end": 7},
                        "dropout": 0.05,
                    }
                )
            )
            spec = load_training_spec(lora)
            self.assertEqual(spec.to_dict()["lora"]["layers"], [4, 5, 6, 7])
            self.assertEqual(spec.to_dict()["lora"]["rank"], 16)
            self.assertEqual(spec.to_dict()["lora"]["alpha"], 32)

    def test_invalid_parameterizations_are_rejected(self):
        with self.assertRaises(ParameterizationError):
            TrainingSpec.from_dict({"method": "lora", "rank": 0, "alpha": 16})
        with self.assertRaises(ParameterizationError):
            TrainingSpec.from_dict({"method": "full", "lora": {"rank": 8, "alpha": 16}})
        with self.assertRaises(ParameterizationError):
            LoRASpec.from_dict({"rank": 8, "alpha": 16, "layers": {"start": 5, "end": 2}})

    def test_binding_kind_is_independent_of_an_adapter_field(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = root / "model"
            model.mkdir()
            adapter = root / "adapter"
            adapter.mkdir()
            lora = make_binding("v1", 1, "a" * 64, adapter, kind="lora")
            full = make_binding("v2", 2, "b" * 64, model, kind="full")
            self.assertEqual(weight_kind(lora), "lora")
            self.assertEqual(weight_kind(full), "full")
            self.assertEqual(weight_path(lora).name, "adapter")
            self.assertEqual(weight_path(full).name, "model")
            old = {"alias": "v0", "revision": 0, "weight_sha256": "c" * 64, "adapter": str(adapter)}
            self.assertEqual(weight_kind(old), "lora")
            self.assertEqual(weight_path(old).name, "adapter")


@unittest.skipUnless(
    importlib.util.find_spec("torch") and importlib.util.find_spec("safetensors"),
    "requires torch and safetensors",
)
class DigestTests(unittest.TestCase):
    def test_full_model_file_digest_matches_loaded_parameters(self):
        import torch
        from safetensors.torch import save_file
        from roboareal.weights import full_model_digest, full_parameters_digest

        class Tiny(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.a = torch.nn.Linear(3, 2)
                self.b = torch.nn.Linear(2, 1)

            def forward(self, x):
                return self.b(self.a(x))

        torch.manual_seed(5)
        model = Tiny()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            save_file(
                {name: p.detach().contiguous() for name, p in model.named_parameters()},
                root / "model.safetensors",
            )
            self.assertEqual(full_model_digest(root), full_parameters_digest(model))
            with torch.no_grad():
                model.a.weight.add_(1)
            self.assertNotEqual(full_model_digest(root), full_parameters_digest(model))

    def test_layer_scoped_lora_targets_are_resolved_from_model(self):
        import torch
        from roboareal.trainer.native import resolve_lora_targets
        from roboareal.parameterization import TrainingSpec

        class Layer(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.self_attn = torch.nn.Module()
                self.self_attn.q_proj = torch.nn.Linear(2, 2)
                self.self_attn.v_proj = torch.nn.Linear(2, 2)
                self.self_attn.o_proj = torch.nn.Linear(2, 2)

        class Tiny(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = torch.nn.ModuleList([Layer() for _ in range(4)])

        spec = TrainingSpec.from_dict(
            {
                "method": "lora",
                "rank": 4,
                "alpha": 8,
                "target_modules": ["q_proj", "v_proj"],
                "layers": [1, 3],
            }
        )
        names = resolve_lora_targets(Tiny(), spec)
        self.assertEqual(
            names,
            [
                "layers.1.self_attn.q_proj",
                "layers.1.self_attn.v_proj",
                "layers.3.self_attn.q_proj",
                "layers.3.self_attn.v_proj",
            ],
        )
        spec_all = TrainingSpec.from_dict(
            {"method": "lora", "rank": 4, "alpha": 8, "target_modules": ["q_proj"]}
        )
        self.assertEqual(resolve_lora_targets(Tiny(), spec_all), ["q_proj"])


if __name__ == "__main__":
    unittest.main()
