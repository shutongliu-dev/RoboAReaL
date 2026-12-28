"""Gradient safety checks without downloading a model."""

from functools import partial
from importlib.util import find_spec
import unittest

from roboareal.trainer.frozen import install_lora


@unittest.skipUnless(find_spec("torch"), "requires PyTorch")
class FrozenInputTests(unittest.TestCase):
    def setUp(self):
        import torch
        from torch import nn
        from torch.utils.checkpoint import checkpoint

        class Backbone(nn.Module):
            def __init__(self):
                super().__init__()
                self.embedding = nn.Embedding(7, 4).requires_grad_(False)
                self.block = nn.Linear(4, 4).requires_grad_(False)
                self.block.lora_A = nn.Linear(4, 2, bias=False)
                self.block.lora_B = nn.Linear(2, 4, bias=False)
                self.gradient_checkpointing_enable({"use_reentrant": False, "preserve_rng_state": False})

            def enable_input_require_grads(self):
                # Re-registration overwrites the handles in affected versions.
                self._require_grads_hooks = [
                    self.embedding.register_forward_hook(lambda mod, args, out: out.requires_grad_(True))
                ]

            def disable_input_require_grads(self):
                for handle in self._require_grads_hooks:
                    handle.remove()
                self._require_grads_hooks = []

            @property
            def is_gradient_checkpointing(self):
                return self.gradient_checkpointing

            def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs):
                self.gradient_checkpointing = True
                self._gradient_checkpointing_func = partial(checkpoint, **gradient_checkpointing_kwargs)
                self.enable_input_require_grads()

            def gradient_checkpointing_disable(self):
                self.gradient_checkpointing = False

            def forward(self, ids):
                x = self.embedding(ids)
                self.input_tracked = x.requires_grad

                def step(inputs):
                    return self.block(inputs) + self.block.lora_B(self.block.lora_A(inputs))

                # Gradients to earlier LoRA weights must survive subsequent layers.
                return self._gradient_checkpointing_func(step, self._gradient_checkpointing_func(step, x))

            def install(self):
                if self.is_gradient_checkpointing:
                    raise AssertionError("Checkpointing was still enabled")
                self.enable_input_require_grads()
                return self

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(31)
            self.model = Backbone()

    def test_adapter_gradient_parity(self):
        import torch

        model = self.model

        def evaluate():
            model.zero_grad(set_to_none=True)
            output = model(torch.tensor([0, 1, 2]))
            output.square().sum().backward()
            return [p.grad.clone() for p in model.parameters() if p.requires_grad]

        expected = evaluate()
        self.assertTrue(model.input_tracked)
        wrapped, removed = install_lora(model, model.install)
        self.assertIs(wrapped, model)
        self.assertEqual(removed, 3)
        self.assertFalse(model._gradient_checkpointing_func.keywords["preserve_rng_state"])
        actual = evaluate()
        self.assertFalse(model.input_tracked)
        self.assertEqual(len(actual), 2)
        for a, b in zip(actual, expected, strict=True):
            self.assertGreater(a.abs().sum().item(), 0)
            torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_failed_install_restores_checkpointing(self):
        def fail():
            self.model.install()
            raise RuntimeError("install failed")

        with self.assertRaisesRegex(RuntimeError, "install failed"):
            install_lora(self.model, fail)
        self.assertTrue(self.model.is_gradient_checkpointing)
        self.assertFalse(self.model.embedding._forward_hooks)

    def test_reentrant_or_unrecognized_backbones_fail_closed(self):
        model = self.model
        model._gradient_checkpointing_func.keywords["use_reentrant"] = True
        with self.assertRaisesRegex(ValueError, "non-reentrant"):
            install_lora(model, model.install)
        self.assertTrue(model.embedding._forward_hooks)
        model._gradient_checkpointing_func.keywords["use_reentrant"] = False
        model.disable_input_require_grads = None
        with self.assertRaisesRegex(ValueError, "API"):
            install_lora(model, model.install)

    def test_non_adapter_gradients_are_never_silently_disabled(self):
        self.model.embedding.weight.requires_grad_(True)
        with self.assertRaisesRegex(ValueError, "adapter parameters"):
            install_lora(self.model, self.model.install)
        self.assertTrue(self.model.embedding.weight.requires_grad)
