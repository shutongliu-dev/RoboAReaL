import importlib.util
from types import SimpleNamespace
import unittest


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires PyTorch")
class ResponseProjectionTests(unittest.TestCase):
    def test_packed_suffix_projection_preserves_loss_and_prompt_gradients(self):
        import torch
        from roboareal.trainer.response_logits import ResponseLogits

        class Engine:
            enable_tree_training = False
            parallel_helper = SimpleNamespace(tp_size=1, sp_size=1)
            config = SimpleNamespace(is_critic=False)

            def _prepare_mb_inputs(self, mb):
                return mb, SimpleNamespace(mb_input=mb)

            def _compute_logprobs(self, logits, inputs, pad=0):
                ids = inputs.get("rolled_input_ids", inputs["input_ids"].roll(-1, dims=-1))
                return logits.log_softmax(-1).gather(1, ids.reshape(-1, 1)).squeeze(-1)

            def _compute_logprobs_entropy(self, logits, inputs, pad=0):
                logp = logits.log_softmax(-1)
                return Engine._compute_logprobs(self, logits, inputs), -(logp.exp() * logp).sum(-1)

            def _get_vocab_min_max_logits(self, logits, pad=0):
                return logits.amin(-1), logits.amax(-1)

        class Actor(ResponseLogits, Engine):
            pass

        gen = torch.Generator().manual_seed(8)
        x = torch.randn(12, 4, dtype=torch.float64, generator=gen, requires_grad=True)
        head = torch.randn(4, 7, dtype=torch.float64, generator=gen, requires_grad=True)
        ids = torch.randint(0, 7, (1, 12), generator=gen)
        mask = torch.tensor([0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0])
        actor = Actor()

        def compute(sparse):
            actor.response_logits = sparse
            inputs, _ = actor._prepare_mb_inputs(dict(input_ids=ids, loss_mask=mask))
            features = x.cumsum(dim=0)
            logits = features[inputs.get("logits_to_keep", slice(None))] @ head
            scores, entropy = actor._compute_logprobs_entropy(logits, inputs)
            prefix = actor._compute_logprobs(logits, inputs)
            lo, hi = actor._get_vocab_min_max_logits(logits)
            loss = ((scores + 0.001 * entropy) * mask).sum()
            return (
                loss,
                *(t * mask for t in (scores, entropy, prefix, lo, hi)),
                *torch.autograd.grad(loss, (x, head)),
            )

        dense, selected = compute(False), compute(True)
        for original, reduced in zip(dense, selected, strict=True):
            torch.testing.assert_close(original, reduced, rtol=1e-12, atol=1e-12)
        self.assertGreater(selected[-2][0].abs().sum().item(), 0)
        self.assertIsNone(
            actor._prepare_mb_inputs(dict(input_ids=ids, loss_mask=mask.zero_()))[0].get("logits_to_keep")
        )
        actor.enable_tree_training = True
        with self.assertRaisesRegex(ValueError, "ordinary FSDP"):
            actor._prepare_mb_inputs(dict(input_ids=ids, loss_mask=mask))
