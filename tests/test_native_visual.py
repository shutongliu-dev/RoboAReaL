"""Check native visual actor inputs against an unpacked Qwen3.5 forward."""

import logging
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch


def small_qwen_config():
    from transformers import AutoConfig

    cfg = AutoConfig.from_pretrained(os.environ["ROBOAREAL_TEST_PROCESSOR"])
    if cfg.model_type != "qwen3_5":
        raise unittest.SkipTest("requires Qwen3.5")
    cfg.image_token_id, cfg.vision_start_token_id, cfg.vision_end_token_id = 10, 11, 12
    text, vision = cfg.text_config, cfg.vision_config
    text.vocab_size, text.hidden_size, text.intermediate_size = 64, 64, 128
    text.pad_token_id, text.eos_token_id, text.bos_token_id = 0, 1, 2
    text.num_attention_heads, text.num_key_value_heads, text.head_dim = 2, 1, 32
    text.rope_parameters.update(mrope_section=[2, 1, 1])
    text.num_hidden_layers, text.layer_types = 2, ["full_attention"] * 2
    vision.depth, vision.hidden_size, vision.intermediate_size = 1, 32, 64
    vision.num_heads, vision.out_hidden_size, vision.num_position_embeddings = 2, 64, 16
    return cfg


@unittest.skipUnless(os.getenv("ROBOAREAL_TEST_PROCESSOR"), "requires AReaL and Qwen3.5")
class VisualPositionTests(unittest.TestCase):
    def test_response_logits_match_unpacked_multimodal_forward(self):
        import torch
        import torch.distributed as dist
        from areal.api.cli_args import MicroBatchSpec
        from transformers import AutoModelForImageTextToText
        from roboareal.trainer.robot_actor import RobotActor

        cfg = small_qwen_config()
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.manual_seed(42)
            model = AutoModelForImageTextToText.from_config(cfg, attn_implementation="eager").eval()
            ids = torch.tensor([[2, 11, 10, 10, 10, 10, 12, 3, 4, 5]])
            types = (ids == 10).long()
            payload = dict(
                pixel_values=torch.randn(16, 3 * 2 * 16 * 16), image_grid_thw=torch.tensor([[1, 4, 4]])
            )
            # A 4x4 patch grid becomes four image tokens with distinct spatial coordinates.
            expected = model(input_ids=ids, mm_token_type_ids=types, **payload, use_cache=False).logits[
                :, 7:9
            ]
            actor = object.__new__(RobotActor)
            actor.logger = logging.getLogger(__name__)
            actor.is_vision_model = True
            actor.enable_tree_training = False
            actor.model_config = cfg
            actor.parallel_helper = SimpleNamespace(sp_size=1, tp_size=1)
            actor.config = SimpleNamespace(mb_spec=MicroBatchSpec(), pad_to_maximum=False, is_critic=False)
            data = dict(
                input_ids=ids,
                attention_mask=torch.ones_like(ids, dtype=torch.bool),
                loss_mask=torch.tensor([[0, 0, 0, 0, 0, 0, 0, 1, 1, 0]]),
                mm_token_type_ids=types,
                multi_modal_input=[payload],
            )
            with patch.object(dist, "get_rank", return_value=0):
                layout = actor._prepare_mb_list(data)
                inputs, _ = actor._prepare_mb_inputs(next(iter(layout)))
            actual = model(**inputs).logits
            torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
            # Ensure this fixture detects a regression to the linear text path.
            linear = model(
                input_ids=ids,
                position_ids=torch.arange(ids.size(1))[None],
                mm_token_type_ids=types,
                **payload,
                use_cache=False,
            ).logits[:, 7:9]
            self.assertGreater((linear - expected).abs().max().item(), 1e-4)
