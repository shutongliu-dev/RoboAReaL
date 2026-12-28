"""Expose SGLang's gated Qwen3.5 attention projections to its LoRA manager."""

import re

from sglang.srt.lora.utils import get_hidden_dim
from sglang.srt.models.qwen3_5 import Qwen3_5ForConditionalGeneration as _Qwen


class Qwen3_5ForConditionalGeneration(_Qwen):
    def should_apply_lora(self, module_name):
        # Qwen3.5's full-attention decoder owns the projections directly.
        # "self_attn" occurs in the checkpoint prefix but not named_modules().
        # The inherited Qwen3-VL filter otherwise skips every QKV/O adapter.
        return re.fullmatch(
            r"model\.layers\.[0-9]+\.(?:qkv_proj|o_proj)", module_name
        ) is not None or super().should_apply_lora(module_name)

    def get_hidden_dim(self, module_name, layer_idx):
        # The multimodal wrapper stores the text configuration on self.config.
        # Use the regular SGLang dimensions for O, the MLP and the embeddings.
        cfg = self.config
        if module_name == "qkv_proj" and getattr(cfg, "attn_output_gate", True):
            # Q and its gate share a projection. K and V keep their GQA widths.
            # The LoRA pool applies tensor parallel sharding after this hook.
            head_dim = cfg.head_dim or cfg.hidden_size // cfg.num_attention_heads
            return cfg.hidden_size, 2 * head_dim * (cfg.num_attention_heads + cfg.num_key_value_heads)
        return get_hidden_dim(module_name, cfg, self.model, layer_idx)


EntryClass = Qwen3_5ForConditionalGeneration
