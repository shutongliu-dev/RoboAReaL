"""Size the packed LoRA buffer like SGLang's gated Qwen3.5 attention."""

from sglang.srt.lora.utils import get_hidden_dim
from sglang.srt.models.qwen3_5 import Qwen3_5ForConditionalGeneration as _Qwen


class Qwen3_5ForConditionalGeneration(_Qwen):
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
