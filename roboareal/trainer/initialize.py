"""Bootstrap a zero-delta Qwen LoRA adapter from local safetensors metadata on CPU."""
import json
from pathlib import Path

from roboareal.backends.publication import adapter_digest, store_json


def targets(layers):
    active = [i for i, kind in enumerate(layers) if kind == "full_attention"][-2:]
    if not active:
        raise ValueError("Expected Qwen full-attention layers")
    return [f"language_model.layers.{i}.self_attn.{p}" for i in active for p in ("q_proj", "v_proj")]


def bootstrap(model, output, seed=812):
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    model, output = Path(model).resolve(strict=True), Path(output)
    config = json.loads((model / "config.json").read_text())
    modules = targets(config["text_config"]["layer_types"])
    index = model / "model.safetensors.index.json"
    shards = json.loads(index.read_text())["weight_map"] if index.exists() else None
    generator = torch.Generator(device="cpu").manual_seed(seed)
    weights = {}
    for module in modules:
        name = "model." + module + ".weight"
        file = model / (shards[name] if shards is not None else "model.safetensors")
        with safe_open(file, framework="pt", device="cpu") as tensors:
            rows, cols = tensors.get_slice(name).get_shape()
        prefix = "base_model.model.model." + module
        bound = cols ** -.5
        weights[prefix + ".lora_A.weight"] = torch.empty(8, cols).uniform_(-bound, bound, generator=generator).bfloat16()
        weights[prefix + ".lora_B.weight"] = torch.zeros(rows, 8, dtype=torch.bfloat16)
    adapter = output / "adapter"
    adapter.mkdir(parents=True, exist_ok=False)
    save_file(weights, adapter / "adapter_model.safetensors")
    store_json(adapter / "adapter_config.json", dict(base_model_name_or_path=str(model),
               peft_type="LORA", task_type="CAUSAL_LM", r=8, lora_alpha=16,
               target_modules=modules, lora_dropout=0., bias="none", inference_mode=False))
    store_json(output / "native-update.json", dict(source_revision=-1, update_steps=0,
               parameter_sha256_after=adapter_digest(adapter), seed=seed))
    return output
