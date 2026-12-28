"""Offline initialization for explicit parameterizations.

LoRA adapters are initialized from the *actual* checkpoint tensor shapes,
without assuming a model family. Full-parameter runs start from the model
itself and only record its canonical weight identity.
"""

from pathlib import Path
import json
import re

from roboareal.parameterization import LoRASpec, TrainingSpec, legacy_qwen35_lora_spec, ParameterizationError
from roboareal.backends.publication import adapter_digest, store_json


def targets(layers):
    """Compatibility helper for the original Qwen3.5 adapter preset."""
    active = [i for i, kind in enumerate(layers) if kind == "full_attention"][-2:]
    if not active:
        raise ValueError("Expected Qwen full-attention layers")
    return [f"language_model.layers.{i}.self_attn.{p}" for i in active for p in ("q_proj", "v_proj")]


def _layer_index(name):
    match = re.search(r"(?:^|\.)layers\.(\d+)(?:\.|$)", name)
    return int(match.group(1)) if match else None


def _matching_parameters(model_dir, lora: LoRASpec):
    from roboareal.weights import full_model_files

    root, mapping = full_model_files(model_dir)
    patterns = lora.target_modules
    if not patterns:
        raise ParameterizationError("Bootstrap needs explicit LoRA target_modules")
    allowed = None if lora.layers is None else set(lora.layers)
    selected = []
    for name in sorted(mapping):
        if not name.endswith(".weight"):
            continue
        module = name[: -len(".weight")]
        if not any(module == p or module.endswith("." + p) for p in patterns):
            continue
        if allowed is not None and _layer_index(module) not in allowed:
            continue
        selected.append((name, module, mapping[name]))
    if not selected:
        raise ParameterizationError("No checkpoint parameters match the LoRA target_modules/layers")
    return root, selected


def bootstrap(model, output, seed=812, *, spec: TrainingSpec | None = None):
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    model, output = Path(model).resolve(strict=True), Path(output)
    if spec is None:
        from types import SimpleNamespace

        config = json.loads((model / "config.json").read_text())
        text = config.get("text_config", config)
        spec = legacy_qwen35_lora_spec(
            SimpleNamespace(text_config=SimpleNamespace(layer_types=text.get("layer_types")))
        )
    if spec.method != "lora":
        raise ParameterizationError(
            "bootstrap only creates LoRA adapters; use full_model_receipt for full models"
        )
    lora = spec.lora
    root, selected = _matching_parameters(model, lora)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    weights = {}
    for name, module, file in selected:
        with safe_open(root / file, framework="pt", device="cpu") as tensors:
            rows, cols = tensors.get_slice(name).get_shape()
        prefix = "base_model.model." + module
        bound = cols**-0.5
        weights[prefix + ".lora_A.weight"] = (
            torch.empty(lora.rank, cols).uniform_(-bound, bound, generator=generator).bfloat16()
        )
        weights[prefix + ".lora_B.weight"] = torch.zeros(rows, lora.rank, dtype=torch.bfloat16)
    adapter = output / "adapter"
    adapter.mkdir(parents=True, exist_ok=False)
    save_file(weights, adapter / "adapter_model.safetensors")
    target_modules = list(lora.target_modules) if lora.layers is None else [m for _, m, _ in selected]
    store_json(
        adapter / "adapter_config.json",
        dict(
            base_model_name_or_path=str(model),
            peft_type="LORA",
            task_type="CAUSAL_LM",
            r=lora.rank,
            lora_alpha=lora.alpha,
            target_modules=target_modules,
            lora_dropout=lora.dropout,
            bias="none",
            inference_mode=False,
            **({"layers_to_transform": list(lora.layers)} if lora.layers is not None else {}),
        ),
    )
    store_json(
        output / "native-update.json",
        dict(
            source_revision=-1,
            update_steps=0,
            parameter_sha256_after=adapter_digest(adapter),
            seed=seed,
            parameterization=spec.to_dict(),
        ),
    )
    return output


def full_model_receipt(model, output):
    """Record a full-weight starting policy; no copy of the 9B model is made."""
    from roboareal.weights import full_model_digest

    model, output = Path(model).resolve(strict=True), Path(output)
    output.mkdir(parents=True, exist_ok=False)
    record = dict(
        source_revision=-1,
        update_steps=0,
        parameter_sha256_after=full_model_digest(model),
        digest_scheme="hf-safetensors-v1",
        parameterization=TrainingSpec(method="full").to_dict(),
    )
    store_json(output / "native-update.json", record)
    return output
