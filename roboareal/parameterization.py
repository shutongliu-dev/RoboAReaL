"""Model-agnostic parameterization contracts for RUA RL training.

RoboAReaL trains either every model parameter or a LoRA adapter.  The training
loop, policy registry and weight synchronizers consume these small specs instead
of assuming a particular adapter rank, target layer or model family.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path


class ParameterizationError(ValueError):
    """Raised when a training parameterization configuration is invalid."""


@dataclass(frozen=True)
class LoRASpec:
    """User-selected LoRA capacity and placement."""

    rank: int = 8
    alpha: int = 16
    target_modules: tuple[str, ...] = ()
    layers: tuple[int, ...] | None = None
    dropout: float = 0.0

    def to_dict(self):
        return {
            "rank": self.rank,
            "alpha": self.alpha,
            "target_modules": list(self.target_modules),
            "layers": None if self.layers is None else list(self.layers),
            "dropout": self.dropout,
        }

    @classmethod
    def from_dict(cls, data):
        if not isinstance(data, dict):
            raise ParameterizationError("LoRA configuration must be an object")
        rank, alpha = data.get("rank"), data.get("alpha")
        if not isinstance(rank, int) or isinstance(rank, bool) or rank <= 0:
            raise ParameterizationError("LoRA rank must be a positive integer")
        if not isinstance(alpha, int) or isinstance(alpha, bool) or alpha <= 0:
            raise ParameterizationError("LoRA alpha must be a positive integer")
        targets = data.get("target_modules") or []
        if isinstance(targets, str):
            targets = [targets]
        if not isinstance(targets, list) or any(not isinstance(x, str) or not x for x in targets):
            raise ParameterizationError("target_modules must be a list of module names")
        layers = data.get("layers", "all")
        if layers in (None, "all"):
            indices = None
        elif isinstance(layers, dict) and set(layers) == {"start", "end"}:
            start, end = layers["start"], layers["end"]
            if (
                not all(isinstance(x, int) and not isinstance(x, bool) and x >= 0 for x in (start, end))
                or start > end
            ):
                raise ParameterizationError("Layer range must be start <= end and non-negative")
            indices = tuple(range(start, end + 1))
        elif isinstance(layers, list) and all(
            isinstance(x, int) and not isinstance(x, bool) and x >= 0 for x in layers
        ):
            indices = tuple(sorted(set(layers)))
        else:
            raise ParameterizationError("layers must be all, a list or {start, end}")
        dropout = data.get("dropout", 0.0)
        if isinstance(dropout, bool) or not isinstance(dropout, (int, float)) or not 0 <= dropout < 1:
            raise ParameterizationError("LoRA dropout must be in [0,1)")
        return cls(
            rank=rank, alpha=alpha, target_modules=tuple(targets), layers=indices, dropout=float(dropout)
        )


@dataclass(frozen=True)
class TrainingSpec:
    """How a policy’s trainable parameters are represented."""

    method: str = "lora"  # "lora" or "full"
    lora: LoRASpec | None = None

    def __post_init__(self):
        if self.method not in ("lora", "full"):
            raise ParameterizationError("method must be lora or full")
        if self.method == "lora" and self.lora is None:
            raise ParameterizationError("A LoRA spec needs rank, alpha and targets")
        if self.method == "full" and self.lora is not None:
            raise ParameterizationError("Full-parameter training must not include LoRA fields")

    @property
    def weight_kind(self):
        """Kind stored in a weight binding and the policy registry."""
        return self.method

    def to_dict(self):
        return {"method": self.method, **({} if self.lora is None else {"lora": self.lora.to_dict()})}

    @classmethod
    def from_dict(cls, data):
        if not isinstance(data, dict) or not data:
            raise ParameterizationError("Training specification must be a non-empty object")
        method = data.get("method", "lora")
        if method == "full":
            if data.get("lora") is not None:
                raise ParameterizationError("Full-parameter training must not include LoRA fields")
            return cls(method="full")
        if method == "lora":
            return cls(method="lora", lora=LoRASpec.from_dict(data.get("lora", data)))
        raise ParameterizationError("method must be lora or full")


def load_training_spec(path: str | Path) -> TrainingSpec:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return TrainingSpec.from_dict(payload)


def legacy_qwen35_lora_spec(model_config) -> TrainingSpec:
    """Compatibility preset for the historical rank-8 Q/V-only adapter.

    This is deliberately a preset, not a rule in the training core.  New runs
    should pass a JSON file with explicit LoRA rank/alpha/targets/layers.
    """
    text = getattr(model_config, "text_config", model_config)
    layer_types = getattr(text, "layer_types", None)
    if not layer_types:
        raise ParameterizationError("Pass --train-config for a model without Qwen layer_types")
    active = [i for i, kind in enumerate(layer_types) if kind == "full_attention"][-2:]
    if not active:
        raise ParameterizationError("Legacy preset requires Qwen full-attention layers")
    targets = tuple(f"language_model.layers.{i}.self_attn.{p}" for i in active for p in ("q_proj", "v_proj"))
    return TrainingSpec(method="lora", lora=LoRASpec(rank=8, alpha=16, target_modules=targets, layers=None))


def resolve_training_spec(path: str | Path | dict | None, model_config=None) -> TrainingSpec:
    """Load an explicit spec or the backwards-compatible Qwen preset."""
    if path is None:
        return legacy_qwen35_lora_spec(model_config)
    if isinstance(path, dict):
        return TrainingSpec.from_dict(path)
    return load_training_spec(path)
