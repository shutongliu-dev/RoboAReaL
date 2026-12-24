"""Forward Qwen3.5 LoRA dimensions through AReaL's server argument builder."""

from dataclasses import asdict, dataclass
import json
from pathlib import Path

from areal.api.cli_args import SGLangConfig

from roboareal.inference.launch import sglang_text_dimensions


@dataclass
class _ServerConfig(SGLangConfig):
    # SGLang accepts this flag. AReaL 2.1.1 forwards dataclass fields but
    # does not declare this one in the base schema.
    json_model_override_args: str = ""


def server_config(config):
    path = Path(config.model_path) / "config.json"
    if isinstance(config, _ServerConfig) or not config.enable_lora or not path.is_file():
        return config
    model = json.loads(path.read_text(encoding="utf-8"))
    if model.get("model_type") != "qwen3_5" or not (dims := sglang_text_dimensions(model)):
        return config
    return _ServerConfig(**asdict(config), json_model_override_args=json.dumps(dims, separators=(",", ":")))
