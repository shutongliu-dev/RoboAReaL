"""Qwen3.5 LoRA serving and registration through the native AReaL controller."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
import json
from pathlib import Path

from areal.api.cli_args import SGLangConfig
from areal.api.io_struct import get_versioned_lora_name

from roboareal.backends.publication import verify_model_path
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


def verify_replicas(rollout, name, revision, path):
    """Check SGLang's registry after AReaL's best-effort disk load.

    Duplicate loads and real load failures can both return HTTP 400. Only a
    matching registration on *every* serving replica permits publication.
    The transport directory may already have been removed by AReaL.
    """
    alias = get_versioned_lora_name(name, revision)
    servers = {(info.host, info.port) for info in rollout.server_infos}
    if not servers or len(servers) != len(rollout.workers):
        raise RuntimeError(f"Missing or duplicate SGLang endpoints for {alias}")

    def verify(address):
        host, port = address
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"
        verify_model_path(f"http://{host}:{port}", alias, Path(path))

    with ThreadPoolExecutor(max_workers=min(16, len(servers))) as pool:
        list(pool.map(verify, servers))
