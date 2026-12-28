"""Qwen3.5 LoRA serving and registration through the native AReaL controller."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path

from areal.api.cli_args import SGLangConfig
from areal.api.io_struct import get_versioned_lora_name

from roboareal.backends.publication import verify_model_path
from roboareal.inference.launch import sglang_lora_env, sglang_text_dimensions


@dataclass
class _ServerConfig(SGLangConfig):
    # AReaL 2.1.1 forwards dataclass fields but does not declare these
    # SGLang arguments in the base schema.
    json_model_override_args: str = ""
    enable_weights_cpu_backup: bool = False


def server_config(config):
    path = Path(config.model_path) / "config.json"
    if isinstance(config, _ServerConfig) or not config.enable_lora or not path.is_file():
        return config
    model = json.loads(path.read_text(encoding="utf-8"))
    if model.get("model_type") != "qwen3_5":
        return config
    dims = sglang_text_dimensions(model)
    # LoRA publication only restores deltas. Without a CPU backup the serving
    # runtime resumes with uninitialized base weights after releasing memory.
    return _ServerConfig(
        **asdict(config),
        json_model_override_args=json.dumps(dims, separators=(",", ":")),
        enable_weights_cpu_backup=config.enable_memory_saver,
    )


def configure_server(config):
    """Apply the Qwen3.5 hook only to AReaL's rollout workers, never the actor."""
    config.sglang = server_config(config.sglang)
    if not isinstance(config.sglang, _ServerConfig):
        return {}
    # AReaL copies the first scheduling spec to each replica. LIBERO profiles
    # inherit this from the actor, so avoid modifying either shared object.
    worker, *others = config.rollout.scheduling_spec
    extra = sglang_lora_env(worker.env_vars)
    if getattr(config, "enable_offload", False):
        # The forked worker inherits the actor's process-wide TMS preload.
        # SGLang must enter its own memory regions, even on the same GPU.
        extra["AREAL_SGLANG_DROP_LD_PRELOAD"] = "1"
    config.rollout.scheduling_spec = (replace(worker, env_vars={**worker.env_vars, **extra}), *others)
    return extra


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
