"""Immutable LoRA bindings and the native AReaL disk publication path."""

import hashlib
import json
import os
import re
import time
from contextlib import contextmanager, nullcontext
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit
from urllib.request import Request, urlopen


def binding_path(root, alias):
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", alias):
        raise ValueError("Invalid versioned model alias")
    return root / f"{alias}.json"


def sync_directory(path):
    if not hasattr(os, "O_DIRECTORY"):
        return
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def sync_checkpoint(path):
    for file in path.iterdir():
        if file.is_file():
            # Windows _commit requires a writable handle. Do not truncate the
            # freshly archived checkpoint or require write access on POSIX.
            with file.open("r+b" if os.name == "nt" else "rb") as stream:
                os.fsync(stream.fileno())
    sync_directory(path)
    sync_directory(path.parent)


@contextmanager
def atomic_write(path, *, immutable=False, text=False):
    """Publish only after sync and close. Windows cannot unlink an open temporary file."""
    stream = NamedTemporaryFile(
        dir=path.parent, delete=False, mode="w" if text else "wb", encoding="utf-8" if text else None
    )
    temporary = Path(stream.name)
    try:
        with stream:
            yield stream
            stream.flush()
            os.fsync(stream.fileno())
        if immutable:
            path.hardlink_to(temporary)
        else:
            temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def store_json(path, record, *, immutable=False):
    with atomic_write(path, immutable=immutable, text=True) as stream:
        json.dump(record, stream, indent=2)
        stream.write("\n")
    sync_directory(path.parent)


def weight_kind(entry):
    """Return the weight representation of a binding (old records are LoRA)."""
    kind = entry.get("kind") or ("lora" if "adapter" in entry else "full")
    if kind not in ("lora", "full"):
        raise ValueError(f"Unknown weight representation: {kind}")
    return kind


def weight_path(entry):
    """Return the checkpoint directory for any binding representation."""
    kind = weight_kind(entry)
    value = entry.get("adapter" if kind == "lora" else "path")
    if not value:
        value = entry.get("path")
    if not value:
        raise ValueError("Weight binding has no checkpoint path")
    return Path(value)


def make_binding(alias, revision, digest, path=None, *, kind="lora"):
    if revision < 0 or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError("Invalid policy revision or weight SHA-256")
    if kind not in ("lora", "full"):
        raise ValueError("kind must be lora or full")
    entry = {"alias": alias, "revision": revision, "weight_sha256": digest, "kind": kind}
    if kind == "lora":
        if path is None:
            raise ValueError("A LoRA binding needs an adapter directory")
        entry["adapter"] = str(Path(path).resolve(strict=True))
    elif path is not None:
        entry["path"] = str(Path(path).resolve(strict=True))
    return entry


def read_binding(root, alias):
    entry = json.loads(binding_path(root, alias).read_text(encoding="utf-8"))
    if entry["alias"] != alias or not re.fullmatch(r"[0-9a-f]{64}", entry["weight_sha256"]):
        raise ValueError("Alias does not match its recorded weight binding")
    weight_kind(entry)
    return entry


def active_binding(root):
    alias = json.loads((root / "active.json").read_text(encoding="utf-8"))["alias"]
    return read_binding(root, alias)


def adapter_digest(path):
    import torch
    from safetensors import safe_open

    digest = hashlib.sha256()
    with safe_open(path / "adapter_model.safetensors", framework="pt", device="cpu") as tensors:
        keys = sorted(tensors.keys())
        if not keys:
            raise ValueError("The published adapter has no weight tensors")
        for name in keys:
            digest.update(tensors.get_tensor(name).to(torch.float32).numpy().tobytes())
    return digest.hexdigest()


def verify_weight(entry):
    """Check a disk adapter against its recorded identity.

    Full-parameter bindings carry a fast FSDP-sharded identity, which can only
    be recomputed from the loaded model (see ``digest_trainable``); exported HF
    checkpoints use the separate portable ``full_model_digest``.
    """
    if weight_kind(entry) != "lora":
        raise ValueError(
            "Full-weight bindings are verified by loading under FSDP; use full_model_digest for HF exports"
        )
    actual = adapter_digest(weight_path(entry))
    if actual != entry["weight_sha256"]:
        raise ValueError(f"Weight files do not match binding {entry['alias']}")
    return actual


def loopback_address(endpoint):
    url = urlsplit(endpoint)
    if (
        url.scheme != "http"
        or url.hostname != "127.0.0.1"
        or not url.port
        or url.username
        or url.password
        or url.path
        or url.query
        or url.fragment
    ):
        raise ValueError("The publication adapter requires an explicit private loopback server")
    return url.netloc


def verify_model_path(endpoint, alias, adapter):
    with urlopen(f"{endpoint}/v1/models", timeout=10) as response:
        paths = [item["root"] for item in json.load(response)["data"] if item["id"] == alias]
    if len(paths) != 1 or not (
        paths[0] == str(adapter.resolve()) or (adapter.is_absolute() and paths[0] == str(adapter))
    ):
        raise ValueError(f"{endpoint} did not register {alias} with the exported weights")


def restore_served_binding(endpoint, entry, *, sglang=False):
    loopback_address(endpoint)
    if weight_kind(entry) != "lora":
        raise ValueError(
            "Full-weight bindings are published through the weight synchronizer, not by adapter reload"
        )
    adapter = Path(entry["adapter"])
    if adapter_digest(adapter) != entry["weight_sha256"]:
        raise ValueError(f"Archived weights changed for {entry['alias']}")
    route = "/load_lora_adapter" if sglang else "/v1/load_lora_adapter"
    request = Request(
        endpoint + route,
        data=json.dumps({"lora_name": entry["alias"], "lora_path": str(adapter)}).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urlopen(request, timeout=30) as response:
        response.read()
    verify_model_path(endpoint, entry["alias"], adapter)


@contextmanager
def native_rollout(endpoint, registry, config, *, keep_requests=False, full_weight=False):
    from areal.api.cli_args import NameResolveConfig
    from areal.api.io_struct import HttpRequest
    from areal.engine.vllm_remote import VLLMBackend
    from areal.infra.remote_inf_engine import RemoteInfEngine
    from areal.utils import name_resolve

    address = loopback_address(endpoint)
    name_resolve.reconfigure(NameResolveConfig(type="nfs", nfs_record_root=str(registry / "names")))

    class StockVLLMBackend(VLLMBackend):
        def get_pause_request(self):
            # A new immutable LoRA alias can be registered with old requests
            # suspended in place. Their weights and cached context stay valid.
            pause = "/pause?mode=keep&clear_cache=false" if keep_requests else "/pause?mode=wait"
            return HttpRequest(endpoint=pause, payload={})

        def get_resume_request(self):
            return HttpRequest(endpoint="/resume", payload={})

    if config.backend.startswith("sglang:"):
        from areal.engine.sglang_remote import SGLangBackend
        from roboareal.inference.areal_proxy import PinnedEngine

        class SessionEngine(PinnedEngine, RemoteInfEngine):
            pass

        rollout = SessionEngine(config, SGLangBackend())
    else:
        backend = VLLMBackend() if full_weight else StockVLLMBackend()
        rollout = RemoteInfEngine(config, backend)
    try:
        rollout.initialize(addr=address, train_data_parallel_size=1)
        yield rollout
    finally:
        rollout.destroy()


def disk_update(registry, revision):
    from areal.api.io_struct import WeightUpdateMeta

    return WeightUpdateMeta(
        type="disk",
        path=str(registry / "weights" / f"weight_update_v{revision}"),
        use_lora=True,
        lora_name="roboareal",
        version=revision,
        clear_checkpoint_after_load=False,
    )


def publish_native(actor, *, endpoint, registry, revision, digest, rollout=None, prepare_commit=None):
    """Publish the actor through AReaL and commit the request-routing pointer on success."""
    import fcntl
    import logging

    from areal.api.cli_args import InferenceEngineConfig
    from areal.api.io_struct import get_versioned_lora_name

    registry = registry.resolve(strict=True)
    alias = get_versioned_lora_name("roboareal", revision)
    with (registry / ".publish.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        old = active_binding(registry)
        if old["revision"] != actor.get_version() or revision != old["revision"] + 1:
            raise ValueError("Publication can only advance the active behavior policy by one revision")
        if binding_path(registry, alias).exists():
            raise ValueError("A published alias cannot be overwritten")
        adapter = registry / "weights" / f"weight_update_v{revision}"
        if adapter.exists():
            raise FileExistsError(f"Use a new registry after an incomplete export: {adapter}")
        if rollout is None:
            config = InferenceEngineConfig(
                backend="vllm:d1",
                experiment_name=actor.config.experiment_name,
                trial_name=actor.config.trial_name,
                use_lora=True,
                lora_name="roboareal",
                request_timeout=60,
                request_retries=1,
            )
            engine = native_rollout(endpoint, registry, config)
        else:
            if rollout.get_version() != old["revision"]:
                raise ValueError("Rollout engine disagrees with the committed policy")
            engine = nullcontext(rollout)
        with engine as rollout:
            rollout.set_version(old["revision"])
            meta = disk_update(registry, revision)
            actor.connect_engine(rollout, meta)
            started = time.time_ns()
            try:
                # The native future waits on the actor's export-ready rendezvous.
                actor.update_weights(meta)
            except Exception:
                try:
                    rollout.continue_generation()
                except Exception:
                    logging.getLogger(__name__).exception("Could not resume after a failed publication")
                raise
            verify_model_path(endpoint, alias, adapter)
            if adapter_digest(adapter) != digest:
                raise ValueError("Published tensors do not match the training actor")
            sync_checkpoint(adapter)
            entry = make_binding(alias, revision, digest, adapter)
            store_json(binding_path(registry, alias), entry, immutable=True)
            report = {
                "previous": old,
                "active": entry,
                "native_actor_revision": revision,
                "native_rollout_revision": revision,
                "publish_started_ns": started,
                "routing_committed_ns": time.time_ns(),
            }
            if prepare_commit is not None:
                prepare_commit(report)
                report = {**report, "routing_committed_ns": time.time_ns()}
            actor.set_version(revision)
            rollout.set_version(revision)
            store_json(
                registry / "active.json", {"alias": alias, "committed_ns": report["routing_committed_ns"]}
            )
            return report
