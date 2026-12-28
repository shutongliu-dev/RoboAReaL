"""Weight synchronization policies shared by training drivers.

The policy registry is representation-agnostic. A LoRA run publishes an adapter
through vLLM runtime loading; a full-parameter run streams the complete model
over NCCL/XCCL and swaps it in place. Durable checkpoints are separate from both
paths.
"""

from __future__ import annotations

import time
from pathlib import Path

from roboareal.backends.publication import active_binding, binding_path, make_binding, store_json


def full_weight_update_meta(chunked_mem_mb=1024):
    """AReaL native metadata for in-memory full-weight publication."""
    from areal.api.alloc_mode import ModelAllocation
    from areal.api.io_struct import WeightUpdateMeta

    return WeightUpdateMeta.from_fsdp_xccl(
        gen_allocation=ModelAllocation.from_str("vllm:d1"),
        weight_chunked_mem_mb=chunked_mem_mb,
    )


def validate_full_publication(registry, revision, actor_version):
    """Check that every rank is about to advance the committed full-weight policy."""
    old = active_binding(registry)
    if old["revision"] != actor_version or revision != old["revision"] + 1:
        raise ValueError("Full-weight publication must advance the active policy by one revision")
    if binding_path(registry, f"roboareal-v{revision}").exists():
        raise ValueError("A published alias cannot be overwritten")
    return old


def commit_full_publication(
    registry,
    revision,
    digest,
    *,
    old=None,
    timing=None,
    router=None,
    ports=(),
    checkpoint=None,
    prepare_commit=None,
):
    """Commit a full-weight revision after all ranks finished the XCCL broadcast.

    The streaming path does not copy checkpoint files for publication. A durable
    trainer can supply its own HF export path and stage the recovery record
    before advancing the only commit pointer.
    """
    import fcntl

    registry = Path(registry).resolve(strict=True)
    alias = f"roboareal-v{revision}"
    old = old or active_binding(registry)
    with (registry / ".publish.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        current = active_binding(registry)
        if current != old:
            raise ValueError("Policy registry advanced during full-weight publication")
        entry = make_binding(alias, revision, digest, checkpoint, kind="full")
        if old.get("model_path"):
            entry["model_path"] = old["model_path"]
        if digest == old["weight_sha256"]:
            raise ValueError("Full-weight update did not change the parameter digest")
        store_json(binding_path(registry, alias), entry, immutable=True)
        report = {
            "previous": old,
            "active": entry,
            "native_actor_revision": revision,
            "native_rollout_revision": revision,
            "weight_sync": {"backend": "xccl", "mode": "full-inplace"},
            **(timing or {}),
        }
        if router is not None:
            for port in ports:
                router.admit(port, alias, digest)
        report["routing_committed_ns"] = time.time_ns()
        if prepare_commit:
            prepare_commit(report)
        store_json(registry / "active.json", {"alias": alias, "committed_ns": report["routing_committed_ns"]})
        return report
