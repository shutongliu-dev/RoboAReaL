"""Weight identities shared by checkpoints, registries and synchronizers."""

from __future__ import annotations

import hashlib
from pathlib import Path


def tensor_identity(digest, name, tensor):
    """Hash one logical model parameter independently of its sharding."""
    digest.update(name.encode("utf-8"))
    digest.update(repr(tuple(tensor.shape)).encode("ascii"))
    digest.update(str(tensor.dtype).encode("ascii"))
    digest.update(memoryview(tensor.contiguous().view(-1).view(__import__("torch").uint8).cpu().numpy()))
    return digest


def full_state_digest(items):
    """Canonical SHA-256 over a sorted iterable of (name, full tensor)."""
    import torch

    digest = hashlib.sha256()
    for name, tensor in sorted(items, key=lambda pair: pair[0]):
        tensor = tensor.detach().to(dtype=torch.bfloat16 if tensor.dtype == torch.bfloat16 else tensor.dtype)
        tensor_identity(digest, name, tensor)
    return digest.hexdigest()


def full_model_files(path):
    """Map logical state-dict names to files of a Hugging Face checkpoint."""
    path = Path(path)
    index = path / "model.safetensors.index.json"
    if index.exists():
        return path, __import__("json").loads(index.read_text())["weight_map"]
    single = path / "model.safetensors"
    if single.exists():
        from safetensors import safe_open

        with safe_open(single, framework="pt", device="cpu") as f:
            return path, {name: single.name for name in f.keys()}
    raise FileNotFoundError(f"No model.safetensors[.index.json] in {path}")


def full_model_digest(path):
    """Digest a full-parameter safetensors checkpoint without materializing a model."""
    from safetensors import safe_open
    from contextlib import ExitStack

    path, mapping = full_model_files(path)
    digest = hashlib.sha256()
    with ExitStack() as stack:
        handles = {}
        for name in sorted(mapping):
            file = mapping[name]
            if file not in handles:
                handles[file] = stack.enter_context(safe_open(path / file, framework="pt", device="cpu"))
            tensor = handles[file].get_tensor(name)
            tensor_identity(digest, name, tensor)
    return digest.hexdigest()


def full_parameters_digest(model):
    """Digest the FSDP-sharded trainable state without materializing a full copy.

    Every rank hashes its own local shards and the hashes are combined in rank
    order. This is a fast, reproducible identity for a given FSDP placement; it
    avoids all-gathering 9B parameters on every optimizer step. For a portable
    checkpoint digest use ``full_model_digest`` on the exported HF directory.
    """
    from torch.distributed.tensor import DTensor
    import torch.distributed as dist

    digest = hashlib.sha256()
    items = sorted(
        (name, parameter) for name, parameter in model.named_parameters() if parameter.requires_grad
    )
    if not items:
        raise ValueError("Model has no trainable parameters")
    for name, parameter in items:
        data = parameter.detach()
        if isinstance(data, DTensor):
            data = data.to_local().detach()
        tensor_identity(digest, name, data)
    local = digest.hexdigest()
    if dist.is_available() and dist.is_initialized():
        parts = [None] * dist.get_world_size()
        dist.all_gather_object(parts, local)
        return hashlib.sha256(("|".join(parts)).encode("ascii")).hexdigest()
    return local


def optimizer_fingerprints(path, *, parallel=False):
    """Fingerprint the scheduler and every FSDP optimizer shard in a checkpoint."""
    path = Path(path)
    files = sorted(path.glob("optim_world_size_*_rank_*.pt"))
    scheduler = path / "lr_scheduler.pt"
    if not files or not scheduler.is_file():
        raise FileNotFoundError(f"Incomplete optimizer/scheduler checkpoint in {path}")

    def fingerprint(file):
        with file.open("rb") as stream:
            return file.name, hashlib.file_digest(stream, "sha256").hexdigest()

    if parallel and len(files) > 1:
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=min(4, len(files))) as pool:
            return dict(pool.map(fingerprint, [scheduler, *files]))
    return dict(map(fingerprint, [scheduler, *files]))
