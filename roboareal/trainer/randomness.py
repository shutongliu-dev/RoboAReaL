"""Training-rank RNG snapshots. The simulator and the sampler own separate streams."""

import hashlib
import os
from pathlib import Path
import random
from tempfile import NamedTemporaryFile


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save_rng(directory, rank=0):
    """Write a CPU-loadable, weights_only-safe state before the policy commit."""
    import numpy as np
    import torch

    generator, keys, index, gaussian, cached = np.random.get_state()
    state = {
        "rank": rank,
        "python": random.getstate(),
        "numpy": (generator, keys.tolist(), index, gaussian, cached),
        "torch": torch.get_rng_state(),
        # Each FSDP worker owns its local device. Avoid creating CUDA contexts
        # on the other ranks' devices when a launcher exposes all of them.
        "cuda": torch.cuda.get_rng_state() if torch.cuda.is_initialized() else None,
    }
    path = Path(directory) / f"rng-rank-{rank}.pt"
    with NamedTemporaryFile(dir=directory, delete=False) as stream:
        name = Path(stream.name)
        try:
            torch.save(state, stream)
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            name.replace(path)
        finally:
            name.unlink(missing_ok=True)
    return _digest(path)


def restore_rng(directory, digest, rank=0):
    """Restore after model/optimizer initialization, before the next training step."""
    import numpy as np
    import torch

    path = Path(directory) / f"rng-rank-{rank}.pt"
    if _digest(path) != digest:
        raise ValueError("Training RNG checkpoint digest mismatch")
    state = torch.load(path, weights_only=True, map_location="cpu")
    if rank != state["rank"] or (state["cuda"] is not None) != torch.cuda.is_initialized():
        raise ValueError("Training RNG rank or device mismatch")
    generator, keys, index, gaussian, cached = state["numpy"]
    np.random.set_state((generator, np.asarray(keys, dtype=np.uint32), index, gaussian, cached))
    random.setstate(state["python"])
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"])
