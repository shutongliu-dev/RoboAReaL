"""Share immutable processed visual inputs across sampled responses in one run."""

import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


def archive(root, processor_key, payload):
    import torch

    folder = Path(root) / "features"
    folder.mkdir(exist_ok=True)
    key = hashlib.sha256(json.dumps(processor_key, sort_keys=True).encode()).hexdigest()
    path = folder / (key + ".pt")
    if payload is not None and not path.exists():
        with NamedTemporaryFile(dir=folder, delete=False) as tmp:
            name = Path(tmp.name)
            try:
                torch.save(payload, tmp)
                tmp.flush()
                os.fsync(tmp.fileno())
                tmp.close()
                try:
                    path.hardlink_to(name)
                except FileExistsError:
                    pass
            finally:
                name.unlink(missing_ok=True)
    if not path.exists():
        raise ValueError("Processor cache hit without a matching full visual trace")
    return key


def load_trace(path):
    import torch

    row = torch.load(path, map_location="cpu", weights_only=True)
    if "vision_ref" in row:
        key = row["vision_ref"]
        if len(key) != 64 or any(c not in "0123456789abcdef" for c in key):
            raise ValueError("Bad visual trace key")
        # Memory-mapped tensors have private copy-on-write semantics. The kernel
        # can reuse their page cache without sharing mutable training inputs.
        row["vision"] = torch.load(
            Path(path).parent / "features" / (key + ".pt"), mmap=True, map_location="cpu", weights_only=True
        )
    return row
