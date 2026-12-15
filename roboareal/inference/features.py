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


def archive_images(root, images):
    """Address pre-encoder images by tensor contents, including layout and dtype."""
    import torch

    pixels = images["pixel_values"].detach().cpu()
    grids = images["image_grid_thw"].detach().cpu()
    if pixels.ndim != 2 or grids.ndim != 2 or grids.size(1) != 3 or (grids <= 0).any():
        raise ValueError("Expected flattened image patches and positive THW grids")
    split = grids.prod(1).tolist()
    if sum(split) != pixels.size(0):
        raise ValueError("Grid lengths must cover all pixels")
    refs = []
    for grid, image in zip(grids, pixels.split(split), strict=True):
        digest = hashlib.sha256(image.contiguous().view(torch.uint8).numpy()).hexdigest()
        metadata = ["processed-v1", grid.tolist(), str(grid.dtype), list(image.shape), str(image.dtype), digest]
        refs.append(archive(root, metadata, {"pixel_values": image.clone(),
                                           "image_grid_thw": grid[None].clone()}))
    return refs


def _read_feature(folder, key):
    import torch

    if len(key) != 64 or any(c not in "0123456789abcdef" for c in key):
        raise ValueError("Bad visual trace key")
    return torch.load(folder / "features" / (key + ".pt"), mmap=True, map_location="cpu", weights_only=True)


def load_trace(path):
    """Join camera inputs in request order, including repeated images and mixed cache hits."""
    import torch

    row = torch.load(path, map_location="cpu", weights_only=True)
    folder = Path(path).parent
    if row.get("session_digest") == folder.name and folder.parent.name == "sessions":
        folder = folder.parents[1]
    if "vision_ref" in row:
        row["vision"] = _read_feature(folder, row["vision_ref"])
    elif "vision_refs" in row:
        refs = row["vision_refs"]
        if not refs or len(refs) != len(row["vision_layout"]["image"]):
            raise ValueError("Feature references do not match the image layout")
        # Only pre-encoder pixels are shared. Forward, position encoding and
        # gradients are always recomputed under the current actor weights.
        images = {key: _read_feature(folder, key) for key in set(refs)}
        row["vision"] = {k: torch.cat([images[key][k] for key in refs], dim=0)
                         for k in ("pixel_values", "image_grid_thw")}
    return row


def write_trace(destination, trace):
    """Commit one call atomically. Reused request identifiers are errors."""
    import torch

    with NamedTemporaryFile(dir=destination.parent, delete=False) as output:
        tmp = Path(output.name)
        try:
            torch.save(trace, output)
            output.flush()
            os.fsync(output.fileno())
            output.close()
            destination.hardlink_to(tmp)
        finally:
            tmp.unlink(missing_ok=True)
