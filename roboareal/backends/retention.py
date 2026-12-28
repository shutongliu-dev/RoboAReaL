"""Offline lifecycle of committed FSDP exports. No directory deletion."""

from contextlib import contextmanager
import os
import re
import stat

from .journal import read_json
from .publication import active_binding, read_binding, store_json, sync_directory, weight_kind, weight_path


@contextmanager
def archive_access(root, *, exclusive=False):
    """Evaluators can read concurrently with training. Maintenance needs exclusive access."""
    import fcntl

    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        try:
            fcntl.flock(fd, (fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH) | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Checkpoint maintenance or evaluation holds the archive") from exc
        yield
    finally:
        os.close(fd)


def _directories(journal, entry):
    revision = entry["revision"]
    full = weight_kind(entry) == "full"
    trained = journal.checkpoint(revision) / ("model" if full else "adapter")
    served = weight_path(entry)
    mirror = journal.registry / "weights" / f"weight_update_v{revision}"
    if served != trained and (full or served != mirror):
        raise ValueError("Published checkpoint is outside its generated path")
    for folder in dict.fromkeys((trained, served)):
        if (
            folder.resolve(strict=True) != folder
            or not folder.is_dir()
            or not folder.is_relative_to(journal.root)
        ):
            raise ValueError(f"Unexpected checkpoint directory {folder}")
        yield folder


def _paths(journal, row):
    """Enumerate only generated weight payloads and known optimizer shards."""
    entry = row["publication"]["active"]
    primary, *replicas = _directories(journal, entry)
    if weight_kind(entry) == "lora":
        yield primary / "adapter_model.safetensors"
        for directory in replicas:
            yield directory / "adapter_model.safetensors"
    else:
        index = primary / "model.safetensors.index.json"
        if os.path.lexists(index):
            if index.is_symlink() or not index.is_file():
                raise ValueError("Invalid checkpoint index")
            names = sorted(set(read_json(index)["weight_map"].values()))
            if not names or any(
                not re.fullmatch(r"model-[0-9]{5}-of-[0-9]{5}\.safetensors", n) for n in names
            ):
                raise ValueError("Unrecognized model shard")
            for name in names:
                yield primary / name
        else:
            yield primary / "model.safetensors"
    world = len(row.get("ranks", [])) or 1
    for rank in range(world):
        yield primary / f"optim_world_size_{world}_rank_{rank}.pt"


def _identity(path):
    info = path.stat(follow_symlinks=False)
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or path.resolve(strict=True) != path:
        raise ValueError(f"Expected an single-link regular payload at {path}")
    return [info.st_dev, info.st_ino, info.st_mtime_ns, info.st_size]


def _marker(journal, step):
    return journal.checkpoint(step) / "retired.json"


def retirement(journal, row):
    """Validate a durable retirement record without following paths in it."""
    entry = row["publication"]["active"]
    marker = _marker(journal, entry["revision"])
    if not os.path.lexists(marker):
        return None
    if marker.is_symlink() or not marker.is_file():
        raise ValueError("Invalid checkpoint retirement marker")
    receipt = read_json(marker)
    names = {str(p.relative_to(journal.root)) for p in _paths(journal, row)}
    if (
        receipt.get("binding") != entry
        or receipt.get("format") != 1
        or set(receipt.get("files", {})) != names
    ):
        raise ValueError("Retirement receipt differs from the committed checkpoint")
    return receipt


def _selection(journal, keep, pins):
    if type(keep) is not int or keep < 1 or any(type(i) is not int or i < 0 for i in pins):
        raise ValueError("Keep at least the active version and use nonnegative revision pins")
    run = read_json(journal.root / "run.json")
    active = active_binding(journal.registry)
    history = journal.history(run["initial"], active)
    lag = run["configuration"]["max_lag"]
    if type(lag) is not int or lag < 0:
        raise ValueError("Invalid lag window")
    threshold = active["revision"] - max(keep - 1, lag)
    versions = {row["publication"]["active"]["revision"] for row in history}
    if not set(pins).issubset(versions | {run["initial"]["revision"]}):
        raise ValueError("Pinned version is outside the committed range")
    for row in history:
        entry = row["publication"]["active"]
        step = entry["revision"]
        if read_binding(journal.registry, entry["alias"]) != entry:
            raise ValueError(f"Registry mismatch for v{step}")
        if step in pins or step >= threshold:
            if retirement(journal, row) and (step in pins or step >= active["revision"] - lag):
                raise ValueError(f"Requested v{step} has already been retired")
            continue
        yield row


def prune_candidates(journal, keep, pins=()):
    """Directories for the legacy preview API. Application removes specific files only."""
    return [
        path
        for row in _selection(journal, keep, pins)
        if not retirement(journal, row)
        for path in _directories(journal, row["publication"]["active"])
    ]


def _pending(journal, row):
    entry = row["publication"]["active"]
    receipt = retirement(journal, row)
    pending = {}
    for path in _paths(journal, row):
        name = str(path.relative_to(journal.root))
        if receipt and not os.path.lexists(path):
            continue
        signature = _identity(path)
        if receipt and receipt["files"][name] != signature:
            raise ValueError(f"Refusing to remove a replaced payload at {path}")
        pending[name] = signature
    return receipt or dict(binding=entry, files=pending, format=1), pending


def maintain(journal, keep, *, pins=(), apply=False):
    """Preflight all exports before retirement. A failed deletion can be retried."""
    if type(apply) is not bool:
        raise ValueError("apply must be a boolean")
    pins = tuple(pins)
    with journal.lock(), archive_access(journal.root, exclusive=True):
        if (journal.registry / "updating.json").exists():
            raise ValueError("Incomplete publication, resume before pruning")
        selected = list(_selection(journal, keep, pins))
        work = [(row, *_pending(journal, row)) for row in selected]
        work = [(row, receipt, files) for row, receipt, files in work if files]
        summary = dict(
            applied=apply,
            revisions=[r["binding"]["revision"] for _, r, _ in work],
            bytes=sum(v[-1] for _, _, files in work for v in files.values()),
            weights=[name for _, _, files in work for name in files],
        )
        if not apply or not work:
            return summary
        # Verify the fallback and every checkpoint before marking the first one retired.
        journal.verify(all_versions=True)
        for row, receipt, files in work:
            step = receipt["binding"]["revision"]
            if retirement(journal, row) is None:
                store_json(_marker(journal, step), receipt, immutable=True)
            for path in _paths(journal, row):
                name = str(path.relative_to(journal.root))
                if name in files:
                    if _identity(path) != files[name]:
                        raise ValueError(f"Payload changed during verification at {path}")
                    path.unlink()
                    sync_directory(path.parent)
        return summary
