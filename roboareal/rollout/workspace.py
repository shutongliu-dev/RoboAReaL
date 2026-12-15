"""Repeatable empty working directories for external agent evaluations."""

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path


@contextmanager
def agent_workspace(root, episode, task):
    """Reuse a task's path. Archive the files after each isolated invocation.

    A stale directory left by a crash fences future attempts. Never remove it
    or silently let the next agent inherit memory from a previous session.
    """
    if root is None:
        yield episode
        return
    root = Path(root).resolve()
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    if root.stat().st_dev != episode.stat().st_dev or root.is_relative_to(episode.resolve()):
        raise ValueError("Agent workspace must be outside the episode and on the same filesystem")
    key = hashlib.sha256(json.dumps(task, sort_keys=True, allow_nan=False,
                                    separators=(",", ":")).encode()).hexdigest()
    path = root / ("case-" + key[:24])
    archive = episode / "workspace"
    if os.path.lexists(archive):
        raise FileExistsError(f"Refusing to overwrite archived workspace at {archive}")
    try:
        path.mkdir(mode=0o700)
    except FileExistsError as error:
        raise FileExistsError(f"Busy or stale workspace at {path}") from error
    owned = path.stat(follow_symlinks=False)
    try:
        yield path
    finally:
        if not os.path.samestat(owned, path.stat(follow_symlinks=False)) or os.path.lexists(archive):
            raise RuntimeError("Agent workspace or archive changed identity")
        path.rename(archive)
