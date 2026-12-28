"""Join model calls to a black-box session without access to its messages."""

from pathlib import Path
from contextlib import contextmanager
import hashlib
import math
import re
import secrets

from roboareal.trajectory import Turn


class AmbiguousTerminalCall(ValueError):
    """A streaming request could have affected the outcome before its final token."""


def call_timing(row):
    """Keep a compact timing record separate from token IDs and image tensors."""
    return dict(
        started_ns=row["captured_at_ns"],
        ended_ns=row["completed_at_ns"],
        inputs=len(row["prompt_ids"]),
        outputs=len(row["response_ids"]),
        images=len(row["vision_layout"].get("image", [])),
    )


def call_disposition(start, end, *, start_ns, end_ns, terminal_ns, stream=None):
    if not start_ns <= start <= end <= end_ns or terminal_ns < start_ns:
        raise ValueError("Call outside agent lifetime")
    if start >= terminal_ns:
        return "post_terminal"
    if end > terminal_ns:
        if stream is False:
            return "undelivered"
        raise AmbiguousTerminalCall("Ambiguous in-flight call at terminal reward")
    return "train"


def episode_from_calls(
    calls, *, binding, session_digest, identity, case, reward, start_ns, end_ns, terminal_ns
):
    if not re.fullmatch("[0-9a-f]{64}", session_digest) or not math.isfinite(reward):
        raise ValueError("Invalid session or reward")
    if start_ns >= end_ns or terminal_ns < start_ns:
        raise ValueError("Invalid session window")
    selected = []
    post_terminal = undelivered = 0
    version = binding["weight_sha256"][:16]
    for path, row in calls:
        if row.get("session_digest") != session_digest:
            continue
        start, end = row["captured_at_ns"], row["completed_at_ns"]
        disposition = call_disposition(
            start, end, start_ns=start_ns, end_ns=end_ns, terminal_ns=terminal_ns, stream=row.get("stream")
        )
        if (row["model_alias"], row["policy_revision"], row["policy_version"]) != (
            binding["alias"],
            binding["revision"],
            version,
        ):
            raise ValueError("Mixed behavior policies within one session")
        if disposition == "post_terminal":
            post_terminal += 1
            continue  # Post-finish summaries cannot affect the physical outcome.
        if disposition == "undelivered":
            undelivered += 1
            continue
        Turn(tuple(row["prompt_ids"]), tuple(row["response_ids"]), tuple(row["old_logps"]), version)
        selected.append((start, str(path), call_timing(row)))
    selected.sort(key=lambda entry: entry[:2])
    paths = [path for _, path, _ in selected]
    if not paths or len(paths) != len(set(paths)):
        raise ValueError("Missing or duplicate model calls")
    return dict(
        identity=identity,
        case=case,
        reward=reward,
        turns=paths,
        policy_version=version,
        post_terminal_calls=post_terminal,
        undelivered_at_terminal=undelivered,
        image_counts=[timing["images"] for _, _, timing in selected],
        model_calls=[timing for _, _, timing in selected],
        process_started_ns=start_ns,
        process_ended_ns=end_ns,
        terminal_ns=terminal_ns,
    )


@contextmanager
def scoped_capture(folder, alias, *, draw_key=None):
    """Authorize exactly one random credential for a single immutable alias."""
    client_key = "roboareal-" + secrets.token_hex(24)
    digest = hashlib.sha256(("Bearer " + client_key).encode()).hexdigest()
    directory = Path(folder) / "sessions" / digest
    directory.mkdir(parents=True, mode=0o700)
    if draw_key is not None:
        from .draws import prepare

        prepare(directory, draw_key)
    admission = directory / "alias"
    admission.write_text(alias, encoding="utf-8")
    try:
        yield client_key, digest
    finally:
        admission.unlink(missing_ok=True)


def trace_index(folder, sessions):
    """Read only the requested session directories, without touching feature blobs."""
    import torch

    root = Path(folder)
    if not all(re.fullmatch("[0-9a-f]{64}", sid) for sid in sessions):
        raise ValueError("Invalid session digest")
    scoped = root / "sessions"
    dirs = [scoped / sid for sid in sessions] if scoped.is_dir() else [root]
    for directory in dirs:
        for path in directory.glob("*.pt"):
            trace = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
            if directory != root and trace.get("session_digest") != directory.name:
                raise ValueError("Cross-session capture")
            if trace.get("session_digest") in sessions:
                trace.pop("vision", None)
                yield path.resolve(), trace
