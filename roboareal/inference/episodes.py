"""Join model calls to a black-box session without access to its messages."""
from pathlib import Path
import math
import re

from roboareal.trajectory import Turn
from .features import load_trace


def episode_from_calls(calls, *, binding, session_digest, identity, case, reward,
                       start_ns, end_ns, terminal_ns):
    if not re.fullmatch("[0-9a-f]{64}", session_digest) or not math.isfinite(reward):
        raise ValueError("Invalid session or reward")
    if start_ns >= end_ns or terminal_ns < start_ns:
        raise ValueError("Invalid session window")
    selected = []
    version = binding["weight_sha256"][:16]
    for path, row in calls:
        if row.get("session_digest") != session_digest:
            continue
        start, end = row["captured_at_ns"], row["completed_at_ns"]
        if not start_ns <= start <= end <= end_ns:
            raise ValueError("Call outside agent lifetime")
        if (row["model_alias"], row["policy_revision"], row["policy_version"]) != (
                binding["alias"], binding["revision"], version):
            raise ValueError("Mixed behavior policies within one session")
        if start >= terminal_ns:
            continue  # Post-finish summaries cannot affect the physical outcome.
        if end > terminal_ns:
            raise ValueError("Ambiguous in-flight call at terminal reward")
        Turn(tuple(row["prompt_ids"]), tuple(row["response_ids"]), tuple(row["old_logps"]), version)
        selected.append((start, str(path), len(row["vision_layout"].get("image", []))))
    selected.sort()
    paths = [path for _, path, _ in selected]
    if not paths or len(paths) != len(set(paths)):
        raise ValueError("Missing or duplicate model calls")
    return dict(identity=identity, case=case, reward=reward, turns=paths, policy_version=version,
                image_counts=[count for _, _, count in selected])


def trace_index(folder, sessions):
    """Keep only metadata for matching sessions. Reload visual tensors during collation."""
    for path in Path(folder).glob("*.pt"):
        trace = load_trace(path)
        if trace.get("session_digest") in sessions:
            trace.pop("vision", None)
            yield path.resolve(), trace
