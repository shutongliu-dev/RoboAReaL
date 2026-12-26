"""Union local gateway spans inside the waits for published learner batches."""

from bisect import bisect_right
from collections import Counter, defaultdict
import json
from pathlib import Path
import re

from roboareal.episode_timing import resource_spans
from roboareal.timeline import ENVIRONMENT_STAGES, merged

from .training_report import Trial

_ID = re.compile("[0-9a-f]{32}")


def _read(trace, episode):
    """Commit an episode's intervals only after checking the entire trace."""
    with trace.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    first, bind = rows[:2]
    env = first["session_id"]
    if (first["kind"] != "environment.open" or bind["kind"] != "session.bind"
            or bind["environment_session"] != env or rows[-1]["kind"] not in ("session.finalize", "environment.close")):
        raise ValueError("Missing gateway binding or unfinished trace")
    for seq, event in enumerate(rows, 1):
        owner = env if event["kind"].startswith("environment.") else episode
        if event["session_id"] != owner or type(event["seq"]) is not int or event["seq"] != seq:
            raise ValueError("Mismatched gateway event")

    spans = defaultdict(list)

    def record(lane, slot, name, start, end, **metadata):
        if type(start) is not int or type(end) is not int or not 0 <= start <= end < 2**63:
            raise ValueError("Invalid gateway interval")
        spans[name].append((start, end))

    resource_spans(rows, None, record, {})
    return spans


def _durations(waits, intervals):
    """Split a union across disjoint wait windows, clipping both edges."""
    durations = [0] * len(waits)
    ends = [end for _, end in waits]
    for start, end in merged(intervals):
        index = bisect_right(ends, start)
        while index < len(waits) and waits[index][0] < end:
            a, b = waits[index]
            durations[index] += min(b, end) - max(a, start)
            index += 1
    return durations


def rollout_activity(root: Path, trial: Trial | None):
    """Include filtered and failed groups. Only the wait windows require publication."""
    if trial is None or not trial.accounting or trial.problems or not trial.updates:
        return dict(unavailable="No verified published updates")
    if not trial.launches or any(row["deployment"].get("nodes") != 1 for row in trial.launches):
        return dict(unavailable="Controller and worker traces require a common single-host clock")
    waits = [(u.batch_started_ns, u.batch_ready_ns) for u in trial.updates]
    if (any(a > b for a, b in waits) or any(x[1] > y[0] for x, y in zip(waits, waits[1:]))):
        return dict(unavailable="Overlapping or reversed controller waits")
    counts = Counter(read=0, missing=0, invalid_or_unfinished=0)
    windows = defaultdict(list)
    for path in root.glob("*/*"):
        if not _ID.fullmatch(path.name) or not _ID.fullmatch(path.parent.name) or not path.is_dir():
            continue
        try:
            spans = _read(path / "gateway" / "resource-trace.jsonl", path.name)
        except FileNotFoundError:
            counts["missing"] += 1
            continue
        except (OSError, KeyError, ValueError, TypeError, OverflowError, AttributeError, RecursionError):
            counts["invalid_or_unfinished"] += 1
            continue
        counts["read"] += 1
        for name, periods in spans.items():
            windows[name].extend(periods)
    if not counts["read"]:
        return dict(traces=dict(counts), unavailable="No complete gateway traces")
    windows["environment"] = [period for k in ENVIRONMENT_STAGES for period in windows[k]]
    windows["step"] = windows["physics"] + windows["reuse"]
    times = {k: _durations(waits, windows[k]) for k in ("environment", "prefix", "step", "reuse", "tool")}
    times["rollout_wait"] = [b - a for a, b in waits]
    active, elapsed = sum(times["environment"]), sum(times["rollout_wait"])
    return dict(
        traces=dict(counts),
        **{k + "_s": round(sum(t) / 1e9, 6) for k, t in times.items()},
        environment_fraction_of_wait=round(active / elapsed, 6) if elapsed else None,
        by_update=[dict(step=u.revision, **{k + "_s": round(t[i] / 1e9, 6) for k, t in times.items()})
                   for i, u in enumerate(trial.updates)],
    )
