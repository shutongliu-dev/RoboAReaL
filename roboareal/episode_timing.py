"""Project external agent receipts into bounded timing fields, never tool payloads."""

import json
from pathlib import Path
import re

from .backends.journal import read_json


def _name(value):
    return value if isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9._-]{1,80}", value) else "custom"


def _read_legacy(run, episode):
    """Read only trusted local tensor metadata when explicitly requested."""
    from .inference.episodes import call_timing
    import torch

    root = (run / "policy-traces").resolve()
    for path in episode["turns"]:
        path = Path(path).resolve()
        if path.suffix != ".pt" or not path.is_relative_to(root):
            raise ValueError("Legacy call is outside the run's policy-traces directory")
        row = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        if row["policy_version"] != episode["policy_version"]:
            raise ValueError("Legacy call belongs to another behavior policy")
        yield call_timing(row)


def resource_spans(events, slot, span, context):
    """Project decoded gateway events without retaining payloads in a trace."""
    for row in events:
        kind = row.get("kind")
        if kind == "tool.call":
            span(
                8,
                slot,
                "tool",
                row["started_ns"],
                row["ended_ns"],
                **context,
                tool=_name(row["tool"]),
                ok=bool(row["ok"]),
            )
        elif kind == "environment.step":
            receipt = row.get("transition") or {}
            span(
                9,
                slot,
                "reuse" if receipt.get("reused") else "physics",
                row["started_ns"],
                row["ended_ns"],
                **context,
                terminal=bool(row.get("terminal")),
                source=_name(receipt.get("source", "direct")),
            )
        elif kind == "environment.prefix":
            end = row["time_ns"]
            span(
                10,
                slot,
                "prefix",
                end - round(row["ms"] * 1e6),
                end,
                **context,
                source=_name(row["source"]),
                actions=int(row["actions"]),
            )
        elif kind == "environment.continuation":
            event, end = row["event"], row["time_ns"]
            span(
                11,
                slot,
                "recover" if event["kind"] == "recovered" else "snapshot",
                end - event["elapsed_ns"],
                end,
                **context,
                replayed=event.get("replayed", 0),
            )


def _tool_events(trace, slot, span, context):
    with trace.open(encoding="utf-8") as events:
        resource_spans(map(json.loads, events), slot, span, context)


def episode_spans(run, folder, group, episode, number, span, *, legacy):
    """Resolve the process by the opaque episode ID, never by argv or a project-supplied path."""
    identity = episode.get("identity", "")
    slot = episode.get("slot", number)
    context = dict(
        group=group["group"],
        episode=number,
        revision=group["policy"]["revision"],
        agent=_name(episode.get("agent")),
        slot=slot,
    )
    proc = None
    if isinstance(identity, str) and re.fullmatch("[a-f0-9]{32}", identity):
        path = folder / identity
        if (path / "process.json").is_file():
            proc = read_json(path / "process.json")
            if proc["session_id"] != identity:
                raise ValueError("Agent receipt belongs to another session")
        trace = path / "gateway" / "resource-trace.jsonl"
        if trace.is_file():
            _tool_events(trace, slot, span, context)
    start = episode.get("process_started_ns", (proc or {}).get("started_ns"))
    end = episode.get("process_ended_ns", (proc or {}).get("ended_ns"))
    if start is not None and end is not None:
        if "leased_ns" in episode:
            span(12, slot, "lease", episode["setup_started_ns"], episode["leased_ns"], **context)
            span(12, slot, "setup", episode["leased_ns"], episode["ready_ns"], **context)
            span(12, slot, "admit", episode["ready_ns"], start, **context)
        span(
            6,
            slot,
            "agent",
            start,
            end,
            **context,
            calls=len(episode["turns"]),
            reward=episode.get("reward"),
            reused_worker=episode.get("worker_reused"),
        )
    calls = episode.get("model_calls")
    if calls is None and legacy and start is not None:
        calls = list(_read_legacy(run, episode))
    if calls is not None:
        if len(calls) != len(episode["turns"]):
            raise ValueError("Mismatch between model timings and retained responses")
        for i, call in enumerate(calls):
            a, b = call["started_ns"], call["ended_ns"]
            if start is None or not start <= a <= b <= end:
                raise ValueError("Model timing outside the recorded agent process")
            span(
                7,
                slot,
                "model",
                a,
                b,
                **context,
                turn=i,
                inputs=int(call["inputs"]),
                outputs=int(call["outputs"]),
                images=int(call["images"]),
            )
