"""Export a runtime trace for Perfetto and compute overlap without double counting."""

import argparse
from collections import defaultdict
from datetime import datetime
import math
import json
from pathlib import Path

from .episode_timing import episode_spans
from .metrics import stage_timings, percentiles


def merged(intervals):
    out = []
    for start, end in sorted(intervals):
        if end < start:
            raise ValueError("Negative duration")
        if out and start <= out[-1][1]:
            out[-1] = (out[-1][0], max(end, out[-1][1]))
        else:
            out.append((start, end))
    return out


def overlap(a, b):
    a, b = merged(a), merged(b)
    i = j = total = 0
    while i < len(a) and j < len(b):
        x, y = a[i]
        u, v = b[j]
        total += max(0, min(y, v) - max(x, u))
        if y <= v:
            i += 1
        else:
            j += 1
    return total


ENVIRONMENT_STAGES = ("prefix", "physics", "reuse", "snapshot", "recover")


def environment_activity(windows):
    """Count concurrent or nested environment requests once, including queueing."""
    periods = merged(span for key in ENVIRONMENT_STAGES for span in windows.get(key, ()))
    if not periods:
        return None
    occupied = sum(b - a for a, b in periods)
    result = {"occupied_s": occupied / 1e6}
    train = windows.get("train")
    if train:
        shared = overlap(periods, train)
        result["during_train_s"] = shared / 1e6
        result["outside_train_s"] = (occupied - shared) / 1e6
        if windows.get("model"):
            covered = overlap(periods, [*train, *windows["model"]])
            result["outside_train_and_recorded_model_s"] = (occupied - covered) / 1e6
    return result


def coverage(events):
    windows = defaultdict(list)
    for event in events:
        if event["ph"] == "X":
            start = event["ts"]
            windows[event["name"]].append((start, start + event["dur"]))
    summary = {}
    for key, intervals in windows.items():
        summary[key] = dict(
            count=len(intervals),
            occupied_s=sum(b - a for a, b in merged(intervals)) / 1e6,
            latency_ms=percentiles((b - a) / 1000 for a, b in intervals),
        )
    periods = merged(interval for values in windows.values() for interval in values)
    elapsed = (periods[-1][1] - periods[0][0]) / 1e6 if periods else 0
    overlap_stages = ("agent", "model", "group", "physics", "tool", "prepare", "prefix")
    result = dict(
        elapsed_s=elapsed,
        stages=summary,
        overlap_with_train_s={key: overlap(windows["train"], windows[key]) / 1e6 for key in overlap_stages},
    )
    activity = environment_activity(windows)
    if activity:
        result["environment_activity"] = activity
    return result


def gpu_events(path, events):
    if not path.exists() or not events:
        return
    begin = min(row["ts"] for row in events)
    end = max(row["ts"] + row["dur"] for row in events)
    with path.open(encoding="utf-8") as file:
        for line in file:
            try:
                date, index, util, memory = line.split(", ")
                stamp = int(datetime.strptime(date, "%Y/%m/%d %H:%M:%S.%f").timestamp() * 1e6)
                util, memory = float(util), float(memory)
                if not (begin <= stamp <= end and 0 <= util <= 100 and math.isfinite(memory)):
                    continue
                events.append(
                    dict(
                        ph="C",
                        pid=4,
                        tid=int(index),
                        name="GPU " + index + " utilization",
                        ts=stamp,
                        args={"percent": util, "mib": memory},
                    )
                )
            except ValueError:
                continue


def timeline(run, *, legacy=False):
    def load(path):
        return json.loads(path.read_text(encoding="utf-8"))

    if (run / "run.json").exists():
        from .backends.journal import RunJournal
        from .backends.publication import active_binding

        journal = RunJournal(run)
        updates = journal.history(load(run / "run.json")["initial"], active_binding(journal.registry))
    else:
        updates = load(run / ("result.json" if (run / "result.json").exists() else "progress.json"))[
            "updates"
        ]
    events = []

    def span(pid, tid, name, start, end, **details):
        if end < start:
            raise ValueError(f"Negative {name} interval")
        events.append(
            dict(
                ph="X", pid=pid, tid=tid, name=name, ts=start // 1000, dur=(end - start) // 1000, args=details
            )
        )

    for row in updates:
        p = row.get("publication")
        span(
            1,
            1,
            "train",
            row["training_started_ns"],
            row["optimizer_finished_ns"],
            group=row["group"],
            lag=row["lag"],
            tokens=row["masks"]["response_tokens"],
        )
        for rank in row.get("ranks", ()):
            for phase in rank.get("phases", ()):
                # Relative offsets share rank zero's origin. They do not assume synchronized node clocks.
                start = row["training_started_ns"] + phase["offset_ns"]
                span(
                    13,
                    rank["rank"],
                    phase["stage"],
                    start,
                    start + phase["elapsed_ns"],
                    group=row["group"],
                    cpu_ms=round(phase["cpu_ns"] / 1e6, 3),
                    stream_ms=phase.get("stream_ms"),
                    input_tokens=rank["input_tokens"],
                )
        if p is None:
            continue  # Offline actor replay has no publication.
        stages = stage_timings(row)
        if "checkpoint_write" not in stages:
            end = p.get("sync_started_ns", p["publish_started_ns"])
            if end > row["optimizer_finished_ns"]:
                span(1, 1, "checkpoint", row["optimizer_finished_ns"], end)
        for lane, key in enumerate(
            ("actor_digest", "checkpoint_write", "checkpoint_verify", "drain", "xccl"), 2
        ):
            if key in stages:
                span(1, lane, key, *stages[key], revision=p["active"]["revision"])
        span(
            1,
            1,
            "publish",
            p.get("sync_started_ns", p["publish_started_ns"]),
            p["routing_committed_ns"],
            revision=p["active"]["revision"],
        )
    used = {row["group"]: row["lag"] for row in updates}
    for path in sorted(run.glob("groups/*/rollouts.json")):
        data = load(path)
        gid = data["group"]
        discard = path.parent / "discard.json"
        decision = "trained" if gid in used else "discarded" if discard.exists() else "unconsumed"
        span(
            2,
            gid,
            "group",
            data["admitted_ns"],
            data["completed_ns"],
            group=gid,
            rewards=data.get("rewards", []),
            revision=data["policy"]["revision"],
            decision=decision,
            lag=used.get(gid),
            episodes=len(data.get("episodes", [])),
        )
        for index, episode in enumerate(data.get("episodes", [])):
            episode_spans(run, path.parent, data, episode, index, span, legacy=legacy)
    for path in run.glob("decision-runs/*/preparation.json"):
        for i, row in enumerate(load(path)):
            span(5, i, "prepare", row["start_ns"], row["end_ns"], scene=row["key"])
    for path in run.glob("decision-runs/*/events.jsonl"):
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if "end_ns" not in row:
                continue  # Older logs have no reliable conversion from monotonic to wall time.
            end = row["end_ns"]
            start = end - round(row["service_s"] * 1e9)
            span(
                3,
                row["worker"],
                row["kind"],
                start,
                end,
                node=row["node"],
                deps=row["deps"],
                wait_ms=row["wait_s"] * 1000,
                resources=row["resources"],
            )
    summary = coverage(events)
    gpu_events(run.with_suffix(".gpu"), events)
    return {"traceEvents": events, "displayTimeUnit": "ms", "otherData": summary}


def report(run, output, *, legacy=False):
    from .viewer import render
    from .backends.publication import store_json

    data = timeline(run, legacy=legacy)
    output.mkdir(exist_ok=True, parents=True)
    store_json(output / "timeline.json", data)
    store_json(output / "coverage.json", data["otherData"])
    (output / "timeline.html").write_text(render(data), encoding="utf-8")
    return data["otherData"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--read-legacy-traces", action="store_true")
    args = parser.parse_args()
    report(args.run, args.run, legacy=args.read_legacy_traces)
