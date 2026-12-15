"""Export a runtime trace for Perfetto and compute overlap without double counting."""
import argparse
import json
from pathlib import Path

from .metrics import stage_timings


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
    return sum(max(0, min(y, v)-max(x, u)) for x,y in a for u,v in b)


def timeline(run):
    def load(path):
        return json.loads(path.read_text())
    if (run / "run.json").exists():
        from .backends.journal import RunJournal
        from .backends.publication import active_binding
        journal = RunJournal(run)
        updates = journal.history(load(run / "run.json")["initial"], active_binding(journal.registry))
    else:
        updates = load(run / ("result.json" if (run / "result.json").exists() else "progress.json"))["updates"]
    events = []
    def span(pid, tid, name, start, end, **details):
        events.append(dict(ph="X", pid=pid, tid=tid, name=name,
                           ts=start//1000, dur=(end-start)//1000, args=details))

    gpu = run.with_suffix(".gpu")
    if gpu.exists():
        from datetime import datetime
        for line in gpu.read_text().splitlines():
            try:
                date, index, util, mib = line.split(", ")
                epoch = datetime.strptime(date, "%Y/%m/%d %H:%M:%S.%f").timestamp()
                events.append(dict(ph="C", pid=4, tid=int(index), name="GPU "+index+" utilization",
                                   ts=int(epoch*1e6), args={"percent":float(util)}))
            except ValueError:
                continue
    for row in updates:
        p = row["publication"]
        span(1, 1, "train", row["training_started_ns"], row["optimizer_finished_ns"],
             group=row["group"], lag=row["lag"], tokens=row["masks"]["response_tokens"])
        stages = stage_timings(row)
        if "checkpoint_write" not in stages:
            end = p.get("sync_started_ns", p["publish_started_ns"])
            if end > row["optimizer_finished_ns"]:
                span(1, 1, "checkpoint", row["optimizer_finished_ns"], end)
        for lane, key in enumerate(("actor_digest", "checkpoint_write", "checkpoint_verify", "drain", "xccl"), 2):
            if key in stages:
                span(1, lane, key, *stages[key], revision=p["active"]["revision"])
        span(1, 1, "publish", p.get("sync_started_ns", p["publish_started_ns"]), p["routing_committed_ns"],
             revision=p["active"]["revision"])
    for path in run.glob("groups/*/rollouts.json"):
        data = load(path)
        span(2, data["group"], "group", data["admitted_ns"], data["completed_ns"],
             rewards=data["rewards"], revision=data["policy"]["revision"])
    for path in run.glob("decision-runs/*/preparation.json"):
        for i, row in enumerate(load(path)):
            span(5, i, "prepare", row["start_ns"], row["end_ns"], scene=row["key"])
    for path in run.glob("decision-runs/*/events.jsonl"):
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if "end_ns" not in row:
                continue  # Older logs have no reliable conversion from monotonic to wall time.
            end = row["end_ns"]
            start = end-round(row["service_s"]*1e9)
            span(3, row["worker"], row["kind"], start, end, node=row["node"],
                 deps=row["deps"], wait_ms=row["wait_s"]*1000, resources=row["resources"])
    return {"traceEvents": events, "displayTimeUnit": "ms"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    from .viewer import render
    data = timeline(args.run)
    (args.run / "timeline.json").write_text(json.dumps(data))
    (args.run / "timeline.html").write_text(render(data),encoding="utf-8")
