"""Audit matched rollout scaling, physical worker failover and trainer overlap."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean

from roboareal.timeline import merged, overlap, timeline
from .audit import audit
from .report import utilization


def load(path):
    return json.loads(path.read_text())


def scale(root, devices):
    rows = load(root / "trials.json")
    baseline = rows[0]["outcomes"]
    trials = defaultdict(list)
    for row in rows:
        outcomes = row.pop("outcomes")
        row["mismatches"] = sum(a != b for a, b in zip(baseline, outcomes, strict=True))
        calls = [v["calls"] for v in row.pop("routing").values()]
        if sum(calls) != row["calls"] or row["episodes"] != len(outcomes):
            raise ValueError("Request count mismatch")
        row["calls_by_replica"] = calls
        start, end = row.pop("start_ns"), row.pop("end_ns")
        gpu = utilization(root / "gpu.csv", start / 1e9, end / 1e9)
        row["active_gpu_means"] = [
            gpu.get(str(i), {}).get("mean_percent") for i in devices[: row["replicas"]]
        ]
        trials[row["concurrency"], row["replicas"]].append(row)
    table = []
    speed = {}
    for (n, r), group in sorted(trials.items()):
        rate = sum(x["episodes"] for x in group) / sum(x["seconds"] for x in group)
        speed[n, r] = rate
        readings = [x for row in group for x in row["active_gpu_means"] if x is not None]
        table.append(
            dict(
                concurrency=n,
                replicas=r,
                episodes_s=rate,
                speedup=rate / speed[n, 1],
                efficiency=rate / speed[n, 1] / r,
                mean_trial_p95_s=mean(x["p95"] for x in group),
                gpu_pct=mean(readings) if readings else None,
                trials=group,
            )
        )
    return dict(
        table=table,
        agreement=all(not x["mismatches"] for x in rows),
        failover=load(root / "failover.json"),
        traffic=load(root / "traffic.json"),
    )


def visual(root):
    import torch

    paths = list(root.glob("*.pt"))
    expected = {}
    for path in root.parent.glob("groups/*/rollouts.json"):
        group = load(path)
        policy = group["policy"]
        for ep in group["episodes"]:
            for turn in ep["turns"]:
                name = Path(turn).name
                if name in expected:
                    raise ValueError("Shared sampled response")
                expected[name] = (policy["alias"], policy["revision"], policy["weight_sha256"][:16])
    hits = verified = 0
    for path in paths:
        row = torch.load(path, map_location="cpu", weights_only=True)
        hits += bool(row.get("processor_hit"))
        if path.name in expected:
            actual = (row["model_alias"], row["policy_revision"], row["policy_version"])
            if expected.pop(path.name) != actual:
                raise ValueError("Mixed policy revisions")
            verified += 1
        if "vision_ref" in row and not (root / "features" / (row["vision_ref"] + ".pt")).is_file():
            raise ValueError("Missing visual tensor")
    if expected:
        raise ValueError("Training traces missing")
    return dict(
        traces=len(paths),
        processor_hits=hits,
        verified_training_calls=verified,
        features=len(list((root / "features").glob("*.pt"))),
    )


def train(root):
    result = audit(root)
    starts = list(root.glob("startup-*.json"))
    if len(starts) == 1 and (root / "result.json").exists():
        start = int(starts[0].stem.split("-")[1])
        admission = min(load(p)["admitted_ns"] for p in root.glob("groups/*/rollouts.json"))
        result["startup_to_admission_s"] = (admission - start) / 1e9
        # Record on the original host before copying or re-exporting the journal.
        result["startup_to_result_s"] = ((root / "result.json").stat().st_mtime_ns - start) / 1e9
    intervals = defaultdict(list)
    for span in timeline(root)["traceEvents"]:
        if span["ph"] != "X" or span["args"].get("node", "").startswith("eval-"):
            continue
        intervals[span["name"]].append((span["ts"], span["ts"] + span["dur"]))
    # A group lease can span a wait for resources. Only count actual execution.
    work = merged(
        [p for k in ("vlm", "vla", "physics", "motion", "render", "cap", "transfer") for p in intervals[k]]
    )
    preparation = intervals["prepare"]
    simultaneous = [
        (max(a, c), min(b, d)) for a, b in work for c, d in merged(preparation) if max(a, c) < min(b, d)
    ]
    result["overlap_s"] = dict(
        train_rollout=overlap(intervals["train"], work) / 1e6,
        preparation_rollout=overlap(preparation, work) / 1e6,
        all_three=overlap(intervals["train"], simultaneous) / 1e6,
    )
    result["trace_bytes"] = sum(p.stat().st_size for p in (root / "policy-traces").rglob("*.pt"))
    result["cache"] = [load(p) for p in root.glob("decision-runs/*/cache.json")]
    result["after_first_s"] = result["seconds"] - result["versions"][0]["seconds"]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale", type=Path, required=True)
    parser.add_argument("--devices", type=int, nargs="+", required=True)
    parser.add_argument("--train", type=Path, nargs="+", required=True)
    parser.add_argument("--visual", action="store_true", help="Count vLLM processor hits using torch")
    args = parser.parse_args()
    runs = [train(p) for p in args.train]
    if len({r["initial"] for r in runs}) != 1:
        raise ValueError("Initial weights differ")
    sweep = scale(args.scale, args.devices)
    if args.visual:
        sweep["visual"] = visual(args.scale / "traces")
        for run, path in zip(runs, args.train, strict=True):
            run["visual"] = visual(path / "policy-traces")
    print(json.dumps(dict(scale=sweep, training=runs), indent=2))
