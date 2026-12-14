"""Compare admission stalls and replay equivalence using physical run receipts."""

import argparse
import json
from pathlib import Path

from .systems_report import train, visual


def read(path):
    return json.loads(path.read_text())


def pipeline(path):
    stats = train(path)
    runs = list(path.glob("decision-runs/*"))
    if len(runs) != 1 or not stats["complete"]:
        raise ValueError("Use a completed, uninterrupted run")
    bank = runs[0]
    frames = {tuple(e["key"]): e for e in read(bank / "preparation.json")}
    groups = []
    for file in sorted(path.glob("groups/*/rollouts.json")):
        r = read(file)
        cases = {row["case"] for row in r["episodes"]}
        if len(cases) != 1:
            raise ValueError("A group contains unrelated cases")
        case = cases.pop()
        task, seed, _ = case.split("/")
        done = frames[task, int(seed)]["end_ns"]
        delay = (done - r["admitted_ns"]) / 1e6
        groups.append(dict(group=r["group"], case=case, ready=delay <= 0, admission_delay_ms=max(delay, 0)))
    warm = groups[read(path / "run.json")["configuration"]["max_lag"] + 1 :]
    result = dict(
        run=path.name,
        groups=groups,
        warm_groups=len(warm),
        warm_ready=sum(g["ready"] for g in warm),
        warm_delay_ms=sum(g["admission_delay_ms"] for g in warm),
        prepared=len(frames),
        visual=visual(path / "policy-traces"),
    )
    result["training_groups"] = [r["group"] for r in read(path / "result.json")["updates"]]
    for k in (
        "initial",
        "seconds",
        "committed_steps",
        "episodes",
        "model_calls",
        "context_tokens_in_loss",
        "trained_tokens",
        "overlap_s",
        "accuracy",
        "gpu",
        "routing",
    ):
        result[k] = stats[k]
    if (bank / "recheck.json").exists():
        result["recheck"] = read(bank / "recheck.json")
    return result


def compare(paths, initial):
    import torch
    from safetensors.torch import load_file

    results = []
    pairs = []

    def tensors(folder):
        return load_file(folder / "adapter_model.safetensors")

    for path in paths:
        row = read(path / "result.json")
        row["run"] = path.name
        results.append(row)
        pairs.append([(s["group"], s["policy"], s["tokens"]) for s in row["updates"]])
    if pairs[0] != pairs[1] or results[0]["initial"] != results[1]["initial"]:
        raise ValueError("Unmatched replay")
    a, b = [tensors(p / "adapter") for p in paths]
    if set(a) != set(b):
        raise ValueError("Adapter key mismatch")

    def flatten(data):
        return torch.cat([data[k].float().flatten() for k in sorted(a)])

    aa, bb = flatten(a), flatten(b)
    base = flatten(tensors(initial))
    update_a, update_b = aa - base, bb - base
    return dict(
        runs=results,
        delta_cosine=torch.nn.functional.cosine_similarity(update_a, update_b, dim=0).item(),
        relative_delta_l2=((aa - bb).norm() / update_a.norm()).item(),
        weight_l2_difference=(aa - bb).norm().item(),
        max_abs_weight_difference=(aa - bb).abs().max().item(),
    )


def audit_live(root):
    live = read(root / "result.json")
    if live["canary"]["digest"] != live["updates"][-1]["ranks"][0]["digest"]:
        raise ValueError("Final model was not served")
    live["run"] = root.name
    live["visual"] = visual(root / "policy-traces")
    known = {live["updates"][0]["revision"] - 1: live["initial"]}
    for step in live["updates"]:
        rank_digests = {r["digest"] for r in step["ranks"]}
        g = read(root / "groups" / f"{step['group']:04d}" / "rollouts.json")
        version = step["revision"] - 1 - step["lag"]
        if (
            len(rank_digests) != 1
            or set(v["rank"] for v in step["ranks"]) != set(range(live["world"]))
            or sum(v["tokens"] for v in step["ranks"]) != step["tokens"]
            or g["policy"]["weight_sha256"] != step["policy"]
            or step["context_loss"] != 0
            or step["lag"] not in (0, 1)
            or g["policy"]["revision"] != version
            or known[version] != step["policy"]
            or step["publication"]["revision"] != step["revision"]
        ):
            raise ValueError("Invalid online checkpoint chain")
        known[step["revision"]] = rank_digests.pop()
    last = read(root / "groups" / f"{live['canary']['group']:04d}" / "rollouts.json")
    if (
        last["policy"]["weight_sha256"] != live["canary"]["digest"]
        or last["policy"]["revision"] != live["updates"][-1]["revision"]
        or not live["canary"]["calls"]
    ):
        raise ValueError("Missing or stale final rollout")
    return live


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pipeline", type=Path, nargs=2, required=True)
    p.add_argument("--pair", type=Path, nargs=2, action="append", required=True)
    p.add_argument("--live", type=Path, required=True, nargs="+")
    p.add_argument("--source-run", type=Path, required=True)
    args = p.parse_args()
    a, b = map(pipeline, args.pipeline)
    if a["initial"] != b["initial"] or any(
        (x["group"], x["case"]) != (y["group"], y["case"])
        for x, y in zip(a["groups"], b["groups"], strict=True)
    ):
        raise ValueError("Mismatched physical workloads")
    online = [audit_live(path) for path in args.live]
    initial = read(args.source_run / "run.json")["initial"]
    pairs = [compare(x, Path(initial["adapter"])) for x in args.pair]
    if any(initial["weight_sha256"] != p["runs"][0]["initial"] for p in pairs):
        raise ValueError("Different initial weights")
    print(json.dumps(dict(pipeline=[a, b], pairs=pairs, online=online), indent=2))
