"""Paired dense/response-only projection on a fixed group of external model calls."""

import argparse
import itertools
import json
from pathlib import Path
import os
from statistics import median
import subprocess
import sys

from roboareal.backends.journal import read_json
from roboareal.backends.publication import store_json


def compare(left, right):
    import torch

    if left.keys() != right.keys():
        raise ValueError("Replay parameter sets differ")
    a, b = (torch.cat([row[key].float().flatten() for key in sorted(row)]) for row in (left, right))
    return dict(cosine=float(torch.nn.functional.cosine_similarity(a, b, dim=0)),
                relative_l2=float((a-b).norm() / a.norm().clamp_min(1e-25)),
                max_abs=float((a-b).abs().max()))


def report(root):
    from safetensors.torch import load_file

    trials = []
    gradients = {}
    deltas = {}
    for file in sorted(root.glob("*/result.json")):
        folder = file.parent
        data = read_json(file)
        update, = data["updates"]
        rank, = update["ranks"]
        if update["context_loss"] != 0 or update["lag"] != 0:
            raise ValueError("Only exact, response-masked replay is comparable")
        mode = "selected" if rank["response_logits"] else "dense"
        trials.append(dict(id=folder.name, mode=mode, seconds=rank["seconds"], peak_mib=rank["peak_mib"],
                           behavior_mae=rank["mae"], grad_norm=rank["grad"], parameter_sha256=rank["digest"],
                           initial_sha256=update["policy"], prompt_tokens=update["masks"]["prompt_tokens"],
                           trained_tokens=update["tokens"], group=update["group"]))
        gradients[folder.name] = load_file(folder / "gradients.safetensors")
        initial = load_file(Path(data["initial"]["adapter"]) / "adapter_model.safetensors")
        final = load_file(folder / "adapter" / "adapter_model.safetensors")
        deltas[folder.name] = {k: final[k].float()-initial[k].float() for k in initial}
    if len({(r["initial_sha256"], r["group"], r["prompt_tokens"], r["trained_tokens"]) for r in trials}) != 1:
        raise ValueError("Inconsistent experiment inputs")
    comparisons = []
    for left, right in itertools.combinations(trials, 2):
        a, b = left["id"], right["id"]
        comparisons.append(dict(a=a, b=b, kind="-".join(sorted((left["mode"], right["mode"]))),
                                gradients=compare(gradients[a], gradients[b]), update=compare(deltas[a], deltas[b])))
    stats = {}
    for mode in ("dense", "selected"):
        records = [r for r in trials if r["mode"] == mode]
        stats[mode] = dict(n=len(records), median_s=median(r["seconds"] for r in records),
                           median_peak_mib=median(r["peak_mib"] for r in records))
    return dict(stats=stats, trials=trials, comparisons=comparisons)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--group", type=int, required=True)
    p.add_argument("--pairs", type=int, default=3)
    p.add_argument("--gpu", type=int, required=True)
    p.add_argument("--min-free-mib", type=int, default=52000)
    args = p.parse_args()
    if args.pairs < 1:
        p.error("Need at least one pair")
    group = args.run / "groups" / f"{args.group:04d}" / "rollouts.json"
    args.output.mkdir(parents=True)
    env = dict(os.environ, AREAL_SPMD_MODE="1", CUDA_VISIBLE_DEVICES=str(args.gpu))
    for index in range(args.pairs):
        for selected in (bool(index % 2), not bool(index % 2)):
            free = int(subprocess.check_output(["nvidia-smi", "-i", str(args.gpu),
                       "--query-gpu=memory.free", "--format=csv,noheader,nounits"], text=True))
            if free < args.min_free_mib:
                raise RuntimeError(f"Insufficient headroom ({free} MiB). Stopping before the next pair.")
            label = f"{index:02d}-" + ("selected" if selected else "dense")
            command = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node", "1",
                       "--module", "roboareal.trainer.scaling", "--source-run", str(args.run),
                       "--output", str(args.output / label), "--steps", "1", "--collected-group", str(group),
                       "--capture-gradients"]
            if selected:
                command.append("--response-logits")
            print(label, flush=True)
            with (args.output / f"{label}.log").open("wb") as out:
                subprocess.run(command, env=env, stdout=out, stderr=subprocess.STDOUT, check=True)
        results = report(args.output)
        store_json(args.output / "comparison.json", results)
        print(json.dumps(results["stats"]), flush=True)


if __name__ == "__main__":
    main()
