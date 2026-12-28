"""Compare projection, frozen-input gradients or FSDP scaling on a fixed captured group."""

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

    if not left or left.keys() != right.keys() or any(left[k].shape != right[k].shape for k in left):
        raise ValueError("Replay parameter sets differ")
    a, b = (torch.cat([row[key].float().flatten() for key in sorted(row)]) for row in (left, right))
    if not torch.isfinite(a).all() or not torch.isfinite(b).all() or min(a.norm(), b.norm()) <= 0:
        raise ValueError("Invalid or zero replay gradients or updates")
    return dict(
        cosine=float(torch.nn.functional.cosine_similarity(a.double(), b.double(), dim=0)),
        changed_elements=int((a != b).sum()),
        elements=a.numel(),
        relative_l2=float((a - b).norm() / a.norm().clamp_min(1e-25)),
        max_abs=float((a - b).abs().max()),
    )


def report(root, *, trials_in=None):
    from safetensors.torch import load_file

    trials = []
    gradients = {}
    deltas = {}
    files = (
        sorted(root.glob("*/result.json")) if trials_in is None else [p / "result.json" for p in trials_in]
    )
    for file in files:
        folder = file.parent
        data = read_json(file)
        (update,) = data["updates"]
        ranks = update["ranks"]
        rank = ranks[0]
        if update["context_loss"] != 0 or update["lag"] != 0:
            raise ValueError("Only exact, response-masked replay is comparable")
        mode = "selected" if rank["response_logits"] else "dense"
        if rank.get("removed_input_hooks"):
            mode = "frozen"
        if folder.name.endswith("ranks"):
            mode = f"{len(ranks)}ranks"
        elif len(ranks) > 1:
            mode += f"-{len(ranks)}ranks"
        if (
            len({r.get("removed_input_hooks", 0) for r in ranks}) != 1
            or folder.name in gradients
            or any(r["digest"] != rank["digest"] for r in ranks)
            or sum(r["tokens"] for r in ranks) != update["tokens"]
        ):
            raise ValueError("Ranks disagree on the trained tokens or policy identity")
        trials.append(
            dict(
                id=folder.name,
                mode=mode,
                seconds=max(r["seconds"] for r in ranks),
                peak_mib=max(r["peak_mib"] for r in ranks),
                input_tokens_by_rank=[r.get("input_tokens") for r in ranks],
                response_tokens_by_rank=[r["tokens"] for r in ranks],
                io_s=max(r["io_s"] for r in ranks),
                behavior_mae=rank["mae"],
                grad_norm=rank["grad"],
                parameter_sha256=rank["digest"],
                initial_sha256=update["policy"],
                prompt_tokens=update["masks"]["prompt_tokens"],
                trained_tokens=update["tokens"],
                group=update["group"],
                hooks_removed=rank.get("removed_input_hooks", 0),
                phases_by_rank=[r.get("phases", []) for r in ranks],
            )
        )
        gradients[folder.name] = load_file(folder / "gradients.safetensors")
        initial = load_file(Path(data["initial"]["adapter"]) / "adapter_model.safetensors")
        final = load_file(folder / "adapter" / "adapter_model.safetensors")
        if initial.keys() != final.keys():
            raise ValueError("Replay initial and final adapter keys differ")
        deltas[folder.name] = {k: final[k].float() - initial[k].float() for k in initial}
    if len({(r["initial_sha256"], r["group"], r["prompt_tokens"], r["trained_tokens"]) for r in trials}) != 1:
        raise ValueError("Inconsistent experiment inputs")
    comparisons = []
    for left, right in itertools.combinations(trials, 2):
        a, b = left["id"], right["id"]
        comparisons.append(
            dict(
                a=a,
                b=b,
                kind="-".join(sorted((left["mode"], right["mode"]))),
                gradients=compare(gradients[a], gradients[b]),
                update=compare(deltas[a], deltas[b]),
            )
        )
    stats = {}
    for mode in sorted(set(t["mode"] for t in trials)):
        records = [r for r in trials if r["mode"] == mode]
        stats[mode] = dict(
            n=len(records),
            median_s=median(r["seconds"] for r in records),
            median_peak_mib=median(r["peak_mib"] for r in records),
        )
    if "1ranks" in stats and all(name.removesuffix("ranks").isdecimal() for name in stats):
        for key, stat in stats.items():
            stat["speedup"] = stats["1ranks"]["median_s"] / stat["median_s"]
            stat["efficiency"] = stat["speedup"] / int(key.removesuffix("ranks"))
    return dict(stats=stats, trials=trials, comparisons=comparisons)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--group", type=int, required=True)
    p.add_argument("--pairs", type=int, default=3)
    p.add_argument("--gpu", type=int, required=True)
    p.add_argument(
        "--frozen-inputs",
        action="store_true",
        help="Keep response-only projection and alternate artificial input gradients on and off",
    )
    p.add_argument(
        "--extra-gpus",
        type=int,
        nargs="+",
        help="Compare one vs multiple FSDP ranks, both with response projection",
    )
    p.add_argument("--min-free-mib", type=int, default=52000)
    args = p.parse_args()
    if args.frozen_inputs and args.extra_gpus:
        p.error("Use separate comparisons for frozen inputs and FSDP scaling")
    if args.pairs < 1:
        p.error("Need at least one pair")
    group = args.run / "groups" / f"{args.group:04d}" / "rollouts.json"
    args.output.mkdir(parents=True)
    devices = [args.gpu, *(args.extra_gpus or [])]
    if min(devices) < 0 or len(devices) != len(set(devices)):
        p.error("Require distinct device indices")
    env = dict(os.environ, AREAL_SPMD_MODE="1")
    for index in range(args.pairs):
        for alternate in (bool(index % 2), not bool(index % 2)):
            selected = alternate or bool(args.extra_gpus) or args.frozen_inputs
            gpus = devices if alternate else devices[:1]
            env["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, gpus))
            free = min(
                map(
                    int,
                    subprocess.check_output(
                        [
                            "nvidia-smi",
                            "-i",
                            env["CUDA_VISIBLE_DEVICES"],
                            "--query-gpu=memory.free",
                            "--format=csv,noheader,nounits",
                        ],
                        text=True,
                    ).splitlines(),
                )
            )
            if free < args.min_free_mib:
                raise RuntimeError(f"Insufficient headroom ({free} MiB). Stopping before the next pair.")
            mode = f"{len(gpus)}ranks" if args.extra_gpus else ("selected" if selected else "dense")
            if args.frozen_inputs and alternate:
                mode = "frozen"
            label = f"{index:02d}-{mode}"
            command = [
                sys.executable,
                "-m",
                "torch.distributed.run",
                "--standalone",
                "--nproc-per-node",
                str(len(gpus)),
                "--module",
                "roboareal.trainer.scaling",
                "--source-run",
                str(args.run),
                "--output",
                str(args.output / label),
                "--steps",
                "1",
                "--collected-group",
                str(group),
                "--capture-gradients",
            ]
            command.append("--response-logits" if selected else "--no-response-logits")
            command.append("--frozen-inputs" if mode == "frozen" else "--no-frozen-inputs")
            print(label, flush=True)
            with (args.output / f"{label}.log").open("wb") as out:
                subprocess.run(command, env=env, stdout=out, stderr=subprocess.STDOUT, check=True)
        results = report(args.output)
        store_json(args.output / "comparison.json", results)
        print(json.dumps(results["stats"]), flush=True)


if __name__ == "__main__":
    main()
