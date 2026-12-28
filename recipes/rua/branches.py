"""Mine decision checkpoints from training-only episodes and certify their continuations."""

import argparse
import asyncio
from collections import defaultdict
import json
from pathlib import Path
import time

from roboareal.allocation import Statistics
from roboareal.backends.publication import store_json
from roboareal.conformance import certify
from roboareal.states import StateStore, digest
from .benchmark import Script
from .runtime import Arena, PYTHON


def mine(run, limit, destination):
    # Group comparable prefixes by their original root and ordered tool choices.
    # Only consider nodes before the final tool call. Score by estimated chance
    # of getting different successes in a pair per second, with a Beta(1,1) prior.
    candidates, costs = {}, defaultdict(Statistics)
    for path in sorted(run.glob("groups/*/rollouts.json")):
        for row in json.loads(path.read_text())["episodes"]:
            for t, key in enumerate(row["decisions"][: len(row["actions"]) - 1]):
                family = (row["case"], tuple(row["actions"][: t + 1]))
                candidates.setdefault(family, (row, key, t))
                costs[family].add([row["reward"]], [row["task_success"]], row["seconds"])

    def score(k):
        h = costs[k]
        p = (h.successes + 1) / (h.samples + 2)
        return 2 * p * (1 - p) * h.samples / max(h.seconds, 0.001)

    selected = {}
    for k in sorted(candidates, key=score, reverse=True)[:limit]:
        row, label, t = candidates[k]
        origin = row["case"]
        roots = [
            p.parent
            for p in run.glob("decision-runs/*/train-bank.json")
            if json.loads(p.read_text()).get(origin) == row["state_key"]
        ]
        key = label.split("/")[-1]
        root = next(root for root in roots if (root / "states" / (key + ".json")).exists())
        source = StateStore(root / "states")
        for step in reversed(range(t + 1)):
            frame = source.load(key)
            if (
                not source.allowed(key)
                or frame["tools"]["last_command"] != row["actions"][step]
                or len(frame["tools"]["commands"]) != step + 1
            ):
                raise ValueError("Untrusted or inconsistent decision prefix")
            destination.ingest(key, source.export(key))
            key = frame["parent"]
        if key != row["state_key"] or not source.allowed(key):
            raise ValueError("Branch outside the training bank")
        destination.ingest(key, source.export(key))
        selected[label] = dict(root=origin, prefix=list(k[1]), score=score(k), observations=costs[k].samples)
    if not selected:
        raise ValueError("No captured, nonterminal training decisions")
    return selected


def attach(arena, manifest, sha):
    data = json.loads(manifest.read_text())
    if digest(data) != sha:
        raise ValueError("Changed decision bank")
    source = StateStore(manifest.parent / "states")
    for label in data["eligible"]:
        root = data["selected"][label]["root"]
        if root not in arena.indices or root.split("/")[:2] != label.split("/")[:2]:
            raise ValueError("Unexpected task or holdout seed")
        key = label.split("/")[-1]
        frame = source.load(key)
        if frame["contract"] != arena.store.load(arena.indices[root])["contract"] or not source.allowed(key):
            raise ValueError("Incompatible branch")
        arena.store.ingest(key, source.export(key))
        arena.indices[label] = key


async def experiment(args):
    args.pose = args.pose_controller
    async with Arena(args.output, args) as arena:
        selected = mine(args.run, args.limit, arena.store)
        arena.indices.update({k: k.split("/")[-1] for k in selected})
        reports, timings = {}, {}
        for mode in ("warm", "replay", "fork", "cross"):
            begin = time.monotonic()
            reports[mode] = []
            for i, label in enumerate(selected):
                for seed in range(4 if mode != "warm" else 1):
                    row = await arena.branch(
                        label,
                        f"{mode}-{i}-{seed}",
                        seed,
                        Script(),
                        horizon=1,
                        fork=mode != "replay",
                        required=int(mode == "cross"),
                    )
                    row["script_id"] = seed % 2
                    reports[mode].append(row)
            await arena.graph.drain()
            timings[mode] = time.monotonic() - begin
            store_json(args.output / (mode + ".json"), reports[mode])
        reports.pop("warm")
        evidence = certify(reports)
        data = dict(
            selected=selected,
            seconds=timings,
            evidence=evidence,
            eligible=[k for k, v in evidence.items() if v["eligible"]],
            successes={k: sum(row["task_success"] for row in rows) for k, rows in reports.items()},
            devices={k: sorted({r["pci"] for r in rows}) for k, rows in reports.items()},
        )
        store_json(args.output / "bank.json", data)
        print("Certified", len(data["eligible"]), "/", len(selected), timings, digest(data))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--render-gpus", type=int, nargs=2, required=True)
    p.add_argument("--limit", type=int, default=8)
    p.add_argument("--pose-controller", action="store_true")
    p.add_argument("--maniskill-python", default=PYTHON)
    p.set_defaults(worker_root=None, worker_host=None, episode_timeout=180, physics="cpu")
    args = p.parse_args()
    if args.limit < 1 or args.output.exists():
        p.error("Need positive capacity and a new output directory")
    asyncio.run(experiment(args))
