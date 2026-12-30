"""Matched-script experiments on persistent ManiSkill workers."""

import argparse
import asyncio
import json
from pathlib import Path
import time

from roboareal.execution import profile
from roboareal.conformance import certify, enforce
from roboareal.states import StateStore
from .runtime import Arena, PYTHON


class Script:
    resource = "cap"

    def __init__(self, *, state_only=True):
        self.state_only = state_only

    async def __call__(self, identity, seed, turn, obs, context):
        if context[-1]["tool"] == "hover":
            return "C", None
        return ("A" if seed % 2 == 0 else "B"), None


async def run(args):
    root = args.output
    begin = time.monotonic()
    async with Arena(root, args) as arena:
        # The visual benchmark certifies restored images as well as actions.
        policy = Script(state_only=arena.headless)
        states = await arena.build(list(range(17, 17 + args.seeds)))
        setup = time.monotonic() - begin
        other = StateStore(root / "replica")
        for key in states.values():
            other.ingest(key, arena.store.export(key))
        # Force an actual remote restore from a new checkpoint store.
        arena.store = other
        warmup = time.monotonic()
        if args.warmup:
            # Initialize every task, simulator and renderer on each worker before timing.
            fixtures = {s.split("/")[0]: s for s in states}
            for task, state in fixtures.items():
                await asyncio.gather(
                    *(
                        arena.branch(state, f"warm-{task}-{i}", 1, policy, required=i)
                        for i in range(len(arena.nodes))
                    )
                )
                await arena.graph.drain()
        warmup_s = time.monotonic() - warmup if args.warmup else 0.0
        jobs = [(s, j) for s in states for j in range(args.branches)]
        reports = []
        samples = {}
        modes = [
            ("replay", False, 1, False),
            ("fork", True, 1, False),
            ("fifo", True, len(arena.nodes), False),
            ("dag", True, len(arena.nodes), True),
        ]
        for name, fork, concurrency, adaptive in reversed(modes) if args.reverse else modes:
            graph = arena.graph
            graph.adaptive = adaptive
            gate = asyncio.Semaphore(concurrency)

            async def execute(i, s, j):
                async with gate:
                    return await arena.branch(s, f"{name}-{i}", j, policy, fork=fork)

            offset = len(graph.events)
            start = time.monotonic()
            rows = await asyncio.gather(*(execute(i, *job) for i, job in enumerate(jobs)))
            await graph.drain()
            end = time.monotonic()
            seconds = end - start
            groups = [rows[i : i + args.branches] for i in range(0, len(rows), args.branches)]
            valid = sum(len(set(r["reward"] for r in group)) > 1 for group in groups)
            for row, (_, branch) in zip(rows, jobs, strict=True):
                row["script_id"] = branch % 2
            samples[name] = rows
            report = dict(
                mode=name,
                concurrency=concurrency,
                start=start,
                end=end,
                seconds=seconds,
                branches=len(rows),
                valid=valid,
                successes=sum(r["task_success"] for r in rows),
                episodes_hour=3600 * len(rows) / seconds,
                valid_hour=3600 * valid / seconds,
                devices=sorted(set(r["pci"] for r in rows if r["pci"])),
                max_restore_error=max(r["restore_error"] or 0 for r in rows),
                profile=profile(graph.events[offset:], seconds, arena.capacity),
            )
            reports.append(report)
            (root / (name + ".json")).write_text(json.dumps(rows))
            print(name, seconds, valid, flush=True)
        reference = samples["replay"]
        serial = next(r["seconds"] for r in reports if r["mode"] == "fork")
        for r in reports:
            rows = samples[r["mode"]]
            r.update(
                outcome_mismatch=sum(x["task_success"] != y["task_success"] for x, y in zip(reference, rows)),
                max_tcp_delta=max(
                    max(abs(a - b) for a, b in zip(x["tools"]["tcp"], y["tools"]["tcp"]))
                    for x, y in zip(reference, rows)
                ),
            )
            if r["mode"] in ("fifo", "dag"):
                r["scaling_efficiency"] = serial / (r["concurrency"] * r["seconds"])
        # Force the same intermediate decision onto every device with the same actions.
        migrated = []
        for state in list(states)[:2]:
            copies = await asyncio.gather(
                *(
                    arena.branch(state, f"migrate-{len(migrated)}-{i}", 1, policy, required=i)
                    for i in range(len(arena.nodes))
                )
            )
            await arena.graph.drain()
            migrated.append(copies)
        (root / "migration.json").write_text(json.dumps(migrated, indent=2))
        evidence = certify({"replay": reference, **samples})
        blocked = enforce(arena.store, states, evidence)
        (root / "certification.json").write_text(
            json.dumps(
                dict(
                    physics=args.physics,
                    observation="tcp_only" if args.cpu_workers else "rgb",
                    states=evidence,
                ),
                indent=2,
            )
        )
        summary = dict(
            setup_s=setup,
            warmup_s=warmup_s,
            states=len(states),
            experiment="scripted_cpu_only" if args.cpu_workers else "scripted_gpu_render",
            physics=args.physics,
            clock_origin=time.time() - time.monotonic(),
            runs=reports,
            blocked=blocked,
            migration_devices=[r["pci"] for r in migrated[0] if r["pci"]],
            migration_pids=[r["pid"] for r in migrated[0]],
            migration_hosts=[r["host"] for r in migrated[0]],
            migration_matches=all(
                all(
                    r["task_success"] == copies[0]["task_success"] and r["context"] == copies[0]["context"]
                    for r in copies
                )
                for copies in migrated
            ),
        )
        (root / "summary.json").write_text(json.dumps(summary, indent=2))
        if blocked or not summary["migration_matches"]:
            raise RuntimeError("Fork or migration changed task outcome")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    placement = parser.add_mutually_exclusive_group(required=True)
    placement.add_argument(
        "--cpu-workers", type=int, help="Local state-only workers without CUDA or rendering"
    )
    placement.add_argument("--render-gpus", nargs="+", type=int)
    placement.add_argument("--nodes", type=Path, help="JSON array of {host,root,python,gpu} placements")
    parser.add_argument("--maniskill-python", default=PYTHON)
    parser.add_argument("--physics", choices=["cuda", "cpu"], default=None)
    parser.add_argument("--worker-root")
    parser.add_argument("--worker-host")
    parser.add_argument("--episode-timeout", type=int, default=120)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--branches", type=int, default=4)
    parser.add_argument("--reverse", action="store_true", help="Run scheduling modes in reverse order")
    parser.add_argument(
        "--warmup", action="store_true", help="Prime every worker for each task before timing"
    )
    args = parser.parse_args()
    if args.cpu_workers is not None:
        if args.cpu_workers < 1 or args.physics == "cuda" or args.worker_host or args.worker_root:
            parser.error("Use positive local CPU worker count with CPU physics")
        args.physics = "cpu"
        args.nodes = [dict(gpu=None) for _ in range(args.cpu_workers)]
    elif args.nodes:
        args.nodes = json.loads(args.nodes.read_text())
    args.physics = args.physics or "cuda"
    if args.seeds < 1 or args.branches < 2:
        parser.error("Provide at least one seed and two branches")
    args.output.mkdir(parents=True)
    asyncio.run(run(args))
