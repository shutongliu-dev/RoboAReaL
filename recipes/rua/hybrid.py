"""Controlled interleaving test. Fixed routes exercise native VLA and Cartesian tools."""

import argparse
import asyncio
import json
from pathlib import Path
import time

from roboareal.execution import profile
from .runtime import Arena, PYTHON


class Route:
    resource = "cap"
    state_only = True

    async def __call__(self, identity, seed, turn, observation, context):
        return ("D" if seed % 2 == 0 else "C"), None


async def run(args):
    args.pose = True
    args.physics = "cpu"
    root = args.output
    root.mkdir(parents=True)
    async with Arena(root, args) as arena:
        await arena.connect_pi05(
            python=args.vla_python, gpu=args.vla_gpu, source=args.source, checkpoint=args.checkpoint
        )
        await arena.build([17, 18])
        # A learned chunk and a Cartesian tool both execute, with opposite orders.
        # Keep the native pose controller for all branches including scripted tools.
        states = ["PushCube-v1/17/hover", "PullCube-v1/18/hover"]
        reports = {}
        if args.repeats < 1:
            raise ValueError("Need a positive repetition count")
        trials = [("warm", "warm")]
        for j in range(args.repeats):
            order = ("serial", "parallel") if j % 2 == 0 else ("parallel", "serial")
            trials.extend((mode, mode if j == 0 else f"{mode}-{j}") for mode in order)
        for mode, name in trials:
            tag = name + "-branch"
            offset, start = len(arena.graph.events), time.monotonic()

            async def sample(i):
                return await arena.branch(states[i], tag + str(i), 42 + i, Route(), capture=True, required=i)

            rows = (
                await asyncio.gather(*(sample(i) for i in range(2)))
                if mode == "parallel"
                else [await sample(i) for i in range(2)]
            )
            await arena.graph.drain()
            dt = time.monotonic() - start
            events = arena.graph.events[offset:]
            reports[name] = dict(seconds=dt, stages=profile(events, dt, arena.capacity), episodes=rows)
            print(name, dt, [row["actions"] for row in rows], flush=True)
        # Restore a snapshot after a learned action on the other GPU and verify that its
        # next command and physical outcome agree, without executing the prefix again.
        source = rows[0]
        dest = await arena.branch(source["decisions"][0], "cross-gpu", 43, Route(), horizon=1, required=1)
        if dest["actions"] != source["actions"][1:] or dest["context"] != source["context"]:
            raise RuntimeError("State transfer changed the next decision")
        reports["restored"] = dict(
            pci=[source["pci"], dest["pci"]],
            error=dest["restore_error"],
            outcome_match=dest["task_success"] == source["task_success"],
            elapsed_match=dest["elapsed"] == source["elapsed"],
        )
        from statistics import median

        reports["median_s"] = {
            mode: median(reports[name]["seconds"] for m, name in trials if mode == m)
            for mode in ("serial", "parallel")
        }
        reports["transport"] = dict(
            binary=args.binary,
            shared_rgb=args.shared_rgb,
            sim_rx_bytes=sum(w.received for w in arena.fleet.workers),
            actor_tx_bytes=arena.vla.sent,
        )
        (root / "summary.json").write_text(json.dumps(reports, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--binary", action="store_true")
    p.add_argument("--shared-rgb", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--render-gpus", type=int, nargs=2, required=True)
    p.add_argument("--vla-gpu", type=int, required=True)
    p.add_argument("--vla-python", required=True)
    p.add_argument("--source", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--maniskill-python", default=PYTHON)
    p.set_defaults(worker_root=None, worker_host=None, episode_timeout=180)
    asyncio.run(run(p.parse_args()))
