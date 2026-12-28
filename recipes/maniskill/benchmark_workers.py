"""Benchmark the actual ManiSkill simulator transport without a policy model."""

import argparse
import asyncio
import json
import socket
import sys
import time
from pathlib import Path

from roboareal.backends.worker import SimulatorWorker

from .groups import simulator_command


async def measure(args, slots):
    gpus = asyncio.Queue()
    for gpu in args.render_gpus[:slots]:
        gpus.put_nowait(gpu)

    async def rollout(index):
        gpu = await gpus.get()
        try:
            async with SimulatorWorker(
                simulator_command(args, gpu, 17 + index),
                args.output / f"slots-{slots}-episode-{index}.log",
                90,
            ) as worker:
                state = await worker.exchange({"action": "observe"})
                if not state["image"]:
                    raise ValueError("Simulator did not return RGB")
                for action in ("down", "forward", "left", "hold"):
                    state = await worker.exchange({"action": action})
                    if state["terminated"]:
                        break
                return {
                    "seed": 17 + index,
                    "host": state["host"],
                    "reward": state["reward"],
                    "success": state["success"],
                }
        finally:
            gpus.put_nowait(gpu)

    started = time.monotonic()
    episodes = await asyncio.gather(*(rollout(index) for index in range(args.episodes)))
    wall = time.monotonic() - started
    return {
        "slots": slots,
        "seconds": wall,
        "episodes_per_hour": len(episodes) * 3600 / wall,
        "episodes": episodes,
    }


async def run(args):
    result = [await measure(args, slots) for slots in args.slots]
    for report in result[1:]:
        for left, right in zip(result[0]["episodes"], report["episodes"], strict=True):
            if left["success"] != right["success"] or abs(left["reward"] - right["reward"]) > 1e-4:
                raise ValueError(f"A concurrency change altered simulator outcomes for seed {left['seed']}")
    return {"controller_host": socket.gethostname(), "runs": result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--maniskill-python", default=sys.executable)
    parser.add_argument("--worker-host")
    parser.add_argument("--worker-root")
    parser.add_argument("--render-gpus", nargs="+", type=int, required=True)
    parser.add_argument("--slots", nargs="+", type=int, default=(1, 2, 4))
    parser.add_argument("--episodes", type=int, default=8)
    args = parser.parse_args()
    if (
        not 0 < min(args.slots) <= max(args.slots) <= len(args.render_gpus)
        or args.episodes < 1
        or len(set(args.render_gpus)) != len(args.render_gpus)
        or bool(args.worker_host) != bool(args.worker_root)
    ):
        parser.error("Provide distinct GPU slots and both SSH worker parameters when using a remote host")
    args.output.mkdir(parents=True)
    result = asyncio.run(run(args))
    (args.output / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
