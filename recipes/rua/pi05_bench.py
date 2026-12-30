"""Compare public per-example OpenPI inference, batched inference, and RGB transport.

Use the same live camera frames and random streams for all modes. Report any
action drift separately from transport bytes and latency.
"""

import argparse
import base64
from contextlib import ExitStack
from pathlib import Path
import tempfile
import time

from roboareal.backends.publication import store_json
from roboareal.metrics import percentiles
from .env_adapter import ManiSkillWorkerAdapter
from .pi05_service import connect


def main():
    import numpy as np

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--sim", required=True)
    parser.add_argument("--python", required=True, help="OpenPI interpreter")
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--width", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--scratch", type=Path)
    args = parser.parse_args()
    if not 1 <= args.width <= 16 or args.repeats < 1:
        parser.error("Require 1..16 scenes and at least one repeat")
    args.output.mkdir(parents=True)
    root = Path(__file__).resolve().parents[2]
    with ExitStack() as stack:
        directory = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=args.scratch)))
        service = connect(
            args.python, args.gpu, args.source, args.checkpoint, directory, args.output / "pi05.log"
        )
        stack.callback(service.close)
        if service.exchange(dict(op="ping")).get("backend") != "gpu":
            raise ValueError("The native OpenPI backend did not initialize a GPU")
        print("OpenPI ready", flush=True)
        scenes = []
        for i in range(args.width):
            sim = ManiSkillWorkerAdapter(
                python=args.sim,
                root=root,
                gpu=args.gpu,
                pose=True,
                defer_render=True,
                rgb_dir=directory,
                slot=i,
                log_path=args.output / f"sim-{i}.log",
                binary=True,
            )
            stack.callback(sim.close)
            sim.reset(50 + i, {"task": ("PushCube-v1", "PullCube-v1")[i % 2]})
            scenes.append(sim)
        fixtures = [scene.native_observation() for scene in scenes]
        modes = ("single", "batch", "inline")
        records = []
        for iteration in range(-1, args.repeats):
            order = list(range(args.width))
            if iteration % 2:
                order.reverse()
            results, timings = {}, {}
            for mode in modes if iteration % 2 else reversed(modes):
                before = service.worker.sent
                started = time.perf_counter_ns()
                items = []
                for i in order:
                    obs = fixtures[i].copy()
                    if mode == "inline":
                        raw = (directory / str(obs.pop("rgb_slot"))).read_bytes()
                        obs.pop("rgb_hash")
                        obs["base"] = base64.b64encode(raw).decode()
                    items.append(dict(seed=721 + i + iteration * args.width, observation=obs))
                if mode == "single":
                    replies = [service.exchange(dict(op="infer", **item)) for item in items]
                else:
                    replies = service.exchange(dict(op="batch", items=items))["chunks"]
                elapsed = (time.perf_counter_ns() - started) / 1e6
                results[mode] = np.asarray([reply["actions"] for reply in replies])
                timings[mode] = dict(ms=elapsed, sent=service.worker.sent - before)
            if not np.array_equal(results["batch"], results["inline"]):
                raise ValueError("Transport changed actions")
            diff = np.abs(results["batch"] - results["single"])
            records.append(
                dict(
                    iteration=iteration,
                    samples=timings,
                    max_abs=float(diff.max()),
                    mae=float(diff.mean()),
                    gripper_sign_changes=int(
                        np.count_nonzero(
                            np.sign(results["batch"][..., -1]) != np.sign(results["single"][..., -1])
                        )
                    ),
                )
            )
            print(
                iteration, {k: round(v["ms"], 1) for k, v in timings.items()}, float(diff.max()), flush=True
            )
        warm = records[1:]
        summary = {
            mode: dict(
                ms=percentiles(r["samples"][mode]["ms"] for r in warm),
                bytes_per_batch=warm[0]["samples"][mode]["sent"],
                chunks_s=1000 * args.width * len(warm) / sum(r["samples"][mode]["ms"] for r in warm),
            )
            for mode in modes
        }
        report = dict(
            width=args.width,
            repeats=args.repeats,
            warm=summary,
            trials=records,
            max_abs=max(r["max_abs"] for r in warm),
            mae=sum(r["mae"] for r in warm) / len(warm),
            gripper_sign_changes=sum(r["gripper_sign_changes"] for r in warm),
            pixel_hashes=[obs["rgb_hash"] for obs in fixtures],
        )
        store_json(args.output / "report.json", report)


if __name__ == "__main__":
    main()
