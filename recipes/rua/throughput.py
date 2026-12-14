"""Matched multi-replica VLM runs. Fixed actions budget, no learning decisions."""

import argparse
import asyncio
from contextlib import ExitStack
from copy import copy
import json
import math
from pathlib import Path
import subprocess
import time

from roboareal.backends.publication import store_json, adapter_digest
from roboareal.inference.launch import serve_policy
from roboareal.inference.router import ReplicaPool
from .learning import VisionPolicy
from .runtime import Arena


def quantile(data, q):
    return sorted(data)[math.ceil(len(data) * q) - 1]


async def experiment(args, binding, ports, traces):
    args.nodes = [
        dict(
            host=None,
            root=None,
            python=args.maniskill_python,
            gpu=args.render_gpus[i % len(args.render_gpus)],
        )
        for i in range(args.workers)
    ]
    args.sim_retries = 1
    args.physics = "cpu"
    args.binary = True
    args.dedup = True
    args.visual_cache = 0
    trials = []
    async with Arena(args.output, args) as arena:
        bank = await arena.build([17, 18])
        labels = list(bank)

        async def execute(level, replicas, count, warm=False):
            pool = args.router = ReplicaPool(ports[:replicas])
            for port in pool.services:
                pool.admit(port, binding["alias"], binding["weight_sha256"])
            policy = VisionPolicy(args, traces, binding, evaluation=True)
            gate = asyncio.Semaphore(level)
            tag = "warm" if warm else f"trial-{len(trials)}"

            async def job(i):
                async with gate:
                    return await arena.branch(
                        labels[(i // 4) % len(labels)],
                        f"{tag}-{i}",
                        100 + i,
                        policy,
                        required=i if warm else None,
                    )

            start_ns = time.time_ns()
            offset = len(arena.graph.events)
            start = time.monotonic()
            rows = await asyncio.gather(*(job(i) for i in range(count)))
            await arena.graph.drain()
            wall = time.monotonic() - start
            times = [r["seconds"] for r in rows]
            vlm = [e["service_s"] for e in arena.graph.events[offset:] if e["kind"] == "vlm"]
            info = dict(
                concurrency=level,
                replicas=replicas,
                calls=len(vlm),
                episodes=count,
                seconds=wall,
                start_ns=start_ns,
                end_ns=time.time_ns(),
                episodes_s=count / wall,
                requests_s=len(vlm) / wall,
                p50=quantile(times, 0.5),
                p95=quantile(times, 0.95),
                p99=quantile(times, 0.99),
                vlm_p95=quantile(vlm, 0.95),
                routing=pool.services,
                successes=sum(r["task_success"] for r in rows),
                outcomes=[(r["case"], r["task_success"], r["actions"]) for r in rows],
            )
            if not warm:
                trials.append(info)
                store_json(args.output / "trials.json", trials)
            print(tag, level, replicas, round(count / wall, 2), round(info["p95"], 3), flush=True)

        await execute(args.workers, len(ports), args.workers, True)
        plan = [(level, replicas) for level in args.levels for replicas in range(1, len(ports) + 1)]
        for r in range(args.repeat):
            for level, replicas in plan if r % 2 == 0 else reversed(plan):
                await execute(level, replicas, args.episodes)
        # Verify the same restored visual branch survives a process death.
        policy = VisionPolicy(args, traces, binding, evaluation=True)
        ref = await arena.branch(labels[0], "before", 381, policy, required=0)
        await arena.graph.drain()
        slot = arena.fleet.workers[0]
        slot.worker.process.kill()
        await slot.worker.process.wait()
        t = time.monotonic()
        recovered = await arena.branch(labels[0], "after", 381, policy, required=0)
        await arena.graph.drain()
        fields = ("actions", "task_success", "elapsed", "image_digests", "state_key")
        checks = {k: ref[k] == recovered[k] for k in fields}
        store_json(
            args.output / "failover.json",
            dict(
                seconds=time.monotonic() - t,
                checks=checks,
                events=slot.events,
                different_pid=ref["pid"] != recovered["pid"],
            ),
        )
        if not all(checks.values()) or ref["pid"] == recovered["pid"]:
            raise RuntimeError("Failover changed the visual continuation")
        store_json(
            args.output / "traffic.json",
            dict(
                sent=sum(w.worker.sent for w in arena.fleet.workers),
                received=sum(w.worker.received for w in arena.fleet.workers),
            ),
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--policy-gpus", nargs="+", type=int, required=True)
    p.add_argument("--render-gpus", nargs="+", type=int, required=True)
    p.add_argument("--levels", nargs="+", type=int, default=[1, 4, 8, 16])
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--episodes", type=int, default=32)
    p.add_argument("--repeat", type=int, default=2)
    p.add_argument("--port", type=int, default=29810)
    p.add_argument("--memory-fraction", type=float, default=0.34)
    args = p.parse_args()
    if len(args.policy_gpus) != len(set(args.policy_gpus)):
        p.error("Expected distinct policy GPUs")
    if min(args.workers, args.repeat, args.episodes, *args.levels) < 1 or max(args.levels) > args.workers:
        p.error("Invalid concurrency")
    args.output.mkdir(parents=True)
    entry = json.loads((args.run / "run.json").read_text())
    binding = entry["initial"]
    if adapter_digest(Path(binding["adapter"])) != binding["weight_sha256"]:
        raise ValueError("Initial weights changed")
    args.model = entry["configuration"]["model"]
    args.maniskill_python = entry["configuration"]["maniskill_python"]
    args.startup_timeout = 420
    args.max_lag = 1
    args.processor_cache = 1
    args.max_sequences = args.workers
    args.max_model_len = 2048
    args.episode_timeout = 150
    ports = []
    traces = args.output / "traces"
    traces.mkdir()
    with ExitStack() as stack:
        for i, gpu in enumerate(args.policy_gpus):
            # Wait for free memory before allocating this test replica on a shared host.
            deadline = time.monotonic() + args.startup_timeout
            while True:
                query = subprocess.check_output(
                    [
                        "nvidia-smi",
                        "-i",
                        str(gpu),
                        "--query-gpu=memory.free,memory.total",
                        "--format=csv,noheader,nounits",
                    ],
                    text=True,
                )
                free, total = map(int, query.split(","))
                if free > args.memory_fraction * total + 11500:
                    break
                if time.monotonic() > deadline:
                    raise TimeoutError(f"Insufficient free GPU memory on device {gpu}")
                time.sleep(4)
            cfg = copy(args)
            cfg.port += i
            ports.append(cfg.port)
            cfg.policy_gpu = gpu
            folder = args.output / f"service-{gpu}"
            folder.mkdir()
            stack.enter_context(serve_policy(cfg, folder, traces, args.run / "registry", binding))
        stream = stack.enter_context((args.output / "gpu.csv").open("w"))
        devices = sorted(set(args.policy_gpus + args.render_gpus))
        metrics = subprocess.Popen(
            [
                "nvidia-smi",
                "-i",
                ",".join(map(str, devices)),
                "--query-gpu=timestamp,index,utilization.gpu,memory.used",
                "--format=csv,noheader,nounits",
                "-lms",
                "500",
            ],
            stdout=stream,
        )
        stack.callback(metrics.wait)
        stack.callback(metrics.terminate)
        asyncio.run(experiment(args, binding, ports, traces))


if __name__ == "__main__":
    main()
