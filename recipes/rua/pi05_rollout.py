"""Closed-loop ManiSkill test of scheduled OpenPI batching and physical drift."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time

from roboareal.backends.publication import store_json
from roboareal.metrics import device_samples, percentiles, utilization
from roboareal.resource_plane import ResourceGateway
from roboareal.states import digest
from .env_adapter import ManiSkillWorkerAdapter
from .pi05_service import replicas


def episode(env, service, seed, task):
    started = time.monotonic()
    obs = env.reset(seed, {"task": task})
    initial = env.native_observation()
    sid = f"{task}/{seed}"
    marks = []
    for i in range(5):
        before = time.monotonic()
        cmd = service(dict(seed=seed * 100 + i, observation=env.native_observation()), session_id=sid)
        dispatch = time.monotonic()
        obs = env.step(cmd)
        end = time.monotonic()
        marks.append(
            dict(
                vla_ms=(dispatch - before) * 1000,
                env_ms=(end - dispatch) * 1000,
                command=digest(cmd),
                rgb=env.native_observation()["rgb_hash"],
            )
        )
        if obs["terminated"]:
            break
    if not obs["terminated"]:
        raise RuntimeError("Episode exceeded the worker's 50-control budget")
    return dict(
        task=task,
        seed=seed,
        initial=initial["rgb_hash"],
        start_qpos=initial["qpos"],
        success=obs["success"],
        steps=obs["step"],
        seconds=time.monotonic() - started,
        trace=marks,
    )


def run(args, owner):
    options = dict(
        python=args.python,
        source=args.source,
        checkpoint=args.checkpoint,
        gpus=args.gpus,
        max_batch=args.width,
        scratch=args.scratch,
        fixed_shape=args.fixed_shape,
    )
    directory, handle = replicas(owner, args.output, options)
    envs = []
    for idx in range(args.workers):
        env = ManiSkillWorkerAdapter(
            python=args.sim,
            root=Path(__file__).resolve().parents[2],
            gpu=args.render[idx % len(args.render)],
            pose=True,
            defer_render=True,
            rgb_dir=directory,
            slot=idx,
            fresh_scene=True,
            binary=True,
            log_path=args.output / f"sim-{idx}.log",
        )
        owner.on_close(env.close)
        envs.append(env)
    tasks = ["PushCube-v1", "PullCube-v1"]
    with ThreadPoolExecutor(max_workers=args.workers) as workers:
        list(workers.map(lambda env: env.reset(31, {"task": tasks[0]}), envs))
        list(workers.map(lambda env: env.reset(31, {"task": tasks[1]}), envs))
        items = [dict(seed=i, observation=env.native_observation()) for i, env in enumerate(envs)]
        for slot in range(len(args.gpus)):
            for n in [args.width] if args.fixed_shape else range(1, args.width + 1):
                handle(slot, items[:n])
                print("warmed", slot, n, flush=True)
        expected, trials = {}, []
        order = args.order or [1, args.width, args.width, 1]
        for trial, width in enumerate(order):
            fill = trial not in args.timer_only
            service = owner.batch_service(
                f"vla-{trial}",
                "vla",
                handle,
                max_batch=width,
                window_s=args.window_ms / 1000,
                fill_on_ready=fill,
            )
            start_event = len(owner.scheduler.events)

            def sample(lane):
                # Each lane owns its scene. Do not wait for another lane between episodes.
                return [
                    episode(envs[lane], service, 60 + index, tasks[index % 2])
                    for index in range(lane, args.episodes, args.workers)
                ]

            begin, started = time.time(), time.monotonic()
            cases = sorted(
                (x for rows in workers.map(sample, range(args.workers)) for x in rows),
                key=lambda r: r["seed"],
            )
            seconds = time.monotonic() - started
            end = time.time()
            for case in cases:
                ref = expected.setdefault(case["seed"], case)
                if any(case[k] != ref[k] for k in ("initial", "task", "start_qpos")):
                    raise ValueError(f"Non-repeatable initial condition for {case['seed']}")
            events = list(owner.scheduler.events)[start_event:]
            result = dict(
                width=width,
                fill_on_ready=fill,
                seconds=seconds,
                hits=sum(r["success"] for r in cases),
                gained=sum(r["success"] > expected[r["seed"]]["success"] for r in cases),
                lost=sum(r["success"] < expected[r["seed"]]["success"] for r in cases),
                steps=sum(r["steps"] for r in cases),
                episodes_s=len(cases) / seconds,
                profile=service.profile(),
                per_replica=dict(Counter(e.resources["vla"][0] for e in events)),
                queue_ms=percentiles(e.queued_s * 1000 for e in events),
                vla_ms=percentiles(t["vla_ms"] for c in cases for t in c["trace"]),
                env_ms=percentiles(t["env_ms"] for c in cases for t in c["trace"]),
            )
            result["steps_s"] = result["steps"] / seconds
            result.update(begin=begin, end=end)
            print(result, flush=True)
            trials.append(dict(**result, cases=cases))
            store_json(
                args.output / "report.json",
                dict(
                    workers=args.workers,
                    window_ms=args.window_ms,
                    fixed_shape=args.fixed_shape,
                    width=args.width,
                    replicas=len(args.gpus),
                    trials=trials,
                ),
            )
        return trials


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--sim", required=True)
    p.add_argument("--python", required=True)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--gpus", type=int, required=True, nargs="+")
    p.add_argument("--render", type=int, nargs="+", required=True)
    p.add_argument("--profile-gpu", action="store_true")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--width", type=int, default=4)
    p.add_argument("--window-ms", type=float, default=8)
    p.add_argument("--episodes", type=int, default=16)
    p.add_argument("--order", type=int, nargs="+")
    p.add_argument(
        "--timer-only", type=int, nargs="+", default=[], help="Zero-based trials without queue coalescing"
    )
    p.add_argument(
        "--fixed-shape", action="store_true", help="Pad even singleton calls to the same JAX batch size"
    )
    p.add_argument("--scratch", type=Path)
    args = p.parse_args()
    if not 1 <= args.width <= args.workers <= args.episodes or any(
        not 1 <= w <= args.width for w in args.order or []
    ):
        p.error("Require valid batch widths <= workers <= episodes")
    args.output.mkdir(parents=True)
    owner = ResourceGateway(args.output)
    try:
        owner.attach_scheduler({"vla": len(args.gpus)})
        if args.profile_gpu:
            raw = args.output / "device.csv"
            with device_samples(raw, [*args.render, *args.gpus]):
                trials = run(args, owner)
            store_json(
                args.output / "utilization.json", [utilization(raw, t["begin"], t["end"]) for t in trials]
            )
        else:
            run(args, owner)
    finally:
        owner.close()


if __name__ == "__main__":
    main()
