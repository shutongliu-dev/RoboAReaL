"""Replay matched LIBERO ablations and export corresponding training job templates."""

import argparse
import json
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from roboareal.backends.publication import store_json
from roboareal.metrics import percentiles
from roboareal.rollout.external import validate_cache_options

from .env_adapter import worker_python, worker_target
from .execution import Execution
from .execution_bench import run

ROOT = Path(__file__).resolve().parents[2]
COMBINED = ("combined", "scheduled", "bundled", "projected", "actuation", "fused", "integrated")
ARMS = ("reference", "whole", "physics", "views", "reuse", "python", *COMBINED)


def _execution_for(arm, fast):
    """Select the simulator independently of cache budgets and worker placement."""
    match arm:
        case "reference" | "whole" | "reuse":
            return Execution()
        case "physics":
            return replace(fast, lazy_render=False, cache_render=False)
        case "views":
            return Execution(lazy_render=True, cache_render=True)
        case "python":
            return replace(fast, backend="lean", rigid_pipeline=False)
        case "scheduled":
            return replace(fast, strip_visual_assets=True)
        case "bundled":
            return replace(fast, bundle_reads=True)
        case "actuation" | "fused":
            return replace(fast, native_actuation=True, fused_osc=arm == "fused")
        case "integrated":
            return replace(fast, native_actuation=True, fused_osc=True, bundle_reads=True)
        case "combined" | "projected":
            return fast
        case _:
            raise ValueError(f"Unknown study arm {arm}")


def job_templates(profile=False, *, engine_timers=False, training_seed=None):
    """Keep policy, budget, agent, data, horizon, group size and device roles fixed."""
    if training_seed is not None and (type(training_seed) is not int or not 0 <= training_seed < 2**31):
        raise ValueError("Specify a training seed in [0, 2**31)")
    original = json.loads((ROOT / "configs/libero-transfer.json").read_bytes())
    # Each study arm defines its own observation policy, including the eager reference.
    original["options"]["adapter_options"].pop("execution", None)
    original["options"].pop("reset_cache_images", None)
    optimized = json.loads((ROOT / "configs/libero-execution.json").read_bytes())
    fast = Execution.parse(optimized["options"]["adapter_options"]["execution"])
    result = {}
    for arm in ARMS:
        job = deepcopy(original)
        if training_seed is not None:
            job["training"]["seed"] = training_seed
        options = job["options"]
        adapter = options["adapter_options"]
        execution = replace(
            _execution_for(arm, fast), profile=profile or engine_timers, engine_timers=engine_timers
        )
        if execution != Execution():
            adapter["execution"] = execution.options()
        if arm == "whole":
            options["transition_cache_bytes"] = optimized["options"]["transition_cache_bytes"]
        elif arm in ("reuse", "python", *COMBINED):
            for key in ("reset_cache_images", "transition_cache_bytes", "transition_options"):
                options[key] = deepcopy(optimized["options"][key])
        if arm == "scheduled":
            options["resources"] = {"env": options["workers_per_gpu"], "render": 1}
            adapter["render_service"] = {"max_batch": 4, "window_ms": 1, "cache_bytes": 0}
        if arm in ("projected", "integrated"):
            options["transition_options"]["share_views"] = True
        validate_cache_options(options)
        result[arm] = job
    return result


def replay_args(args, job, output, reference):
    options = job["options"]
    adapter = options["adapter_options"]
    transition = options.get("transition_options", {})
    render = adapter.get("render_service", {})
    return SimpleNamespace(
        source=args.source,
        data=args.data,
        output=output,
        python=args.python,
        host=adapter.get("host"),
        worker_root=adapter.get("worker_root"),
        gpus=args.gpus,
        groups=args.groups,
        size=adapter["size"],
        layout=args.layout,
        execution=adapter.get("execution", {}),
        reference=reference,
        reset_bytes=options["reset_cache_bytes"],
        reset_images=options.get("reset_cache_images", False),
        transition_bytes=options.get("transition_cache_bytes", 0),
        terminal=transition.get("terminal", False),
        images=transition.get("images", False),
        share_views=transition.get("share_views", False),
        segment_controls=transition.get("segment_controls", 0),
        render_workers=options.get("resources", {}).get("render", 0),
        render_batch=render.get("max_batch", 4),
        render_bytes=render.get("cache_bytes", 0),
    )


def summarize(results):
    summary = {}
    for arm, trials in results.items():
        if not trials:
            continue
        seconds = sum(t["seconds"] for t in trials)
        episodes = sum(t["episodes"] for t in trials)
        summary[arm] = dict(
            trials=len(trials),
            seconds=seconds,
            episodes=episodes,
            episodes_s=episodes / seconds,
            group_s=percentiles(s for t in trials for s in t["group_seconds"]),
            executions=[t["totals"]["executed_controls"] for t in trials],
        )
        if all("transport" in t for t in trials):
            summary[arm]["transport"] = {
                key: sum(t["transport"][key] for t in trials) for key in trials[0]["transport"]
            }
    for fields in summary.values():
        fields["throughput_ratio"] = fields["episodes_s"] / summary["reference"]["episodes_s"]
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New run directory")
    parser.add_argument("--data", type=Path, help="LIBERO dataset root")
    parser.add_argument("--source", type=Path, help="LIBERO training run or exported choices.json")
    parser.add_argument("--python", default=worker_python(), help="Worker interpreter or launcher")
    parser.add_argument("--host", help="Existing noninteractive SSH alias for all simulator workers")
    parser.add_argument("--worker-root", help="Absolute path of the checkout on the worker")
    parser.add_argument("--gpus", type=int, nargs="+")
    parser.add_argument(
        "--arms", choices=ARMS, nargs="+", default=["reference", "whole", "physics", "reuse", "combined"]
    )
    parser.add_argument("--layout", choices=["singles", "pairs", "recorded"], default="singles")
    parser.add_argument("--groups", type=int)
    parser.add_argument("--repeats", type=int, default=2, help="Reverse order on odd trials")
    parser.add_argument("--training-seed", type=int, help="Set the same seed in every exported training job")
    parser.add_argument("--profile", action="store_true", help="Include instrumentation in all arms")
    parser.add_argument(
        "--engine-timers", action="store_true", help="Profile all arms including inclusive MuJoCo timers"
    )
    parser.add_argument(
        "--plans-only", action="store_true", help="Only export plans, without launching simulators"
    )
    args = parser.parse_args()
    if (
        args.repeats < 1
        or len(set(args.arms)) != len(args.arms)
        or (args.groups is not None and args.groups < 1)
    ):
        parser.error("Use positive counts and distinct arms")
    if not args.plans_only and (
        not args.source or not args.data or not args.gpus or min(args.gpus) < 0 or args.arms[0] != "reference"
    ):
        parser.error("Replay needs --source, --data, --gpus and reference first")
    jobs = job_templates(args.profile, engine_timers=args.engine_timers, training_seed=args.training_seed)
    if args.host or args.worker_root:
        target = worker_target(args.python, host=args.host, root=args.worker_root)
        for job in jobs.values():
            job["options"]["adapter_options"].update(host=target.host, worker_root=target.root)
    args.output.mkdir(parents=True, exist_ok=False)
    folder = args.output / "jobs"
    folder.mkdir()
    for arm in args.arms:
        store_json(folder / (arm + ".json"), jobs[arm])
    if args.plans_only:
        return
    results = {arm: [] for arm in args.arms}
    reference = None
    orders = []
    for trial in range(args.repeats):
        order = args.arms[::-1] if trial % 2 else args.arms
        orders.append(order)
        for arm in order:
            print("trial", trial, "arm", arm, flush=True)
            path = args.output / f"r{trial}-{arm}"
            report = run(replay_args(args, jobs[arm], path, reference))
            reference = reference or path / "report.json"
            results[arm].append(
                {
                    k: report[k]
                    for k in (
                        "episodes",
                        "seconds",
                        "episodes_s",
                        "group_seconds",
                        "totals",
                        "transport",
                        "outcome",
                    )
                }
            )
            store_json(
                args.output / "summary.json",
                dict(workload=report["workload"], orders=orders, summary=summarize(results), trials=results),
            )
    print(json.dumps(summarize(results), indent=2))


if __name__ == "__main__":
    main()
