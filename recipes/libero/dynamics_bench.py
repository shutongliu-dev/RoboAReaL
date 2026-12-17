"""Paired, alternating CPU dynamics replay on the supported LIBERO Spatial and Goal tasks."""

import argparse
import json
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path
from time import perf_counter_ns

from roboareal.backends.environment import EnvironmentWorker
from roboareal.backends.publication import store_json
from roboareal.metrics import percentiles
from roboareal.states import digest

from .demonstrations import load_demo, read_demo
from .env_adapter import worker_python, worker_target
from .execution import Execution
from .worker import GOAL, SPATIAL


def probe_data(root, task, demo):
    if task in SPATIAL:
        return read_demo(root, task, demo)
    # Pushing a plate or sliding a drawer need not close the fingers on a
    # movable object. Audit the midpoint without asserting a grasp there.
    initial, controls = load_demo(root, task, demo)
    cut = len(controls) // 2
    if not cut:
        raise ValueError("Expected at least two controls in a Goal demonstration")
    return initial, controls[:cut], controls[cut:]


def run_case(worker, demo, data, chunk, *, grasp):
    initial, prefix, suffix = data
    readings = [worker.reset(demo, {"initial": initial})]
    ns = 0
    snapshots = []
    for seq in (prefix, suffix):
        for i in range(0, len(seq), chunk):
            begin = perf_counter_ns()
            obs = worker.step(seq[i : i + chunk])
            ns += perf_counter_ns() - begin
            readings.append(obs)
            if obs["terminated"]:
                break
        snapshots.append(worker.snapshot()["physical"])
        if len(snapshots) == 1:
            if obs["terminated"]:
                raise ValueError("Demonstration ended before its comparison point")
            if grasp and snapshots[0]["gripper_contacts"] < 1:
                raise ValueError("This demonstration has no live gripper contact at the cut")
    result = dict(
        seconds=ns / 1e9,
        observations=digest(readings),
        final=digest(snapshots[1]),
        controls=obs["step"],
        success=obs["success"],
        terminal=obs["terminated"],
        contact_steps=snapshots[0]["gripper_contacts"],
    )
    result["grasp" if grasp else "midpoint"] = digest(snapshots[0])
    return result


def run(args):
    candidate = Execution.parse(args.execution)
    tasks = SPATIAL if args.suite == "spatial" else GOAL
    if candidate.strip_visual_assets and args.suite != "spatial":
        raise ValueError("Asset stripping is limited to the Spatial tasks")
    settings = dict(
        reference=Execution(profile=candidate.profile, engine_timers=candidate.engine_timers),
        candidate=candidate,
    )
    target = worker_target(args.python, root=args.worker_root, host=args.host)
    args.output.mkdir(parents=True, exist_ok=False)
    rows, profiles, contracts, startup = [], {}, {}, {}
    for index in args.tasks:
        task = tasks[index]
        with ExitStack() as stack:
            workers = {}
            for name, config in settings.items():
                start = perf_counter_ns()
                worker = EnvironmentWorker(
                    "recipes.libero.worker:environment",
                    0,
                    0,
                    target,
                    args.output / f"{index}-{name}.log",
                    kwargs=dict(task=task, size=160, role="physics", execution=asdict(config)),
                )
                stack.callback(worker.close)
                info = worker.metrics.simulation_profile().get("open", {}).get("counts", {})
                startup.setdefault(task, {})[name] = dict(
                    seconds=(perf_counter_ns() - start) / 1e9, counts=info
                )
                worker.reset(0)
                worker.step([[0.0] * 7])
                worker.metrics.clear()
                workers[name] = worker
                contract = {k: v for k, v in worker.contract.items() if k != "execution"}
                if contracts.setdefault(task, contract) != contract:
                    raise ValueError("Mismatched assets")
            for trial in range(args.repeats):
                for pos, demo in enumerate(args.demos):
                    data = probe_data(args.data, task, demo)
                    order = list(workers)
                    if (pos + trial + index) % 2:
                        order.reverse()
                    pair = {
                        k: run_case(workers[k], demo, data, args.chunk, grasp=task in SPATIAL) for k in order
                    }
                    a, b = pair["reference"], pair["candidate"]
                    differences = [k for k in a if k != "seconds" and a[k] != b[k]]
                    rows.append(
                        dict(
                            task=task, demo=demo, trial=trial, first=order[0], differences=differences, **pair
                        )
                    )
                    print(len(rows), index, demo, a["controls"], b["controls"], differences, flush=True)
            profiles[task] = {k: w.metrics.simulation_profile() for k, w in workers.items()}
    stats = {}
    for name in settings:
        seconds = sum(row[name]["seconds"] for row in rows)
        controls = sum(row[name]["controls"] for row in rows)
        stats[name] = dict(
            seconds=seconds,
            controls=controls,
            controls_s=controls / seconds,
            successes=sum(row[name]["success"] for row in rows),
            case_s=percentiles(row[name]["seconds"] for row in rows),
        )
    exact = sum(not row["differences"] for row in rows)
    summary = dict(
        cases=len(rows),
        exact=exact,
        **stats,
        throughput_ratio=stats["candidate"]["controls_s"] / stats["reference"]["controls_s"],
    )
    store_json(
        args.output / "report.json",
        dict(
            suite=args.suite,
            chunk=args.chunk,
            remote=args.host is not None,
            contracts=contracts,
            settings={k: asdict(v) for k, v in settings.items()},
            summary=summary,
            profiles=profiles,
            startup=startup,
            rows=rows,
        ),
    )
    print(summary)
    if exact != len(rows):
        raise SystemExit(
            "Different observations or dynamics. See report.json for the affected demonstrations."
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--execution", type=json.loads, required=True, help="Worker execution JSON")
    parser.add_argument("--python", default=worker_python())
    parser.add_argument("--host", help="Existing noninteractive SSH alias for both simulator processes")
    parser.add_argument("--worker-root", help="Absolute path of the checkout on the worker")
    parser.add_argument("--suite", choices=("spatial", "goal"), default="spatial")
    parser.add_argument(
        "--tasks", type=int, nargs="+", choices=range(len(SPATIAL)), default=list(range(len(SPATIAL)))
    )
    parser.add_argument("--demos", type=int, nargs="+", default=list(range(8)))
    parser.add_argument("--chunk", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=1)
    opts = parser.parse_args()
    if (
        not 1 <= opts.chunk <= 100
        or min(opts.demos) < 0
        or len(set(opts.demos)) != len(opts.demos)
        or len(set(opts.tasks)) != len(opts.tasks)
        or opts.repeats < 1
    ):
        parser.error("Expected distinct demos and tasks, positive repetitions and 1..100 controls per chunk")
    run(opts)
