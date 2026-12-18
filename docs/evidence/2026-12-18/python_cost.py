"""Separate process CPU measurements from Python call accounting on eight bowl demos."""

import argparse
import cProfile
import json
import sys
from contextlib import closing
from pathlib import Path
from time import process_time_ns
from types import CodeType, SimpleNamespace

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[2]))

from recipes.libero.dynamics_bench import probe_data, run_case
from recipes.libero.execution_study import job_templates
from recipes.libero.worker import SPATIAL, environment
from roboareal.states import digest

TASK = SPATIAL[0]


def measure(worker, data, demo, *, profile):
    profiler = cProfile.Profile() if profile else None
    cpu_ns = 0

    def step(actions):
        nonlocal cpu_ns
        if profiler:
            return profiler.runcall(worker.step, actions)
        start = process_time_ns()
        result = worker.step(actions)
        cpu_ns += process_time_ns() - start
        return result

    handle = SimpleNamespace(reset=worker.reset, step=step, snapshot=worker.snapshot)
    result = run_case(handle, demo, data, 10, grasp=True)
    wall_s = result.pop("seconds")
    if not profiler:
        return digest(result), dict(cpu_s=cpu_ns / 1e9, wall_s=wall_s)
    entries = [e for e in profiler.getstats() if isinstance(e.code, CodeType)]
    return digest(result), dict(
        python_calls=sum(e.callcount for e in entries),
        python_self_s=sum(e.inlinetime for e in entries),
        profiled_wall_s=wall_s,
    )


def run(source):
    jobs = job_templates()
    tasks = [probe_data(source, TASK, i) for i in range(8)]
    evidence = json.loads((ROOT / "execution/osc-311-spatial.json").read_bytes())
    expected = {row["demo"]: row["outcome"] for row in evidence["timings"] if row["task"] == TASK}
    result = {}
    for arm in ("reference", "combined", "actuation", "fused"):
        config = jobs[arm]["options"]["adapter_options"].get("execution", {})
        with closing(environment(0, 0, task=TASK, size=160, role="physics", execution=config)) as worker:
            worker.reset(0, {})
            worker.step([[0.0] * 7])
            rows = result[arm] = []
            for demo, data in enumerate(tasks):
                item = dict(demo=demo, outcome=expected[demo])
                for profile in (False, True):
                    outcome, stats = measure(worker, data, demo, profile=profile)
                    if outcome != expected[demo]:
                        raise ValueError(f"Unexpected state in {arm} on demo {demo}")
                    item.update(stats)
                rows.append(item)
            print(arm, sum(row["python_calls"] for row in rows), flush=True)
    return dict(task=TASK, trials=result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = run(args.data)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
