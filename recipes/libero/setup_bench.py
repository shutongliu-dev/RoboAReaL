"""Measure physical prefix reuse through the training gateway without model inference."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import time
from types import SimpleNamespace

from examples.blackbox_agent.libero_transfer import BowlTransfer
from roboareal.backends.publication import store_json
from roboareal.metrics import percentiles
from roboareal.resource_plane import ResourceGateway
from roboareal.reuse import PrefixCache
from roboareal.rollout.external import Episode
from roboareal.rollout.reset import prepare_environment
from roboareal.states import digest


def run_episode(adapter, env, task, root, name, cache):
    start = time.perf_counter_ns()
    gateway = ResourceGateway(root / name)
    try:
        gateway.open_agent_session("bench", session_id=name)
        gateway.environments.register("sim", lambda: env, borrowed=True)
        sid, _ = gateway.open_environment("sim", "bench", parent_agent=name)
        ep = Episode(root / name, name, task, gateway, sid)
        report = prepare_environment(ep, adapter.reset_plan(task), cache, timeout=120)
        adapter.setup(ep)
        observations = [digest(ep.observation)]
        for code in ("lift()\ntransfer()", "lower()\nrelease()"):
            if not ep.terminal_ns:
                gateway.call_tool("run_program", {"code": code}, session_id=name)
                observations.append(digest(ep.observation))
        gateway.finalize_session(name)
        return dict(seed=task["seed"], outcome=digest(observations), success=ep.observation["success"],
                    prefix=ep.metrics["initial_steps"], final_step=ep.observation["step"],
                    reset=report, elapsed_ms=(time.perf_counter_ns()-start)/1e6)
    finally:
        gateway.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--seeds", type=int, default=8)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    adapter = BowlTransfer(SimpleNamespace(output=args.output),
                           dict(python=args.python, data=args.data, demos=list(range(args.seeds))))
    if args.workers < 1 or args.seeds < 1:
        parser.error("Expected positive workers and seeds")
    envs = []
    records = []
    expected = {}
    try:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for i in range(args.workers):
                envs.append(adapter.environment(i, args.gpu))
            list(pool.map(lambda w: w.reset(400), envs))
            for i in range(args.seeds):
                task = adapter.task(i * len(adapter.agents))
                adapter.reset_plan(task)  # do not conflate disk input and physics
            for trial, mode in enumerate(("direct", "reuse", "reuse", "direct")):
                cache = PrefixCache((16 << 20) if mode == "reuse" else 0)
                rows = []
                for i in range(args.seeds):
                    seed = i if trial < 2 else args.seeds - 1 - i
                    task = adapter.task(seed * len(adapter.agents))
                    start = time.perf_counter_ns()
                    calls = [pool.submit(run_episode, adapter, env, task, args.output,
                                         f"b{trial}-s{seed}-w{w}", cache) for w, env in enumerate(envs)]
                    group = [call.result() for call in calls]
                    seconds = (time.perf_counter_ns()-start)/1e9
                    for item in group:
                        if expected.setdefault(seed, item["outcome"]) != item["outcome"]:
                            raise ValueError(f"Observation or outcome changed for seed {seed}")
                    rows.append(dict(seconds=seconds, results=group))
                samples = [entry for row in rows for entry in row["results"]]
                seconds = sum(r["seconds"] for r in rows)
                result = dict(mode=mode, cache=cache.stats(), seconds=seconds, episodes_s=len(samples)/seconds,
                              saved_steps=sum(s["prefix"] for s in samples
                                              if s["reset"]["source"] in ("coalesced", "hit")),
                              hits=sum(s["success"] for s in samples),
                              setup_ms=percentiles(s["reset"]["ms"] for s in samples),
                              latency_ms=percentiles(s["elapsed_ms"] for s in samples))
                print(result, flush=True)
                records.append(dict(**result, groups=rows))
                store_json(args.output / "report.json", dict(workers=args.workers, trials=records))
    finally:
        for worker in envs:
            worker.close()


if __name__ == "__main__":
    main()
