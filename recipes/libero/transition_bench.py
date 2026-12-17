"""Replay the actual control choices of completed groups with and without step reuse."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import json
from pathlib import Path
import sys
from time import perf_counter_ns
from types import SimpleNamespace

from examples.blackbox_agent.libero_transfer import BowlTransfer, COMMANDS, TASK
from roboareal.backends.publication import store_json
from roboareal.metrics import percentiles
from roboareal.resource_plane import ResourceGateway
from roboareal.reuse import PrefixCache
from roboareal.rollout.external import Episode
from roboareal.rollout.reset import prepare_environment
from roboareal.states import digest
from roboareal.transitions import TransitionCache


def choices(run):
    """Export just the task and executed command sequence. Exclude prompts and traces."""
    for path in sorted((run / "groups").glob("*/rollouts.json")):
        group = json.loads(path.read_bytes())
        episodes = []
        for row in group["episodes"]:
            task = json.loads(row["case"])
            if task.get("task", TASK) != TASK:
                raise ValueError("Expected a LIBERO Spatial table-center transfer run")
            metrics = row["metrics"]
            episode = dict(agent=task["agent"], seed=task["seed"], offset=task["offset"],
                           actions=metrics["actions"], success=metrics["success"],
                           steps=metrics["physics_steps"])
            if "program_lengths" in metrics:
                episode["program_lengths"] = metrics["program_lengths"]
            episodes.append(episode)
        yield dict(group=group["group"], episodes=episodes)


def invoke(adapter, w, task, folder, resets, reuse):
    name = folder.name
    gateway = ResourceGateway(folder)
    try:
        gateway.open_agent_session("benchmark", session_id=name)
        gateway.environments.register("world", lambda: w, borrowed=True)
        sid, _ = gateway.open_environment("world", "benchmark", parent_agent=name)
        spec = dict(task=TASK, **{k: task[k] for k in ("agent", "seed", "offset")})
        ep = Episode(folder, name, spec, gateway, sid)
        prepare_environment(ep, adapter.reset_plan(spec), resets, timeout=120)
        if reuse:
            gateway.environments.share_transitions(sid, reuse)
        adapter.setup(ep)
        readings = [digest(ep.observation)]
        lengths = []
        for command in task["actions"]:
            if command not in COMMANDS or ep.terminal_ns:
                raise ValueError("Unexpected logged command or premature termination")
            step = ep.observation["step"]
            gateway.call_tool("run_program", {"code": f"{command}()"}, session_id=name)
            lengths.append(ep.observation["step"] - step)
            readings.append(digest(ep.observation))
        if sum(lengths) != task["steps"] or ep.observation["success"] != task["success"]:
            raise ValueError(f"Replay differs from logged outcome for {name}")
        transitions = [e["transition"] for e in gateway.trajectory(name)["events"] if e.get("transition")]
        if reuse and len(transitions) != len(lengths):
            raise ValueError("A transition did not produce a receipt")
        reused = [e["reused"] for e in transitions] if reuse else [False] * len(lengths)
        return dict(outcome=digest([readings, w.snapshot()]), calls=len(lengths), controls=sum(lengths),
                    shared_calls=sum(reused), shared_controls=sum(n for n, hit in zip(lengths, reused) if hit),
                    shared_inflight=sum(e["reused"] and e["source"] == "coalesced" for e in transitions))
    finally:
        gateway.close()


def run(args):
    output = args.output
    groups = list(choices(args.source)) if args.source.is_dir() else json.loads(args.source.read_bytes())
    if args.groups is not None:
        groups = groups[:args.groups]
    if not groups or not groups[0]["episodes"]:
        raise ValueError("Provide at least one nonempty rollout group")
    width = len(groups[0]["episodes"])
    if any(len(g["episodes"]) != width for g in groups):
        raise ValueError("Select full groups of equal size")
    output.mkdir(parents=True, exist_ok=False)
    store_json(output / "choices.json", groups)
    adapter = BowlTransfer(SimpleNamespace(output=output), dict(data=args.data, python=args.python))
    report = dict(groups=len(groups), width=width, devices=len(set(args.gpus)), choices=digest(groups),
                  cache_budget=args.cache_bytes, trials=[])
    with ExitStack() as stack:
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=width))
        def make(i):
            return adapter.environment(i, args.gpus[i % len(args.gpus)])
        with ThreadPoolExecutor(max_workers=width) as startup:
            futures = [startup.submit(make, i) for i in range(width)]
        # Always own every live worker before propagating a sibling's launch error.
        for future in futures:
            if future.exception() is None:
                stack.callback(future.result().close)
        workers = [future.result() for future in futures]
        list(pool.map(lambda w: w.reset(0), workers))
        expected = {}
        for trial in range(args.repeats):
            arms = {k: PrefixCache(16 << 20) for k in ("direct", "reuse")}
            cache = TransitionCache(args.cache_bytes, timeout=120)
            rows = {k: [] for k in arms}
            for index, group in enumerate(groups):
                order = list(arms)
                if (index+trial) % 2:
                    order.reverse()
                for mode in order:
                    label = f"r{trial}-g{index}-{mode}"
                    start = perf_counter_ns()
                    calls = [pool.submit(invoke, adapter, w, task, output / f"{label}-w{i}",
                                         arms[mode], cache if mode == "reuse" else None)
                             for i, (w, task) in enumerate(zip(workers, group["episodes"], strict=True))]
                    samples = [f.result() for f in calls]
                    seconds = (perf_counter_ns()-start)/1e9
                    outcome = digest([r["outcome"] for r in samples])
                    if expected.setdefault(index, outcome) != outcome:
                        raise ValueError(f"Camera, outcome or final simulator state changed in {label}")
                    rows[mode].append(dict(group=group["group"], seconds=seconds, outcome=outcome, **{
                        k: sum(r[k] for r in samples)
                        for k in ("calls", "controls", "shared_calls", "shared_controls", "shared_inflight")}))
                if (index+1) % 10 == 0:
                    print("trial", trial, "groups", index+1, flush=True)
            for mode, records in rows.items():
                seconds = sum(r["seconds"] for r in records)
                result = dict(trial=trial, mode=mode, seconds=seconds, episodes_s=width*len(records)/seconds,
                              latency_s=percentiles(r["seconds"] for r in records), resets=arms[mode].stats(),
                              transitions=cache.entries.stats() if mode == "reuse" else None,
                              **{k: sum(r[k] for r in records)
                                 for k in ("calls", "controls", "shared_calls", "shared_controls", "shared_inflight")})
                report["trials"].append(dict(**result, records=records))
                print(result, flush=True)
            store_json(output / "report.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Training run or a previously exported choices.json")
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--groups", type=int)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--gpus", type=int, nargs="+", required=True)
    parser.add_argument("--cache-bytes", type=int, default=16 << 20)
    opts = parser.parse_args()
    if min(opts.repeats, opts.cache_bytes, opts.groups or 1) <= 0 or opts.groups == 0:
        parser.error("Expected positive repetitions, cache budget and group count")
    run(opts)
