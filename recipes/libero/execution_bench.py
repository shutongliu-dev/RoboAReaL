"""Compare LIBERO execution strategies on recorded decisions, without an LLM."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

from examples.blackbox_agent.libero_transfer import BowlTransfer, COMMANDS, TASK, setup_plan
from roboareal.backends.publication import store_json
from roboareal.metrics import percentiles, simulator_transport
from roboareal.resource_plane import ResourceGateway
from roboareal.reuse import PrefixCache
from roboareal.rollout.external import Episode
from roboareal.rollout.reset import prepare_environment
from roboareal.states import digest
from roboareal.transitions import TransitionCache
from .env_adapter import worker_python
from .execution import Execution
from .transition_bench import choices


def programs(task, layout):
    actions = task["actions"]
    if not isinstance(actions, list) or any(a not in COMMANDS for a in actions):
        raise ValueError("Invalid logged program")
    if layout == "recorded":
        lengths = task.get("program_lengths")
        if (not isinstance(lengths, list) or any(type(n) is not int or n not in (1, 2) for n in lengths)
                or sum(lengths) != len(actions)):
            raise ValueError("This log lacks valid program_lengths. Choose singles or synthetic pairs.")
    else:
        width = {"singles": 1, "pairs": 2}[layout]
        lengths = [min(width, len(actions) - i) for i in range(0, len(actions), width)]
    result = []
    start = 0
    for length in lengths:
        result.append("\n".join(f"{cmd}()" for cmd in actions[start:start+length]))
        start += length
    return result


def invoke(adapter, worker, task, folder, owner, resets, reuse, layout, reset_images):
    gateway = ResourceGateway(folder)
    try:
        name = folder.name
        gateway.share_scheduler(owner)
        gateway.open_agent_session("benchmark", session_id=name)
        gateway.environments.register("world", lambda: worker, borrowed=True)
        sid, _ = gateway.open_environment("world", "benchmark", parent_agent=name)
        spec = dict(task=TASK, **{k: task[k] for k in ("agent", "seed", "offset")})
        ep = Episode(folder, name, spec, gateway, sid)
        reset = prepare_environment(ep, adapter.reset_plan(spec), resets, timeout=180, images=reset_images)
        if reuse:
            gateway.environments.share_transitions(sid, reuse)
        adapter.setup(ep)
        readings = [digest(ep.observation)]
        for code in programs(task, layout):
            if ep.terminal_ns:
                break
            reply = gateway.call_tool("run_program", {"code": code}, session_id=name)
            if "images" not in reply or len(reply["images"]) != 2:
                raise ValueError("A decision must return both cameras")
            readings.append(digest(ep.observation))
        events = [e["transition"] for e in gateway.trajectory(name)["events"] if e.get("transition")]
        if reuse and len(events) != len(ep.metrics["actions"]):
            raise ValueError("Missing command receipt")
        controls = ep.observation["step"] - ep.metrics["initial_steps"]
        if reuse and sum(e["controls"] for e in events) != controls:
            raise ValueError("Control clock disagrees with the transition receipts")
        # Omit only the explicitly different execution contract. All physical
        # fields, RNG, contacts, warm starts, gripper and controller caches count.
        physical = worker.snapshot()["physical"]
        row = dict(observations=digest(readings), physical=digest(physical),
                   success=ep.observation["success"], controls=controls,
                   commands=len(ep.metrics["actions"]), decisions=len(readings),
                   logged_match=(controls == task["steps"] and ep.observation["success"] == task["success"]
                                 and ep.metrics["actions"] == task["actions"]))
        counts = dict(shared_commands=sum(e["reused"] for e in events),
                      shared_controls=sum(e["reused_controls"] for e in events),
                      shared_images=sum(e["images_reused"] for e in events),
                      shared_terminal=sum(e["reused"] and e["terminal"] for e in events),
                      shared_segments=sum(e.get("reused_segments", 0) for e in events),
                      cross_view_hits=sum(e.get("cross_view_hits", 0) for e in events),
                      camera_fills=sum(e.get("camera_fills", 0) for e in events),
                      shared_reset_images=int(reset.get("images_reused", False)),
                      reset_controls=ep.metrics["initial_steps"] if reset["source"] in ("miss", "replay") else 0)
        return row, counts
    finally:
        gateway.close()


def warm(worker):
    worker.reset(0)
    worker.step([[0.] * 7])
    return worker.contract


def compare(report, reference):
    if any(report[k] != reference[k] for k in ("workload", "contract", "episodes")):
        raise ValueError("Comparison requires identical choices, decision layout and simulator assets")
    rows = report["rows"]
    other = reference["rows"]
    diff = {k: [i for i, (x, y) in enumerate(zip(rows, other, strict=True)) if x[k] != y[k]]
            for k in ("observations", "physical", "controls", "success", "commands", "decisions")}
    return dict(mismatches=diff, exact=not any(diff.values()),
                throughput_ratio=report["episodes_s"] / reference["episodes_s"])


def run(args):
    groups = list(choices(args.source)) if args.source.is_dir() else json.loads(args.source.read_bytes())
    groups = groups[:args.groups]
    if not groups or not groups[0]["episodes"]:
        raise ValueError("Expected at least one nonempty group")
    width = len(groups[0]["episodes"])
    for group in groups:
        if len(group["episodes"]) != width:
            raise ValueError("Select full groups of equal size")
        for task in group["episodes"]:
            programs(task, args.layout)
    execution = Execution.parse(args.execution)
    transition = dict(segment_controls=args.segment_controls, terminal=args.terminal, images=args.images,
                      share_views=args.share_views)
    if any(transition.values()) and not args.transition_bytes:
        raise ValueError("Provision a positive --transition-bytes for transition reuse")
    resets = PrefixCache(args.reset_bytes)
    reuse = TransitionCache(args.transition_bytes, timeout=180, options=transition) if args.transition_bytes else None
    workload = digest(dict(groups=groups, layout=args.layout))
    reference = json.loads(args.reference.read_bytes()) if args.reference else None
    if reference and reference["workload"] != workload:
        raise ValueError("Different commands or tool boundaries in the requested reference")
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    store_json(output / "choices.json", groups)
    # Each study arm should pay for its own initial HDF5 reads, even when
    # invoked in the same controller process.
    setup_plan.cache_clear()
    options = dict(data=args.data, python=args.python, size=args.size, execution=execution,
                   host=args.host, worker_root=args.worker_root)
    if args.render_workers:
        options["render_service"] = dict(max_batch=args.render_batch, cache_bytes=args.render_bytes)
    adapter = BowlTransfer(SimpleNamespace(output=output, render_gpus=args.gpus), options)
    start = perf_counter()
    with ExitStack() as stack:
        owner = ResourceGateway(output / "resources")
        stack.callback(owner.close)
        capacity = {"env": width}
        if args.render_workers:
            capacity["render"] = args.render_workers
        owner.attach_scheduler(capacity, max_inflight=width + args.render_workers + 1)
        adapter.bind_resources(owner)
        with ThreadPoolExecutor(max_workers=width) as startup:
            launches = [startup.submit(adapter.environment, i, args.gpus[i % len(args.gpus)]) for i in range(width)]
        for job in launches:
            if job.exception() is None:
                stack.callback(job.result().close)
        workers = [job.result() for job in launches]
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=width))
        contracts = list(pool.map(warm, workers))
        if any(c != contracts[0] for c in contracts):
            raise ValueError("Mixed worker contracts")
        contract = {k: v for k, v in contracts[0].items() if k != "execution"}
        if reference and reference["contract"] != contract:
            raise ValueError("Simulator assets or versions differ from the reference")
        startup_s = perf_counter() - start
        startup_counts = adapter.worker_metrics.simulation_profile().get("open", {}).get("counts", {})
        if adapter.renderer:
            # Discard any warmup images. Scheduler service stats include startup.
            adapter.renderer.cache = PrefixCache(args.render_bytes)
        adapter.worker_metrics.clear()
        rows, elapsed, totals = [], [], Counter()
        for index, group in enumerate(groups):
            begin = perf_counter()
            calls = [pool.submit(invoke, adapter, worker, task, output / f"g{index}-w{i}",
                                 owner, resets, reuse, args.layout, args.reset_images)
                     for i, (worker, task) in enumerate(zip(workers, group["episodes"], strict=True))]
            for call in calls:
                row, counts = call.result()
                rows.append(row)
                totals.update(counts)
            elapsed.append(perf_counter() - begin)
            if index == 0 or (index + 1) % 5 == 0:
                print("groups", index + 1, "seconds", round(sum(elapsed), 2),
                      "log mismatches", sum(not r["logged_match"] for r in rows), flush=True)
        seconds = sum(elapsed)
        totals.update({k: sum(r[k] for r in rows) for k in ("success", "decisions", "controls", "commands")})
        totals["executed_controls"] = totals["controls"] - totals["shared_controls"]
        simulation = adapter.worker_metrics.simulation_profile()
        if execution.profile and simulation["step"]["counts"]["controls"] != (
                totals["executed_controls"] + totals["reset_controls"]):
            raise ValueError("The worker and cache disagree on executed controls")
        report = dict(workload=workload, layout=args.layout, contract=contract, execution=asdict(execution),
                      transition_options=transition, transition_bytes=args.transition_bytes, reset_bytes=args.reset_bytes,
                      reset_images=args.reset_images,
                      capacity=capacity, devices=len(set(args.gpus)), groups=len(groups), episodes=len(rows),
                      remote=args.host is not None,
                      startup_s=startup_s, startup_counts=startup_counts, seconds=seconds, episodes_s=len(rows)/seconds,
                      group_latency_s=percentiles(elapsed), group_seconds=elapsed,
                      totals=dict(totals), simulation=simulation, rpc=adapter.worker_metrics.profile(),
                      bundled_reads=adapter.worker_metrics.bundled_reads(),
                      resets=resets.stats(), transitions=reuse.entries.stats() if reuse else None,
                      resources=adapter.simulation_resources(),
                      services_including_warmup={k: v.profile() for k, v in owner.services.items()},
                      logged_mismatches=[i for i, row in enumerate(rows) if not row["logged_match"]],
                      outcome=digest(rows), rows=rows)
        report["transport"] = simulator_transport(report["rpc"], report["bundled_reads"])
        if reference:
            report["comparison"] = compare(report, reference)
        store_json(output / "report.json", report)
        print("episodes/s", round(report["episodes_s"], 4), "totals", report["totals"],
              "exact", report.get("comparison", {}).get("exact"), flush=True)
        if (report["logged_mismatches"] or (reference and not report["comparison"]["exact"])):
            raise ValueError("Replay diverged. Inspect report.json for the differing episode indices.")
        return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Training run or exported choices.json")
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--gpus", type=int, nargs="+", required=True)
    parser.add_argument("--python", default=worker_python())
    parser.add_argument("--host", help="Existing noninteractive SSH alias for all simulator workers")
    parser.add_argument("--worker-root", help="Absolute path of the checkout on the worker")
    parser.add_argument("--groups", type=int)
    parser.add_argument("--size", type=int, default=160)
    parser.add_argument("--layout", choices=["singles", "pairs", "recorded"], default="singles")
    parser.add_argument("--execution", type=json.loads, default={})
    parser.add_argument("--reset-bytes", type=int, default=16 << 20)
    parser.add_argument("--reset-images", action="store_true")
    parser.add_argument("--transition-bytes", type=int, default=0)
    parser.add_argument("--terminal", action="store_true")
    parser.add_argument("--images", action="store_true")
    parser.add_argument("--share-views", action="store_true", help="Reuse physics between state and camera requests")
    parser.add_argument("--segment-controls", type=int, default=0)
    parser.add_argument("--render-workers", type=int, default=0)
    parser.add_argument("--render-batch", type=int, default=4)
    parser.add_argument("--render-bytes", type=int, default=0)
    parser.add_argument("--reference", type=Path, help="Compare every episode to a saved report.json")
    args = parser.parse_args()
    if (not 64 <= args.size <= 512 or min(args.gpus) < 0 or (args.groups is not None and args.groups < 1)
            or min(args.reset_bytes, args.transition_bytes, args.render_bytes, args.render_workers) < 0
            or (args.render_bytes and not args.render_workers) or (args.reset_images and not args.reset_bytes)):
        parser.error("Check camera size, GPU IDs, group count, render replicas and cache limits")
    run(args)


if __name__ == "__main__":
    main()
