"""Compare LIBERO execution strategies on recorded decisions, without an LLM."""

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

from examples.blackbox_agent.libero_transfer import (
    COMMANDS,
    TASK,
    BowlTransfer,
    setup_plan,
)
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
        if (
            not isinstance(lengths, list)
            or any(type(n) is not int or n not in (1, 2) for n in lengths)
            or sum(lengths) != len(actions)
        ):
            raise ValueError("This log lacks valid program_lengths. Choose singles or synthetic pairs.")
    else:
        width = {"singles": 1, "pairs": 2}[layout]
        lengths = [min(width, len(actions) - i) for i in range(0, len(actions), width)]
    result = []
    start = 0
    for length in lengths:
        result.append("\n".join(f"{cmd}()" for cmd in actions[start : start + length]))
        start += length
    return result


def warm(worker):
    worker.reset(0)
    worker.step([[0.0] * 7])
    return worker.contract


def compare(report, reference):
    if any(report[k] != reference[k] for k in ("workload", "contract", "episodes")):
        raise ValueError("Comparison requires identical choices, decision layout and simulator assets")
    rows = report["rows"]
    other = reference["rows"]
    diff = {
        k: [i for i, (x, y) in enumerate(zip(rows, other, strict=True)) if x[k] != y[k]]
        for k in ("observations", "physical", "controls", "success", "commands", "decisions")
    }
    return dict(
        mismatches=diff,
        exact=not any(diff.values()),
        throughput_ratio=report["episodes_s"] / reference["episodes_s"],
    )


def _load_groups(args):
    groups = list(choices(args.source)) if args.source.is_dir() else json.loads(args.source.read_bytes())
    groups = groups[: args.groups]
    if not groups or not groups[0]["episodes"]:
        raise ValueError("Expected at least one nonempty group")
    width = len(groups[0]["episodes"])
    for group in groups:
        if len(group["episodes"]) != width:
            raise ValueError("Select full groups of equal size")
        for task in group["episodes"]:
            programs(task, args.layout)
    return groups


def _adapter(args, execution):
    # Every arm pays for its own initial HDF5 reads in the controller.
    setup_plan.cache_clear()
    options = dict(
        data=args.data,
        python=args.python,
        size=args.size,
        execution=execution,
        host=args.host,
        worker_root=args.worker_root,
    )
    if args.render_workers:
        options["render_service"] = dict(max_batch=args.render_batch, cache_bytes=args.render_bytes)
    return BowlTransfer(SimpleNamespace(output=args.output, render_gpus=args.gpus), options)


def _work_counts(events, reset, initial_steps):
    return {
        "shared_commands": sum(e["reused"] for e in events),
        "shared_controls": sum(e["reused_controls"] for e in events),
        "shared_images": sum(e["images_reused"] for e in events),
        "shared_terminal": sum(e["reused"] and e["terminal"] for e in events),
        "shared_segments": sum(e.get("reused_segments", 0) for e in events),
        "cross_view_hits": sum(e.get("cross_view_hits", 0) for e in events),
        "camera_fills": sum(e.get("camera_fills", 0) for e in events),
        "shared_reset_images": int(reset.get("images_reused", False)),
        "reset_controls": initial_steps if reset["source"] in ("miss", "replay") else 0,
    }


class Replay:
    """One arm with its own workers, resource scheduler, and bounded caches."""

    def __init__(self, args, width):
        self.args = args
        self.width = width
        self.execution = Execution.parse(args.execution)
        self.transition = dict(
            segment_controls=args.segment_controls,
            terminal=args.terminal,
            images=args.images,
            share_views=args.share_views,
        )
        if any(self.transition.values()) and not args.transition_bytes:
            raise ValueError("Provision a positive --transition-bytes for transition reuse")
        self.resets = PrefixCache(args.reset_bytes)
        self.reuse = None
        if args.transition_bytes:
            self.reuse = TransitionCache(args.transition_bytes, timeout=180, options=self.transition)
        self.capacity = {"env": width}
        if args.render_workers:
            self.capacity["render"] = args.render_workers
        self.adapter = _adapter(args, self.execution)

    def start(self, stack):
        started = perf_counter()
        self.owner = ResourceGateway(self.args.output / "resources")
        stack.callback(self.owner.close)
        self.owner.attach_scheduler(self.capacity, max_inflight=sum(self.capacity.values()) + 1)
        self.adapter.bind_resources(self.owner)
        self.workers = self._launch_workers(stack)
        self.pool = stack.enter_context(ThreadPoolExecutor(max_workers=self.width))
        contracts = list(self.pool.map(warm, self.workers))
        if any(c != contracts[0] for c in contracts):
            raise ValueError("Mixed worker contracts")
        self.contract = {key: value for key, value in contracts[0].items() if key != "execution"}
        self.startup_s = perf_counter() - started
        metrics = self.adapter.worker_metrics
        self.startup_counts = metrics.simulation_profile().get("open", {}).get("counts", {})
        if self.adapter.renderer:
            self.adapter.renderer.cache = PrefixCache(self.args.render_bytes)
        metrics.clear()

    def _launch_workers(self, stack):
        devices = self.args.gpus
        with ThreadPoolExecutor(max_workers=self.width) as pool:
            launches = [
                pool.submit(self.adapter.environment, i, devices[i % len(devices)]) for i in range(self.width)
            ]
        # Register every success before surfacing any failed launch.
        for job in launches:
            if job.exception() is None:
                stack.callback(job.result().close)
        return [job.result() for job in launches]

    def _episode(self, worker, task, folder):
        gateway = ResourceGateway(folder)
        try:
            name = folder.name
            gateway.share_scheduler(self.owner)
            gateway.open_agent_session("benchmark", session_id=name)
            gateway.environments.register("world", lambda: worker, borrowed=True)
            sid, _ = gateway.open_environment("world", "benchmark", parent_agent=name)
            spec = dict(task=TASK, **{k: task[k] for k in ("agent", "seed", "offset")})
            ep = Episode(folder, name, spec, gateway, sid)
            reset = prepare_environment(
                ep, self.adapter.reset_plan(spec), self.resets, timeout=180, images=self.args.reset_images
            )
            if self.reuse:
                gateway.environments.share_transitions(sid, self.reuse)
            self.adapter.setup(ep)
            readings = [digest(ep.observation)]
            for code in programs(task, self.args.layout):
                if ep.terminal_ns:
                    break
                reply = gateway.call_tool("run_program", {"code": code}, session_id=name)
                if len(reply.get("images", {})) != 2:
                    raise ValueError("A decision must return both cameras")
                readings.append(digest(ep.observation))
            events = [e["transition"] for e in gateway.trajectory(name)["events"] if e.get("transition")]
            row = _outcome(ep, task, worker, readings)
            if self.reuse:
                if len(events) != row["commands"]:
                    raise ValueError("Missing command receipt")
                if sum(e["controls"] for e in events) != row["controls"]:
                    raise ValueError("Control clock disagrees with the transition receipts")
            return row, _work_counts(events, reset, ep.metrics["initial_steps"])
        finally:
            gateway.close()

    def measure(self, groups):
        rows, elapsed, totals = [], [], Counter()
        for index, group in enumerate(groups):
            begin = perf_counter()
            pairs = zip(self.workers, group["episodes"], strict=True)
            calls = [
                self.pool.submit(self._episode, worker, task, self.args.output / f"g{index}-w{i}")
                for i, (worker, task) in enumerate(pairs)
            ]
            for call in calls:
                row, counts = call.result()
                rows.append(row)
                totals.update(counts)
            elapsed.append(perf_counter() - begin)
            if index == 0 or (index + 1) % 5 == 0:
                print(
                    "groups",
                    index + 1,
                    "seconds",
                    round(sum(elapsed), 2),
                    "log mismatches",
                    sum(not r["logged_match"] for r in rows),
                    flush=True,
                )
        totals.update({k: sum(r[k] for r in rows) for k in ("success", "decisions", "controls", "commands")})
        totals["executed_controls"] = totals["controls"] - totals["shared_controls"]
        return self._report(rows, elapsed, totals)

    def _report(self, rows, elapsed, totals):
        args = self.args
        metrics = self.adapter.worker_metrics
        simulation = metrics.simulation_profile()
        if self.execution.profile:
            expected = totals["executed_controls"] + totals["reset_controls"]
            if simulation["step"]["counts"]["controls"] != expected:
                raise ValueError("The worker and cache disagree on executed controls")
        seconds = sum(elapsed)
        rpc, reads = metrics.profile(), metrics.bundled_reads()
        return {
            "layout": args.layout,
            "contract": self.contract,
            "execution": asdict(self.execution),
            "transition_options": self.transition,
            "transition_bytes": args.transition_bytes,
            "reset_bytes": args.reset_bytes,
            "reset_images": args.reset_images,
            "capacity": self.capacity,
            "devices": len(set(args.gpus)),
            "groups": len(elapsed),
            "episodes": len(rows),
            "remote": args.host is not None,
            "startup_s": self.startup_s,
            "startup_counts": self.startup_counts,
            "seconds": seconds,
            "episodes_s": len(rows) / seconds,
            "group_latency_s": percentiles(elapsed),
            "group_seconds": elapsed,
            "totals": dict(totals),
            "simulation": simulation,
            "rpc": rpc,
            "bundled_reads": reads,
            "transport": simulator_transport(rpc, reads),
            "resets": self.resets.stats(),
            "transitions": self.reuse.entries.stats() if self.reuse else None,
            "resources": self.adapter.simulation_resources(),
            "services_including_warmup": {k: v.profile() for k, v in self.owner.services.items()},
            "logged_mismatches": [i for i, row in enumerate(rows) if not row["logged_match"]],
            "outcome": digest(rows),
            "rows": rows,
        }


def _outcome(episode, task, worker, readings):
    """Compare all physical fields. The selected engine is recorded separately."""
    controls = episode.observation["step"] - episode.metrics["initial_steps"]
    success = episode.observation["success"]
    actions = episode.metrics["actions"]
    return {
        "observations": digest(readings),
        "physical": digest(worker.snapshot()["physical"]),
        "success": success,
        "controls": controls,
        "commands": len(actions),
        "decisions": len(readings),
        "logged_match": controls == task["steps"]
        and success == task["success"]
        and actions == task["actions"],
    }


def run(args):
    groups = _load_groups(args)
    workload = digest(dict(groups=groups, layout=args.layout))
    reference = json.loads(args.reference.read_bytes()) if args.reference else None
    if reference and reference["workload"] != workload:
        raise ValueError("Different commands or tool boundaries in the requested reference")

    replay = Replay(args, len(groups[0]["episodes"]))
    args.output.mkdir(parents=True, exist_ok=False)
    store_json(args.output / "choices.json", groups)
    with ExitStack() as stack:
        replay.start(stack)
        if reference and reference["contract"] != replay.contract:
            raise ValueError("Simulator assets or versions differ from the reference")
        report = replay.measure(groups)

    report["workload"] = workload
    if reference:
        report["comparison"] = compare(report, reference)
    store_json(args.output / "report.json", report)
    exact = report.get("comparison", {}).get("exact")
    print(
        "episodes/s", round(report["episodes_s"], 4), "totals", report["totals"], "exact", exact, flush=True
    )
    if report["logged_mismatches"] or exact is False:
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
    parser.add_argument(
        "--share-views", action="store_true", help="Reuse physics between state and camera requests"
    )
    parser.add_argument("--segment-controls", type=int, default=0)
    parser.add_argument("--render-workers", type=int, default=0)
    parser.add_argument("--render-batch", type=int, default=4)
    parser.add_argument("--render-bytes", type=int, default=0)
    parser.add_argument("--reference", type=Path, help="Compare every episode to a saved report.json")
    args = parser.parse_args()
    if (
        not 64 <= args.size <= 512
        or min(args.gpus) < 0
        or (args.groups is not None and args.groups < 1)
        or min(args.reset_bytes, args.transition_bytes, args.render_bytes, args.render_workers) < 0
        or (args.render_bytes and not args.render_workers)
        or (args.reset_images and not args.reset_bytes)
    ):
        parser.error("Check camera size, GPU IDs, group count, render replicas and cache limits")
    run(args)


if __name__ == "__main__":
    main()
