"""Portable, aggregate evidence from committed runs. Excludes prompts and machine paths."""

import math
import subprocess
from collections import Counter
from contextlib import contextmanager
from datetime import datetime
from statistics import mean


def simulator_transport(rpc, bundled=None):
    """Wire counters for one process, independent of the committed training journal."""
    totals = {
        key: sum(row.get(key, 0) for row in rpc.values())
        for key in ("calls", "failures", "sent_bytes", "received_bytes")
    }
    totals["read_calls"] = sum(
        rpc.get(key, {}).get("calls", 0) for key in ("snapshot", "observe", "observe_view")
    )
    totals["bundled_reads"] = sum((bundled or {}).values())
    return totals


@contextmanager
def device_samples(path, devices):
    """Sample the explicitly allocated devices only for this experiment."""
    from .backends.child_guard import guarded_command

    indices = sorted(set(devices))
    if not indices or any(type(i) is not int or i < 0 for i in indices):
        raise ValueError("Require nonnegative GPU indices to profile")
    command = guarded_command(
        [
            "nvidia-smi",
            "-i",
            ",".join(map(str, indices)),
            "--query-gpu=timestamp,index,utilization.gpu,memory.used",
            "--format=csv,noheader,nounits",
            "-lms",
            "500",
        ]
    )
    with path.open("a") as stream:
        with subprocess.Popen(command, stdout=stream, start_new_session=True) as monitor:
            try:
                yield
            finally:
                monitor.terminate()
                try:
                    monitor.wait(timeout=12)
                except subprocess.TimeoutExpired:
                    monitor.kill()


def utilization(file, begin, end):
    if not file.exists():
        return {}
    readings = {}
    for line in file.read_text().splitlines():
        fields = line.split(", ")
        if len(fields) != 4:
            continue
        stamp, index, percent, mib = fields
        try:
            at = datetime.strptime(stamp, "%Y/%m/%d %H:%M:%S.%f").timestamp()
            if begin <= at <= end:
                readings.setdefault(index, []).append((float(percent), float(mib)))
        except ValueError:
            continue
    return {
        k: dict(
            mean_percent=round(mean(r[0] for r in rows), 2),
            peak_mib=max(r[1] for r in rows),
            zero_utilization_readings=sum(r[0] == 0 for r in rows),
            readings=len(rows),
        )
        for k, rows in readings.items()
    }


def truncated_outcomes(success_flags):
    """Count outcomes of capped episodes without inferring success from reward."""
    counts = dict(success=0, unsuccessful=0, unknown=0)
    for flag in success_flags:
        key = "success" if flag is True else "unsuccessful" if flag is False else "unknown"
        counts[key] += 1
    return counts


def percentiles(values, *, points=(50, 95, 99), digits=5):
    """Nearest-rank percentiles. Use digits=None to keep the original precision."""
    data = sorted(values)
    result = {}
    for p in points:
        value = data[math.ceil(len(data) * p / 100) - 1] if data else None
        result[f"p{p}"] = round(value, digits) if value is not None and digits is not None else value
    return result


def p95(values):
    return percentiles(values, points=(95,), digits=None)["p95"]


def stage_timings(row):
    """Nanosecond intervals on the controller clock. Overlap is deliberate."""
    p = row["publication"]
    spans = {}
    for name, src, begin, end in (
        ("actor_digest", row, "actor_digest_started_ns", "actor_digest_finished_ns"),
        ("checkpoint_write", row, "checkpoint_started_ns", "checkpoint_written_ns"),
        ("checkpoint_verify", row, "checkpoint_written_ns", "checkpoint_verified_ns"),
        ("drain", p, "quiesce_started_ns", "quiesce_finished_ns"),
        ("xccl", p, "sync_started_ns", "sync_finished_ns"),
    ):
        if begin in src and end in src:
            if src[end] < src[begin]:
                raise ValueError(f"Invalid timing for {name}")
            spans[name] = (src[begin], src[end])
    if "checkpoint_verify" in spans and "xccl" in spans:
        a, b = spans["checkpoint_verify"]
        c, d = spans["xccl"]
        spans["verification_xccl_overlap"] = (max(a, c), max(max(a, c), min(b, d)))
    return spans


def _count_transition(totals, transition):
    """Keep chunk hits separate from controls reused inside a partial hit."""
    reused = transition["reused"]
    totals["shared_inflight"] += int(reused and transition["source"] == "coalesced")
    totals["terminal"] += int(transition["terminal"])
    if "controls" not in transition:
        return
    controls, shared = transition["controls"], transition["reused_controls"]
    totals["logical_controls"] += controls
    totals["reused_controls"] += shared
    totals["executed_controls"] += controls - shared
    totals["partial_chunks"] += int(0 < shared < controls)
    totals["reused_terminal_chunks"] += int(reused and transition["terminal"])
    totals["reused_camera_sets"] += int(transition.get("images_reused", False))
    for key in ("segments", "reused_segments", "shared_segments_inflight", "cross_view_hits", "camera_fills"):
        totals[key] += transition.get(key, 0)


def _session_metrics(root):
    """Unlike the journal, this profile covers only the last closed process."""
    from .backends.journal import read_json

    resources = root / "resource-profile.json"
    if not resources.is_file():
        return {}
    profile = read_json(resources)
    metrics = {}
    if profile.get("simulator_rpc"):
        metrics["simulator_transport_last_session"] = simulator_transport(
            profile["simulator_rpc"], profile.get("bundled_simulator_reads")
        )
    if "simulation" in profile:
        metrics["simulation_last_session"] = profile["simulation"]
    return metrics


def evidence(root):
    """Summarize the recorded interval, including rejections, failures and restarts.

    Rates use first admission through the last observed decision or publication.
    GPU readings are whole-device values and must be summarized in the host timezone.
    """
    from .backends.journal import RunJournal, read_json
    from .backends.publication import active_binding
    from .backends.run_report import artifact_bytes

    journal = RunJournal(root)
    config = read_json(root / "run.json")
    current = active_binding(journal.registry)
    updates = journal.history(config["initial"], current)
    consumed = {row["group"]: row for row in updates}
    counters, reasons, agents, used_agents, tools = (Counter() for _ in range(5))
    starts, ends, episode_s, group_s = [], [], [], []
    recoveries, checkpoints, replayed = [], [], 0
    transitions = Counter()
    reused_ms, executed_ms = [], []
    unique, seen = set(), set()
    components = {k: [] for k in ("setup_seconds", "simulator_seconds", "agent_seconds")}
    for path in sorted(journal.groups.glob("*/admission.json")):
        folder = path.parent
        admission = read_json(path)
        gid = admission["group"]
        if gid in seen or gid != int(folder.name):
            raise ValueError("Invalid group identity")
        seen.add(gid)
        starts.append(admission["admitted_ns"])
        for decision in ("discard", "consumption", "completion"):
            receipt = folder / f"{decision}.json"
            if receipt.exists():
                result = read_json(receipt)
                if result.get("reason"):
                    reasons[result["reason"]] += 1
                ends.append(result.get("checked_ns", starts[-1]))
                break
        if not (folder / "rollouts.json").exists():
            if gid in consumed:
                raise ValueError("Committed group is missing its rollouts")
            continue
        group = read_json(folder / "rollouts.json")
        if group["policy"] != admission["policy"] or group["group"] != gid:
            raise ValueError("Rollout identity differs from its admission")
        ends.append(group["completed_ns"])
        group_s.append((group["completed_ns"] - admission["admitted_ns"]) / 1e9)
        if gid in consumed:
            record = consumed[gid]
            if (
                record["behavior_sha256"] != group["policy"]["weight_sha256"]
                or record["behavior_revision"] != group["policy"]["revision"]
                or not 0 <= record["lag"] <= config["configuration"]["max_lag"]
                or record["lag"] != record["source_revision"] - record["behavior_revision"]
            ):
                raise ValueError("Invalid behavior version or lag")
        for ep in group["episodes"]:
            version = ep.get("policy_version")
            if version and version != group["policy"]["weight_sha256"][:16]:
                raise ValueError("Episode belongs to a different behavior policy")
            agent = ep.get("agent", "rollout")
            agents[agent] += 1
            duration = ep.get("wall_seconds", ep.get("seconds"))
            if duration is not None:
                episode_s.append(duration)
            counters["sampled_calls"] += len(ep["turns"])
            for field in ("post_terminal_calls", "undelivered_at_terminal"):
                if ep.get(field):
                    counters[field] += int(ep[field])
            counters["warm_slots"] += int(ep.get("worker_reused", False))
            metrics = ep.get("metrics", {})
            if metrics.get("reset", {}).get("images_reused"):
                counters["reused_reset_camera_sets"] += 1
            for event in metrics.get("continuations", ()):
                if event["kind"] == "checkpoint":
                    checkpoints.append(event["elapsed_ns"] / 1e6)
                elif event["kind"] == "recovered":
                    recoveries.append(event["elapsed_ns"] / 1e6)
                    replayed += event["replayed"]
            for transition in metrics.get("transitions", ()):
                reused = transition["reused"]
                bucket = reused_ms if reused else executed_ms
                bucket.append(transition["elapsed_ns"] / 1e6)
                _count_transition(transitions, transition)
            for name, samples in components.items():
                if name in ep:
                    samples.append(ep[name])
            counters["truncated"] += int(metrics.get("truncated", False))
            if "physics_steps" in metrics:
                counters["physics_steps"] += int(metrics["physics_steps"])
                counters["episodes_with_steps"] += 1
            if "success" in metrics or "task_success" in ep:
                counters["successes"] += int(metrics.get("success", ep.get("task_success")))
                counters["episodes_with_success"] += 1
            tools.update(ep.get("tool_calls", []))
            if gid in consumed:
                used_agents[agent] += 1
                for turn in ep["turns"]:
                    if turn in unique:
                        raise ValueError("A response was used for training twice")
                    unique.add(turn)
    if consumed.keys() - seen:
        raise ValueError("Committed group is missing its admission")
    training = config["configuration"]
    accumulated = Counter()
    lanes = {}
    world = training.get("actor_world_size", 1)
    stage_seconds = {}
    rank_phases = {}
    rank_updates = 0
    for row in updates:
        for stage, (t0, t1) in stage_timings(row).items():
            stage_seconds.setdefault(stage, []).append((t1 - t0) / 1e9)
        ends.append(row["publication"]["routing_committed_ns"])
        accumulated.update(row["masks"])
        ranks = row.get("ranks", [])
        if not ranks and world == 1:
            continue
        if len(ranks) != world or {r["rank"] for r in ranks} != set(range(world)):
            raise ValueError("Missing or duplicate training rank receipt")
        if sum(r["response_tokens"] for r in ranks) != row["masks"]["trained_tokens"]:
            raise ValueError("Data parallel supervision does not match the committed token count")
        rank_updates += 1
        for rank in ranks:
            lane = lanes.setdefault(
                str(rank["rank"]), {"responses": 0, "inputs": 0, "peak_mib": 0, "microbatches": 0}
            )
            lane["responses"] += rank["response_tokens"]
            lane["inputs"] += rank["input_tokens"]
            lane["microbatches"] += rank["microbatches"]
            lane["peak_mib"] = max(rank["peak_mib"], lane["peak_mib"])
            last = 0
            for phase in rank.get("phases", ()):
                if phase["offset_ns"] != last or min(phase["elapsed_ns"], phase["cpu_ns"]) < 0:
                    raise ValueError("Noncontiguous training phase timings")
                last += phase["elapsed_ns"]
                values = rank_phases.setdefault(str(rank["rank"]), {}).setdefault(
                    phase["stage"], dict(wall_ms=[], cpu_ms=[], stream_ms=[])
                )
                values["wall_ms"].append(phase["elapsed_ns"] / 1e6)
                values["cpu_ms"].append(phase["cpu_ns"] / 1e6)
                if "stream_ms" in phase:
                    values["stream_ms"].append(phase["stream_ms"])
    if accumulated["context_tokens_in_loss"] or accumulated["turns"] != len(unique):
        raise ValueError("Mask or trace accounting failed")
    start = min(starts, default=0)
    end = max([*starts, *ends], default=0)
    elapsed = (end - start) / 1e9
    trained = sum(r["masks"].get("trained_tokens", r["masks"]["response_tokens"]) for r in updates)
    result = read_json(root / "result.json") if (root / "result.json").exists() else {}
    report = {
        "status": result.get("status", "completed" if result else "partial"),
        "startup_count": len(list(root.glob("startup-*.json"))),
        "target_updates": training["steps"],
        "updates": len(updates),
        "actor_world_size": world,
        "ranks": lanes,
        "updates_with_rank_receipts": rank_updates,
        "parameterization": config["initial"].get("kind", "lora"),
        "checkpoint_bytes": artifact_bytes(journal.checkpoints),
        "stage_s": {key: dict(n=len(values), **percentiles(values)) for key, values in stage_seconds.items()},
        "initial_sha256": config["initial"]["weight_sha256"],
        "final_sha256": current["weight_sha256"],
        "optimizer_restored": result.get("optimizer_restored"),
        "rng_restored": result.get("rng_restored"),
        "admissions": len(starts),
        "completed_groups": len(group_s),
        "rejections": dict(reasons),
        "complete_episodes": dict(agents),
        "consumed_episodes": dict(used_agents),
        "calls": dict(counters),
        "tools": dict(tools),
        "consumed_masks": dict(accumulated),
        "lag": dict(Counter(str(r["lag"]) for r in updates)),
        "behavior_mae_on_policy": percentiles(r["logp_mae"] for r in updates if r["lag"] == 0),
        "group_latency_s": percentiles(group_s),
        "episode_latency_s": percentiles(episode_s),
        "components": {k: percentiles(v) for k, v in components.items() if v},
        "update_s": percentiles(
            (r["optimizer_finished_ns"] - r["training_started_ns"]) / 1e9 for r in updates
        ),
        "publish_s": percentiles(
            (r["publication"]["routing_committed_ns"] - r["publication"]["publish_started_ns"]) / 1e9
            for r in updates
        ),
        "observation_s": elapsed,
        "completed_episodes_s": sum(agents.values()) / elapsed if elapsed else None,
        "updates_per_hour": 3600 * len(updates) / elapsed if elapsed else None,
        "trained_tokens_s": trained / elapsed if elapsed else None,
        "physics_steps_s": counters["physics_steps"] / elapsed
        if elapsed and counters["episodes_with_steps"] == sum(agents.values())
        else None,
        "trace_bytes_including_eval": artifact_bytes(root / "policy-traces"),
        "gpu_whole_device": utilization(root.with_suffix(".gpu"), start / 1e9, end / 1e9),
    }
    if rank_phases:
        report["rank_phases"] = {
            rank: {
                phase: {
                    key: dict(n=len(values), **percentiles(values)) for key, values in times.items() if values
                }
                for phase, times in phases.items()
            }
            for rank, phases in rank_phases.items()
        }
    if reused_ms or executed_ms:
        report["physical_transitions"] = dict(
            logical_chunks=len(reused_ms) + len(executed_ms),
            executed_chunks=len(executed_ms),
            reused_chunks=len(reused_ms),
            reused_ms=percentiles(reused_ms),
            executed_ms=percentiles(executed_ms),
            **transitions,
        )
        if transitions["logical_controls"]:
            report["physical_transitions"]["control_reuse_fraction"] = (
                transitions["reused_controls"] / transitions["logical_controls"]
            )
        # Per-task physics_steps can include controls served from the cache.
        report["logical_physics_steps_s"] = report.pop("physics_steps_s")
    if checkpoints or recoveries:
        report["simulator_continuations"] = dict(
            checkpoints=len(checkpoints),
            checkpoint_ms=percentiles(checkpoints),
            replacements=len(recoveries),
            recovery_ms=percentiles(recoveries),
            replayed_chunks=replayed,
        )
    report.update(_session_metrics(root))
    if (root / "accuracy.json").is_file():
        report["evaluation"] = read_json(root / "accuracy.json")
    return report
