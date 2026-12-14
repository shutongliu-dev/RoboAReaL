"""Summarize completed, rejected and in-flight work from a durable training run."""

import argparse
import gzip
import hashlib
import json
import os
import shutil
import stat
import time
from collections import Counter
from pathlib import Path

from .journal import RunJournal, read_json
from .publication import active_binding, sync_directory


def artifact_bytes(directory):
    total = 0
    for path in directory.rglob("*"):
        try:
            info = path.stat(follow_symlinks=False)
        except FileNotFoundError:
            continue
        if stat.S_ISREG(info.st_mode):
            total += info.st_size
    return total


def run_metrics(root):
    journal = RunJournal(root)
    initial = read_json(root / "run.json")["initial"]
    active = active_binding(journal.registry)
    updates = journal.history(initial, active)
    admissions = [read_json(path) for path in journal.groups.glob("*/admission.json")]
    completed = [read_json(path) for path in journal.groups.glob("*/rollouts.json")]
    started = [int(path.stem.split("-", 1)[1]) for path in root.glob("startup-*.json")]
    consumed = {row["group"] for row in updates}
    rejected = {}
    for name in ("completion.json", "consumption.json", "discard.json"):
        for path in journal.groups.glob(f"*/{name}"):
            decision = read_json(path)
            if decision.get("reason"):
                rejected[int(path.parent.name)] = decision["reason"]
    finished_ids = {row["group"] for row in completed}
    waiting = [row["group"] for row in admissions if row["group"] not in consumed and row["group"] not in rejected]
    episodes = [episode for row in completed for episode in row["episodes"]]
    consumed_episodes = sum(len(row["episodes"]) for row in completed if row["group"] in consumed)
    end = max([row["completed_ns"] for row in completed]
              + [row["publication"]["routing_committed_ns"] for row in updates], default=min(started, default=0))
    if not (root / "result.json").exists():
        end = time.time_ns()
    elapsed = (end - min(started, default=end)) / 10**9
    report = {"active_revision": active["revision"], "committed_updates": len(updates),
              "groups_admitted": len(admissions), "groups_completed": len(completed),
              "groups_rejected_by_reason": dict(Counter(rejected.values())),
              "ready_unconsumed": sorted(set(waiting) & finished_ids),
              "unfinished": sorted(set(waiting) - finished_ids),
              "behavior_lag_counts": dict(Counter(row["lag"] for row in updates)),
              "episodes_completed": len(episodes), "episodes_used": consumed_episodes, "wall_seconds": elapsed,
              "completed_episodes_per_hour": len(episodes) * 3600 / elapsed if elapsed > 0 else None,
              "used_episodes_per_hour": consumed_episodes * 3600 / elapsed if elapsed > 0 else None,
              "ready_queue_seconds": sum(row["training_started_ns"] - row["rollout_completed_ns"] for row in updates) / 10**9,
              "used_provider_seconds": sum(row["masks"].get("provider_seconds", 0.0) for row in updates),
              "updates_with_provider_timing": sum("provider_seconds" in row["masks"] for row in updates),
              "actor_seconds": sum(row["optimizer_finished_ns"] - row["training_started_ns"] for row in updates) / 10**9,
              "publication_seconds": sum(row["publication"]["routing_committed_ns"] - row["publication"]["publish_started_ns"]
                                         for row in updates) / 10**9}
    for stage in ("wall_seconds", "simulator_seconds", "policy_seconds"):
        observed = [episode[stage] for episode in episodes if stage in episode]
        report["episode_wall_seconds" if stage == "wall_seconds" else stage] = {
            "sum": sum(observed), "episodes_instrumented": len(observed),
        }
    report["artifact_bytes"] = {name: artifact_bytes(root / name) for name in
                                ("policy-traces", "groups", "checkpoints", "registry", "sessions", "interrupted")}
    return report


def prune_candidates(journal, keep):
    configuration = read_json(journal.root / "run.json")["configuration"]
    active = active_binding(journal.registry)["revision"]
    retain_from = active - max(keep - 1, configuration["max_lag"])
    candidates = []
    for checkpoint in journal.checkpoints.glob("v*"):
        if checkpoint.is_symlink() or not checkpoint.name[1:].isdecimal():
            continue
        revision = int(checkpoint.name[1:])
        if revision >= retain_from or not (checkpoint / "native-update.json").exists():
            continue
        for path in (checkpoint / "adapter", journal.registry / "weights" / f"weight_update_v{revision}"):
            if (path.is_dir() and not path.is_symlink() and path.resolve() == path
                    and path.is_relative_to(journal.root)):
                candidates.append(path)
    return candidates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--keep-weights", type=int, help="List old generated weights eligible for removal")
    parser.add_argument("--compress-session-logs", action="store_true", help="Compress inference logs in a stopped run")
    parser.add_argument("--apply", action="store_true", help="Apply requested maintenance to a stopped run")
    args = parser.parse_args()
    root = args.run.resolve(strict=True)
    if args.keep_weights is None and not args.compress_session_logs:
        if args.apply:
            parser.error("--apply needs a maintenance option")
        print(json.dumps(run_metrics(root), indent=2))
        return
    if args.keep_weights is not None and args.keep_weights < 1:
        parser.error("Keep a minimum of one recent weight version")

    journal = RunJournal(root)
    with journal.lock():
        candidates = prune_candidates(journal, args.keep_weights) if args.keep_weights else []
        logs = [path for path in root.glob("sessions/*/*.log") if path.is_file() and path.resolve() == path
                and not path.with_suffix(".log.gz").exists()] if args.compress_session_logs else []
        if args.apply:
            for path in candidates:
                shutil.rmtree(path)
            for path in logs:
                destination = path.with_suffix(".log.gz")
                pending = destination.with_suffix(".tmp")
                with path.open("rb") as source, gzip.open(pending, "wb") as compressed:
                    shutil.copyfileobj(source, compressed)
                with path.open("rb") as source, gzip.open(pending, "rb") as compressed:
                    if hashlib.file_digest(source, "sha256").digest() != hashlib.file_digest(compressed, "sha256").digest():
                        raise ValueError(f"Compressed log changed: {path}")
                with pending.open("rb") as compressed:
                    os.fsync(compressed.fileno())
                pending.replace(destination)
                sync_directory(path.parent)
                path.unlink()
    print(json.dumps({"applied": args.apply, "weights": [str(path) for path in candidates],
                      "session_logs": [str(path) for path in logs]}, indent=2))


if __name__ == "__main__":
    main()
