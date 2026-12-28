"""Train and evaluate matched LIBERO jobs on the same devices."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from examples.blackbox_agent.libero_transfer import BowlTransfer
from roboareal.backends.journal import RunJournal, read_json
from roboareal.backends.publication import active_binding, store_json
from roboareal.cli import _expand, job_plan
from roboareal.inference.draws import schedule
from roboareal.metrics import evidence
from roboareal.parameterization import TrainingSpec
from roboareal.rollout.compare import compare

from .execution_study import job_templates

ARMS = ("reference", "fused")
STEPS = (0, 12, 24, 36)
SEEDS = range(16, 50)


def make_plan(root, training_seed, sampling_seed, target_hits, reverse=False, *, add_integrated=False):
    """Validate both jobs before either starts. Freeze expanded inputs for restart."""
    templates = job_templates(training_seed=training_seed)
    jobs = {}
    devices = None
    arms = ("reference", "integrated") if add_integrated else ARMS
    for arm in arms:
        job = _expand(dict(templates[arm], output=str(root / arm)))
        plan, args = job_plan(job)
        if args.steps != STEPS[-1]:
            raise ValueError("The study requires the 36-update recipe")
        allocation = {k: plan[k] for k in ("actor_gpus", "inference_gpus", "render_gpus")}
        if devices is not None and devices != allocation:
            raise ValueError("Use the same devices for both arms")
        devices = allocation
        job["model"] = args.model
        jobs[arm] = job
    plan = dict(
        jobs=jobs,
        order=list(reversed(arms) if reverse else arms),
        sampling=schedule(sampling_seed),
        target_hits=target_hits,
        steps=list(STEPS),
        seeds=list(SEEDS),
        devices=devices,
    )
    if add_integrated:
        if reverse:
            raise ValueError("Integrated follows the archived reference")
        original = read_json(root / "study.json")
        if (
            any(plan[k] != original[k] for k in ("devices", "sampling", "target_hits", "steps", "seeds"))
            or jobs["reference"] != original["jobs"]["reference"]
            or read_json(root / "reference.json") != jobs["reference"]
        ):
            raise ValueError("Integrated requires the original reference job and evaluation settings")
        _training(root / "reference", jobs["reference"], plan)
        compare([root / "reference-panel"], draws=0)
    return plan


def _training(root, job, plan):
    """Bind the evaluation plan to the exact committed revisions and controller clock."""
    journal = RunJournal(root)
    run = read_json(root / "run.json")
    config, initial = run["configuration"], run["initial"]
    result = read_json(root / "result.json")
    active = active_binding(journal.registry)
    history = journal.history(initial, active)
    if (
        result["status"] != "completed"
        or result["final"] != active
        or len(history) != STEPS[-1]
        or initial["revision"] != 0
    ):
        raise ValueError("Require a completed 36-update run")
    if (
        config["output"] != str(root)
        or config["model"] != job["model"]
        or config["backend_options"] != job["options"]
        or config["environment"] != job["rollout"]
        or config["train_config"] != TrainingSpec.from_dict(job["parameterization"]).to_dict()
        or any(
            config.get(k) != v
            for k, v in job["training"].items()
            if k not in {"memory_fraction", "port", "profile_gpu"}
        )
    ):
        raise ValueError("Training journal differs from planned job")
    panel = read_json(root.with_name(root.name + "-panel") / "evaluation-plan.json")
    adapter = BowlTransfer(None, job["options"]["adapter_options"])
    bindings = [initial] + [row["publication"]["active"] for row in history]
    expected = dict(
        source=str(root),
        steps=list(STEPS),
        sampling=plan["sampling"],
        tasks=adapter.evaluation_tasks(SEEDS),
        agent_workspace=str(root.parent / "cases"),
        digests=[bindings[s]["weight_sha256"] for s in STEPS],
    )
    if panel != expected:
        raise ValueError("Evaluation plan differs from the held-out panel or training checkpoints")
    start = min(read_json(p)["admitted_ns"] for p in journal.groups.glob("*/admission.json"))
    times = [start] + [row["publication"]["routing_committed_ns"] for row in history]
    if any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError("Non-increasing training publication clock")
    metrics = evidence(root)
    summary = {
        k: metrics[k]
        for k in (
            "observation_s",
            "updates",
            "updates_per_hour",
            "trained_tokens_s",
            "lag",
            "completed_groups",
            "rejections",
            "startup_count",
            "initial_sha256",
            "final_sha256",
        )
    }
    gpu_count = len(set().union(*plan["devices"].values()))
    summary["allocated_gpu_hours"] = gpu_count * metrics["observation_s"] / 3600
    summary["trained_tokens"] = sum(row["masks"]["trained_tokens"] for row in history)
    summary["publication_s"] = [(times[s] - start) / 1e9 for s in STEPS]
    return summary


def report(root, plan, *, draws=5000):
    """Use each arm's own baseline and also compare corresponding checkpoints."""
    if plan["steps"] != list(STEPS) or plan["seeds"] != list(SEEDS):
        raise ValueError("Unexpected evaluation schedule")
    # The two templates differ only in simulator execution and reuse options.
    # Keep offline reports independent of the caller's current environment.
    optimized = "integrated" if "integrated" in plan["jobs"] else "fused"
    arms = ("reference", optimized)
    a, b = (plan["jobs"][arm] for arm in arms)
    if any(
        a[k] != b[k]
        for k in (
            "model",
            "training",
            "parameterization",
            "actor_gpus",
            "inference_gpus",
            "render_gpus",
            "rollout",
        )
    ):
        raise ValueError("Mismatched training plans")
    panels = {arm: [root / f"{arm}-panel"] for arm in arms}
    runs = {arm: _training(root / arm, plan["jobs"][arm], plan) for arm in arms}
    if runs["reference"]["initial_sha256"] != runs[optimized]["initial_sha256"]:
        raise ValueError("Initial adapter digests differ")
    reference = compare(panels["reference"], draws=draws)
    candidate = compare(panels[optimized], against=panels["reference"], draws=draws)
    target = plan["target_hits"]
    for arm, panel in zip(arms, (reference, candidate), strict=True):
        run = runs[arm]
        run["first_target"] = None
        for row, seconds in zip(panel["steps"], run.pop("publication_s"), strict=True):
            row["training_s"] = seconds
            if "hits" not in row:
                raise ValueError("LIBERO evaluation requires boolean success")
            if row["hits"] >= target and run["first_target"] is None:
                run["first_target"] = dict(step=row["step"], training_s=seconds, hits=row["hits"])
        run["steps"] = panel["steps"]
    left, right = (runs[key]["first_target"] for key in arms)
    return dict(
        training_seed=plan["jobs"]["reference"]["training"]["seed"],
        sampling=plan["sampling"],
        order=plan["order"],
        devices=plan["devices"],
        panel_sha256=candidate["panel_sha256"],
        bootstrap_draws=draws,
        target_hits=target,
        updates_per_hour_ratio=runs[optimized]["updates_per_hour"] / runs["reference"]["updates_per_hour"],
        target_speedup=(
            left["training_s"] / right["training_s"]
            if left and right and left["step"] and right["step"]
            else None
        ),
        **runs,
    )


def launch(root, plan, *, resume=False):
    """Run sequentially. Never start the second arm after a failed command."""

    def cli(*args):
        subprocess.run([sys.executable, "-m", "roboareal.cli", *map(str, args)], check=True)

    reuse = "integrated" in plan["jobs"]
    receipt = root / ("study-integrated.json" if reuse else "study.json")
    if resume:
        if read_json(receipt) != plan:
            raise ValueError("Resume requires the original study, paths and devices")
    else:
        if not reuse:
            root.mkdir(parents=True, exist_ok=False)
        store_json(receipt, plan, immutable=True)
    gpu = plan["devices"]["inference_gpus"][0]
    for arm in plan["order"]:
        if reuse and arm == "reference":
            # make_plan already validated the journal and all four saved panels.
            cli("verify", "--all", root / arm)
            continue
        job = root / f"{arm}.json"
        if resume and job.exists():
            if read_json(job) != plan["jobs"][arm]:
                raise ValueError("Saved training job changed")
        else:
            store_json(job, plan["jobs"][arm], immutable=True)
        run, panel = root / arm, root / f"{arm}-panel"
        if not (resume and (run / "result.json").is_file()):
            cli(
                "train",
                "--config",
                job,
                "--max-restarts",
                2,
                *(["--resume"] if resume and run.exists() else []),
            )
        if read_json(run / "result.json")["status"] != "completed":
            raise ValueError(f"{arm} exhausted its budget before the final update")
        cli("verify", "--all", run)
        cli(
            "evaluate",
            run,
            "--output",
            panel,
            "--policy-gpu",
            gpu,
            "--render-gpus",
            gpu,
            "--steps",
            *plan["steps"],
            "--seeds",
            *plan["seeds"],
            "--sampling-seed",
            plan["sampling"]["seed"],
            "--agent-workspace",
            root / "cases",
            *(["--resume"] if resume and panel.exists() else []),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--training-seed", type=int, default=812)
    parser.add_argument("--sampling-seed", type=int, default=731)
    parser.add_argument("--target-hits", type=int, default=42)
    parser.add_argument("--reverse", action="store_true", help="Train fused first")
    parser.add_argument(
        "--add-integrated",
        action="store_true",
        help="Pair a completed reference with a new Integrated run in the same study",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Validate jobs without writing or launching")
    mode.add_argument("--resume", action="store_true", help="Continue the same study")
    mode.add_argument("--report-only", action="store_true", help="Read saved journals and panels only")
    args = parser.parse_args()
    root = args.output.resolve()
    if not 1 <= args.target_hits <= 2 * len(SEEDS):
        parser.error("Use a target from 1 to 68 successes")
    suffix = "-integrated" if args.add_integrated else ""
    if args.report_only:
        plan = read_json(root / f"study{suffix}.json")
    else:
        plan = make_plan(
            root,
            args.training_seed,
            args.sampling_seed,
            args.target_hits,
            args.reverse,
            add_integrated=args.add_integrated,
        )
        if args.dry_run:
            print(json.dumps(plan, indent=2))
            return
        launch(root, plan, resume=args.resume)
    result = report(root, plan)
    if not args.report_only:
        store_json(root / f"comparison{suffix}.json", result)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
