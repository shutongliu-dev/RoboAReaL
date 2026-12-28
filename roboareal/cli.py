"""One launcher for third-party rollout adapters and native AReaL trainers."""

import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path

from . import __version__


def _expand(value):
    if isinstance(value, list):
        return [_expand(x) for x in value]
    if isinstance(value, dict):
        return {k: _expand(v) for k, v in value.items()}
    if isinstance(value, str):

        def resolve(match):
            key = match.group(1)
            if not os.environ.get(key):
                raise ValueError(f"Set {key} before launching this job")
            return os.environ[key]

        return re.sub(r"\$\{([a-zA-Z_][a-zA-Z_0-9]*)\}", resolve, value)
    return value


def load_job(path, *, expand=True):
    text = Path(path).read_text(encoding="utf-8")
    if Path(path).suffix.lower() in (".yml", ".yaml"):
        try:
            import yaml
        except ImportError as error:
            raise ValueError("Install roboareal[yaml] or provide a JSON config") from error
        try:
            config = yaml.safe_load(text)
        except yaml.YAMLError as error:
            raise ValueError(f"Invalid YAML in {path}: {error}") from error
    else:
        config = json.loads(text)
    if not isinstance(config, dict):
        raise ValueError("Expected a job configuration object")
    return _expand(config) if expand else config


def _devices(values, name):
    if (
        not isinstance(values, list)
        or not values
        or not all(type(x) is int or (isinstance(x, str) and x.isdecimal()) for x in values)
    ):
        raise ValueError(f"{name} must be a nonempty list of GPU indices")
    result = [int(x) for x in values]
    if min(result) < 0 or len(set(result)) != len(result):
        raise ValueError(f"Require distinct nonnegative {name}")
    return result


def job_args(job, *, resume=False):
    """Translate declarative jobs through the same parser as the legacy launch scripts."""
    from .rollout.command import adapt_job
    from .trainer.__main__ import parse_args

    if not all(isinstance(key, str) for key in job):
        raise ValueError("Job keys must be strings")
    job = adapt_job(job)
    required = {"model", "output", "actor_gpus", "inference_gpus", "render_gpus", "rollout"}
    missing = required - job.keys()
    extra = job.keys() - required - {"options", "training", "parameterization"}
    if missing or extra:
        raise ValueError(f"Missing job keys {sorted(missing)}, unknown keys {sorted(extra)}")
    actors = _devices(job["actor_gpus"], "actor_gpus")
    inference = _devices(job["inference_gpus"], "inference_gpus")
    render = _devices(job["render_gpus"], "render_gpus")
    if set(actors) & set(inference):
        raise ValueError("Training and inference require separate GPUs")
    if not all(isinstance(job[k], str) and job[k] for k in ("model", "output", "rollout")):
        raise ValueError("Model, output and rollout must be nonempty strings")
    argv = [
        "--model",
        job["model"],
        "--output",
        job["output"],
        "--environment",
        job["rollout"],
        "--policy-gpu",
        str(inference[0]),
        "--render-gpus",
        *map(str, render),
    ]
    if len(inference) > 1:
        argv.extend(["--replica-gpus", *map(str, inference[1:])])
    if resume:
        argv.append("--resume")
    training = job.get("training", {})
    if not isinstance(training, dict) or not isinstance(job.get("options", {}), dict):
        raise ValueError("Expected mappings for training and options")
    blocked = {
        "model",
        "output",
        "environment",
        "backend_options",
        "train_config",
        "resume",
        "config",
        "policy_gpu",
        "replica_gpus",
        "render_gpus",
    }
    for name, value in training.items():
        if not isinstance(name, str) or not re.fullmatch("[a-z][a-z0-9_]*", name) or name in blocked:
            raise ValueError(f"Invalid training option {name}")
        flag = "--" + name.replace("_", "-")
        if name in ("profile_gpu", "parallel_replicas"):
            if type(value) is not bool:
                raise ValueError(f"Expected a boolean for {name}")
            if value:
                argv.append(flag)
        elif type(value) in (str, int, float):
            argv.append(f"{flag}={value}")
        else:
            raise ValueError(f"Invalid value for {name}")
    args = parse_args(argv)
    args.backend_options = job.get("options", {})
    if job["rollout"] == "roboareal.rollout.external:ExternalRollouts":
        from .rollout.external import validate_cache_options

        validate_cache_options(args.backend_options)
    if "parameterization" in job:
        from .parameterization import TrainingSpec

        args.train_config = TrainingSpec.from_dict(job["parameterization"]).to_dict()
    frozen = args.backend_options.get("frozen_inputs", False)
    if type(frozen) is not bool or (frozen and (args.train_config or {}).get("method") == "full"):
        raise ValueError("frozen_inputs is a boolean optimization for LoRA only")
    if (args.train_config or {}).get("method") == "full" and (
        args.replica_gpus or args.backend_options.get("provider", "vllm") != "vllm"
    ):
        raise ValueError("Full training requires a single vLLM serving replica for XCCL publication")
    return actors, args


def job_plan(job, *, resume=False):
    """The same validated plan drives CLI, Python client and torchrun workers."""
    actors, args = job_args(job, resume=resume)
    signature = hashlib.sha256(json.dumps(job, sort_keys=True, allow_nan=False).encode()).hexdigest()
    return dict(
        actor_gpus=actors,
        inference_gpus=[args.policy_gpu, *args.replica_gpus],
        render_gpus=args.render_gpus,
        output=str(args.output),
        rollout=args.environment,
        steps=args.steps,
        group_size=args.group_size,
        config_sha256=signature,
    ), args


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, prog="roboareal")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("demo", help="Fork a scripted pick and place task offline on CPU")
    cluster = commands.add_parser(
        "cluster", allow_abbrev=False, help="Use AReaL's native single-controller trainer and scheduler"
    )
    cluster.add_argument("--config", required=True, help="Native GRPO YAML pointing to a robot job")
    cluster.add_argument(
        "--dry-run", action="store_true", help="Resolve allocations without launching workers"
    )
    cluster.add_argument("overrides", nargs="*", help="AReaL Hydra overrides such as scheduler.type=ray")
    train = commands.add_parser("train", help="Launch an asynchronous training job")
    train.add_argument("--config", type=Path, required=True)
    train.add_argument("--resume", action="store_true", help="Continue from the last committed policy")
    train.add_argument(
        "--max-restarts",
        type=int,
        default=0,
        help="Restart the entire actor group at most N times after a worker failure",
    )
    train.add_argument(
        "--dry-run", action="store_true", help="Validate the config without starting any workers"
    )
    train.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    report = commands.add_parser("report", help="Export an offline runtime timeline and overlap metrics")
    report.add_argument("run", type=Path)
    report.add_argument("--output", type=Path, required=True)
    report.add_argument(
        "--read-legacy-traces",
        action="store_true",
        help="Read model timings from a trusted older run's PyTorch trace files",
    )
    status = commands.add_parser("status", help="Report committed work and queue state")
    status.add_argument("run", type=Path)
    status.add_argument(
        "--summary", action="store_true", help="Aggregate timings, tokens, agents and version checks"
    )
    prune = commands.add_parser("prune", help="Preview old checkpoint payloads, or explicitly reclaim them")
    prune.add_argument("run", type=Path)
    prune.add_argument("--keep-last", type=int, required=True)
    prune.add_argument(
        "--pin", nargs="+", type=int, default=[], help="Absolute checkpoint revisions to preserve"
    )
    prune.add_argument(
        "--apply", action="store_true", help="Permanently remove only the verified payloads listed"
    )
    verify = commands.add_parser(
        "verify", help="Check the committed model, optimizer, scheduler and rank RNG files"
    )
    verify.add_argument("run", type=Path)
    verify.add_argument("--all", action="store_true", help="Read every committed training checkpoint")
    evaluate = commands.add_parser(
        "evaluate", help="Run fixed held-out tasks through the original external agents"
    )
    evaluate.add_argument("run", type=Path)
    evaluate.add_argument("--output", type=Path, required=True)
    evaluate.add_argument("--policy-gpu", type=int, required=True)
    evaluate.add_argument("--render-gpus", type=int, nargs="+", required=True)
    evaluate.add_argument("--port", type=int, default=29992)
    evaluate.add_argument(
        "--memory-fraction",
        type=float,
        help="Reuse training server memory fraction when recorded, otherwise 0.38",
    )
    evaluate.add_argument("--steps", type=int, nargs="+")
    evaluate.add_argument("--seeds", type=int, nargs="+", required=True)
    evaluate.add_argument(
        "--agent-workspace",
        type=Path,
        help="Use fresh per-task working directories at stable paths on the output filesystem",
    )
    evaluate.add_argument(
        "--sampling-seed", type=int, help="Pair vLLM draws by task and request ordinal across checkpoints"
    )
    evaluate.add_argument("--resume", action="store_true")
    audit = commands.add_parser("panel-status", help="Check all evaluation cases and summaries offline")
    audit.add_argument("panel", type=Path)
    audit.add_argument(
        "--finalize", action="store_true", help="Recover verified scores and missing summaries offline"
    )
    workers = commands.add_parser(
        "cluster-report", help="Summarize sampled episodes from native AReaL workers"
    )
    workers.add_argument("root", type=Path, help="Robot receipt directory for one trial")
    workers.add_argument(
        "--rollout-timing",
        action="store_true",
        help="Measure overlapping gateway activity during rollout waits on one host",
    )
    workers.add_argument(
        "--require-updates",
        type=int,
        metavar="N",
        help="Fail unless the trial finished with verified records and at least N updates",
    )
    trials = commands.add_parser(
        "cluster-compare", help="Compare two native trials of the same experiment offline"
    )
    trials.add_argument("reference", type=Path, help="Robot trial directory of the reference arm")
    trials.add_argument("candidate", type=Path, help="Robot trial directory of the other arm")
    trials.add_argument(
        "--reference-panels", type=Path, nargs="+", default=[], help="Held-out panels of the reference"
    )
    trials.add_argument(
        "--candidate-panels", type=Path, nargs="+", default=[], help="Held-out panels of the candidate"
    )
    trials.add_argument(
        "--target-hits", type=int, help="Report training time to this many held-out successes"
    )
    trials.add_argument(
        "--gpu-hours",
        type=float,
        nargs="+",
        default=[],
        help="Compare the latest evaluated policy available within each training GPU-hour budget",
    )
    trials.add_argument("--draws", type=int, default=5000, help="Paired seed bootstrap draws, zero disables")
    compare = commands.add_parser("compare", help="Pair saved cases across complete evaluation panels")
    compare.add_argument("panels", nargs="+", type=Path)
    compare.add_argument("--baseline", type=int, default=0)
    compare.add_argument(
        "--against",
        type=Path,
        nargs="+",
        help="Compare a second set of panels with the same task-level draw schedule",
    )
    compare.add_argument("--draws", type=int, default=5000, help="Paired seed bootstrap draws, zero disables")
    cli = parser.parse_args(argv)
    if cli.command == "train":
        return _train(cli, parser)
    if cli.command == "cluster":
        from .trainer.cluster import launch

        try:
            return launch(["--config", cli.config, *cli.overrides], dry_run=cli.dry_run)
        except ModuleNotFoundError as error:
            if error.name != "areal":
                raise
            parser.error("cluster requires AReaL 2.1.1. See docs/training.md")
    if cli.command == "evaluate":
        from .rollout.evaluate import evaluate

        try:
            evaluate(cli)
        except (FileNotFoundError, FileExistsError, NotADirectoryError, ValueError) as error:
            parser.exit(1, f"roboareal evaluate: {error}\n")
        return None

    try:
        result = _offline(cli, parser)
    except (FileNotFoundError, NotADirectoryError, ValueError) as error:
        parser.exit(1, f"roboareal {cli.command}: {error}\n")
    print(json.dumps(result, indent=2, allow_nan=False))
    if cli.command == "cluster-report" and cli.require_updates is not None:
        from .rollout.training_report import shortfall

        if reasons := shortfall(result["training"], cli.require_updates):
            parser.exit(1, "Trial check failed: " + "; ".join(reasons) + "\n")


def _offline(cli, parser):
    if cli.command == "demo":
        from .demo import run

        return run()
    if cli.command == "panel-status":
        from .rollout.panel_audit import finalize_panel, inspect_panel

        return finalize_panel(cli.panel) if cli.finalize else inspect_panel(cli.panel)
    if cli.command == "cluster-report":
        from .rollout.cluster_report import cluster_report

        if not cli.root.is_dir():
            parser.error("Expected a robot trial directory")
        return cluster_report(cli.root, rollout_timing=cli.rollout_timing)
    if cli.command == "cluster-compare":
        from .rollout.trial_compare import compare_trials

        return compare_trials(
            cli.reference,
            cli.candidate,
            reference_panels=cli.reference_panels,
            candidate_panels=cli.candidate_panels,
            target_hits=cli.target_hits,
            draws=cli.draws,
            gpu_hours=cli.gpu_hours,
        )
    if cli.command == "report":
        from .timeline import report

        return report(cli.run, cli.output, legacy=cli.read_legacy_traces)
    if cli.command == "compare":
        from .rollout.compare import compare

        return compare(cli.panels, cli.baseline, cli.draws, against=cli.against)
    if cli.command == "prune":
        from .backends.journal import RunJournal
        from .backends.retention import maintain

        if sys.platform == "win32":
            parser.error("prune requires POSIX file locking. Run it on the Linux training host.")
        return maintain(RunJournal(cli.run), cli.keep_last, pins=cli.pin, apply=cli.apply)
    if cli.command == "verify":
        from .backends.journal import RunJournal

        return RunJournal(cli.run).verify(all_versions=cli.all)
    if cli.command == "status":
        from .backends.run_report import run_metrics
        from .metrics import evidence

        return evidence(cli.run) if cli.summary else run_metrics(cli.run)


def _train(cli, parser):
    if cli.max_restarts < 0:
        parser.error("--max-restarts must be nonnegative")
    try:
        job = load_job(cli.config)
        plan, args = job_plan(job, resume=cli.resume)
        actors, signature = plan["actor_gpus"], plan["config_sha256"]
    except (OSError, ValueError) as error:
        parser.error(str(error))
    if cli.dry_run:
        print(json.dumps(plan, indent=2))
        return
    if cli.worker:
        if os.environ.get("ROBOAREAL_JOB_SHA256") != signature:
            parser.error("Job configuration changed during launch")
        from .trainer.__main__ import start

        if cli.max_restarts:
            start(
                args,
                launch_id=os.environ["ROBOAREAL_LAUNCH_ID"],
                attempt=int(os.environ["TORCHELASTIC_RESTART_COUNT"]),
            )
        else:
            start(args)
        return
    env = dict(
        os.environ,
        AREAL_SPMD_MODE="1",
        CUDA_VISIBLE_DEVICES=",".join(map(str, actors)),
        ROBOAREAL_JOB_SHA256=signature,
    )
    command = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nproc-per-node",
        str(len(actors)),
        "--module",
        "roboareal.cli",
        "train",
        "--worker",
        "--config",
        str(cli.config.resolve()),
    ]
    if cli.max_restarts:
        import uuid

        if args.output.exists() and not cli.resume:
            parser.error("Output already exists. Use --resume for an existing training job")
        env["ROBOAREAL_LAUNCH_ID"] = uuid.uuid4().hex
        command.insert(command.index("--module"), f"--max-restarts={cli.max_restarts}")
        command.append(f"--max-restarts={cli.max_restarts}")
    if cli.resume:
        command.append("--resume")
    os.execve(sys.executable, command, env)


if __name__ == "__main__":
    main()
