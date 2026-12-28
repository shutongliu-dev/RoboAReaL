"""Run a standalone AReaL training job with an external rollout factory."""

import argparse
from contextlib import nullcontext
from pathlib import Path
import sys

from roboareal.backends.journal import RunJournal, read_json
from .initialize import bootstrap


class _ConfigParser(argparse.ArgumentParser):
    """Report configuration mistakes to Python callers without exiting their process."""

    def error(self, message):
        raise ValueError(message)


def parse_args(argv=None):
    parser = argparse.ArgumentParser if argv is None else _ConfigParser
    p = parser(description=__doc__, allow_abbrev=False)
    p.add_argument("--model", type=Path, required=True, help="Local Hugging Face checkpoint")
    p.add_argument("--environment", required=True, help="Importable module:factory")
    p.add_argument("--initial", type=Path, help="Optional native checkpoint receipt directory")
    p.add_argument("--train-config", type=Path, help="Explicit full-parameter or LoRA parameterization JSON")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--backend-options", type=Path)
    p.add_argument("--config", type=Path, help="Optional backend settings JSON")
    p.add_argument("--maniskill-python", default=sys.executable)
    p.add_argument("--worker-host")
    p.add_argument("--worker-root")
    p.add_argument("--policy-gpu", type=int, required=True)
    p.add_argument("--render-gpus", type=int, nargs="+", required=True)
    p.add_argument(
        "--parallel-replicas", action="store_true", help="Launch model servers concurrently on distinct GPUs"
    )
    p.add_argument("--replica-gpus", type=int, nargs="+", default=[])
    p.add_argument("--port", type=int, default=29991)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--calls-per-microbatch", type=int, default=1)
    p.add_argument("--profile-gpu", action="store_true")
    p.add_argument("--steps", type=int, default=12)
    p.add_argument("--seed", type=int, help="Initialize adapter, trainer and model serving RNGs")
    p.add_argument("--group-size", type=int, default=4)
    p.add_argument("--turn-limit", type=int, default=2)
    p.add_argument("--max-lag", type=int, default=1)
    p.add_argument("--max-groups", type=int, default=48)
    p.add_argument("--memory-fraction", type=float, default=0.34)
    p.add_argument("--max-model-len", type=int, default=4096)
    p.add_argument("--episode-timeout", type=int, default=650)
    p.add_argument("--startup-timeout", type=int, default=600)
    args = p.parse_args(argv)
    if args.seed is not None and not 0 <= args.seed < 2**31:
        p.error("Specify a training seed in [0, 2**31)")
    if args.environment.count(":") != 1 or not all(args.environment.split(":")):
        p.error("Provide an environment as module:factory")
    if bool(args.worker_host) != bool(args.worker_root):
        p.error("Set both worker host and checkout path")
    if not 0 < args.steps <= args.max_groups:
        p.error("steps must be positive and cannot exceed max_groups")
    if args.group_size < 2 or args.max_lag < 0:
        p.error("group_size must be at least 2 and max_lag must be nonnegative")
    if not 0 < args.lr < 1 or not 0 < args.memory_fraction < 1:
        p.error("lr and memory_fraction must be between 0 and 1")
    for key in ("calls_per_microbatch", "turn_limit", "episode_timeout", "startup_timeout", "max_model_len"):
        if getattr(args, key) < 1:
            p.error(f"{key} must be positive")
    if min(args.render_gpus) < 0 or len(args.render_gpus) != len(set(args.render_gpus)):
        p.error("Require distinct nonnegative render GPUs")
    devices = [args.policy_gpu, *args.replica_gpus]
    if len(devices) != len(set(devices)) or min(devices) < 0 or not 1 <= args.port <= 65536 - len(devices):
        p.error("Require distinct serving devices with valid consecutive ports")
    args.model = str(args.model.resolve(strict=True))
    args.output = args.output.resolve()
    if args.config:
        args.config = args.config.resolve(strict=True)
    if args.backend_options:
        args.backend_options = read_json(args.backend_options)
    if args.initial:
        args.initial = args.initial.resolve(strict=True)
    if args.train_config:
        args.train_config = args.train_config.resolve(strict=True)
    return args


def start(args, *, launch_id=None, attempt=0):
    from .distributed import actor_group
    from .async_train import run_training

    with actor_group(args) as ranks:
        if attempt:
            if not launch_id:
                raise ValueError("Cannot automatically resume an unowned launch")
            args.resume = True
        if ranks.leader:
            if args.resume and not args.output.is_dir():
                raise FileNotFoundError(args.output)
            args.output.mkdir(parents=True, exist_ok=args.resume)
        journal = RunJournal(args.output)
        with journal.lock() if ranks.leader else nullcontext():

            def claim():
                if launch_id:
                    journal.begin_attempt(launch_id, attempt)
                else:
                    journal.end_launch()

            ranks.primary(claim)
            if args.initial is None:
                args.initial = args.output / "initial"
                if ranks.leader and (not args.resume or not (args.initial / "native-update.json").exists()):
                    if (args.output / "run.json").exists():
                        raise FileNotFoundError("Missing initial policy receipt for a recorded run")
                    if args.resume and args.initial.exists():
                        import time

                        args.initial.rename(args.output / f"interrupted-initial-{time.time_ns()}")
                    from transformers import AutoConfig
                    from roboareal.parameterization import resolve_training_spec

                    spec = resolve_training_spec(
                        args.train_config, AutoConfig.from_pretrained(args.model, local_files_only=True)
                    )
                    if spec.method == "lora":
                        bootstrap(
                            args.model,
                            args.initial,
                            seed=args.seed if args.seed is not None else 812,
                            spec=spec,
                        )
                    else:
                        from .initialize import full_model_receipt

                        full_model_receipt(args.model, args.initial)
            ranks.barrier()
            run_training(args, journal, ranks=ranks)


if __name__ == "__main__":
    start(parse_args())
