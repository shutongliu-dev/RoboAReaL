"""Prepare a full-parameter RUA source run with a measured FSDP weight identity.

Run under torchrun with the same world size that will train the run.  It loads
only the initial model, computes the sharded identity, and writes run.json plus
an initial receipt. No model copy is exported.
"""

import argparse
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist
from transformers import AutoConfig
from areal.api import FinetuneSpec
from areal.api.alloc_mode import ModelAllocation

from roboareal.backends.publication import make_binding, store_json
from roboareal.parameterization import TrainingSpec
from roboareal.trainer.native import actor_config, digest_trainable
from roboareal.trainer.async_train import AgentActor


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--source-run", type=Path, required=True)
    p.add_argument("--backend-options", type=Path, default=Path("configs/rua-runtime.json"))
    p.add_argument("--maniskill-python", required=True)
    p.add_argument("--worker-host", default=None)
    p.add_argument("--worker-root", default=None)
    p.add_argument("--lr", type=float, default=2e-6)
    p.add_argument("--steps", type=int, default=3)
    p.add_argument("--group-size", type=int, default=4)
    p.add_argument("--turn-limit", type=int, default=2)
    p.add_argument("--max-groups", type=int, default=48)
    p.add_argument("--max-model-len", type=int, default=4096)
    p.add_argument("--episode-timeout", type=float, default=650)
    p.add_argument("--startup-timeout", type=float, default=600)
    args = p.parse_args()
    args.model = str(Path(args.model).resolve(strict=True))
    args.source_run = args.source_run.resolve()
    if args.source_run.exists():
        raise FileExistsError(f"Refusing to overwrite existing source run: {args.source_run}")
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    config = AutoConfig.from_pretrained(args.model, local_files_only=True)
    spec = TrainingSpec(method="full")
    # Initializing the native FSDP actor without the PEFT wrapper measures the
    # exact model that the trainer will load.
    train_cfg = actor_config(
        args.model,
        config,
        args.source_run,
        args.group_size * args.turn_limit,
        world_size=world,
        lr=args.lr,
        spec=spec,
    )
    actor = AgentActor(train_cfg)
    actor.train_spec = spec
    actor.create_process_group(parallel_strategy=ModelAllocation.from_str(train_cfg.backend).parallel)
    try:
        actor.initialize(
            None,
            FinetuneSpec(
                total_train_epochs=1,
                dataset_size=args.group_size * args.turn_limit,
                train_batch_size=args.group_size * args.turn_limit,
            ),
        )
        digest = digest_trainable(actor.model)
        dist.barrier()
    finally:
        actor.destroy()
    if rank == 0:
        args.source_run.mkdir(parents=True, exist_ok=False)
        (args.source_run / "initial").mkdir()
        binding = make_binding("roboareal-v0", 0, digest, args.model, kind="full")
        binding["model_path"] = args.model
        options = json.loads(args.backend_options.read_text(encoding="utf-8"))
        configuration = {
            "model": args.model,
            "environment": "recipes.rua.learning:DecisionGroups",
            "initial": str(args.source_run / "initial"),
            "output": str(args.source_run),
            "backend_options": options,
            "config": None,
            "maniskill_python": args.maniskill_python,
            "worker_host": args.worker_host,
            "worker_root": args.worker_root,
            "steps": args.steps,
            "group_size": args.group_size,
            "turn_limit": args.turn_limit,
            "max_lag": 1,
            "max_groups": args.max_groups,
            "max_model_len": args.max_model_len,
            "episode_timeout": args.episode_timeout,
            "startup_timeout": args.startup_timeout,
            "deployment": {},
            "lr": args.lr,
        }
        store_json(
            args.source_run / "initial" / "native-update.json",
            {
                "source_revision": -1,
                "update_steps": 0,
                "parameter_sha256_after": digest,
                "parameterization": spec.to_dict(),
                "digest_scheme": "fsdp-shard-v1",
                "world_size": world,
            },
        )
        store_json(
            args.source_run / "run.json", {"initial": binding, "configuration": configuration}, immutable=True
        )
        print("Prepared full-parameter source run:", binding, flush=True)


if __name__ == "__main__":
    main()
