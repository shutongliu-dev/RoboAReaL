"""Reload a full-parameter HF export under FSDP and compare its measured identity.

Usage (same world size as the exporting run):
    torchrun --standalone --nproc-per-node 4 -m recipes.rua.check_full_restore \
        --model runs/full/model --expected 655e4b...
"""
import argparse
import os
from pathlib import Path

import torch
import torch.distributed as dist
from transformers import AutoConfig
from areal.api import FinetuneSpec
from areal.api.alloc_mode import ModelAllocation

from roboareal.parameterization import TrainingSpec
from roboareal.trainer.native import actor_config, digest_trainable
from roboareal.trainer.async_train import AgentActor


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--expected", required=True)
    p.add_argument("--world-size", type=int, default=int(os.environ.get("WORLD_SIZE", "1")))
    args = p.parse_args()
    rank = int(os.environ["RANK"])
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    config = AutoConfig.from_pretrained(args.model, local_files_only=True)
    spec = TrainingSpec(method="full")
    train_cfg = actor_config(args.model, config, Path("/tmp/roboareal-restore-check"), 8,
                             world_size=args.world_size, spec=spec)
    actor = AgentActor(train_cfg)
    actor.train_spec = spec
    actor.create_process_group(parallel_strategy=ModelAllocation.from_str(train_cfg.backend).parallel)
    try:
        actor.initialize(None, FinetuneSpec(total_train_epochs=1, dataset_size=8, train_batch_size=8))
        actual = digest_trainable(actor.model)
        results = [None] * dist.get_world_size()
        dist.all_gather_object(results, actual)
        matched = all(value == args.expected for value in results)
    finally:
        actor.destroy()
    if rank == 0:
        print(f"RESTORE_DIGEST {actual} MATCH {matched}", flush=True)
    if not matched:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
