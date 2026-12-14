"""Measure native AReaL FSDP updates against a fixed sequence of recorded RUA groups."""

import argparse
import json
import math
import os
from pathlib import Path
import time

import torch
import torch.distributed as dist
from transformers import AutoConfig
from areal.api import FinetuneSpec
from areal.api.io_struct import SaveLoadMeta
from areal.api.alloc_mode import ModelAllocation
from areal.api.cli_args import RejectionSamplingConfig

from roboareal.backends.publication import store_json, adapter_digest
from .native import actor_config, training_batch, digest_trainable, load_served_adapter
from .partition import partition
from .async_train import AgentActor


def read(path):
    return json.loads(path.read_text())


def train(args):
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    torch.manual_seed(812)
    if rank == 0:
        args.output.mkdir(parents=True)
    entry = read(args.run / "run.json")
    model = entry["configuration"]["model"]
    initial = entry["initial"]
    adapter = Path(initial["adapter"])
    online = bool(args.serve_gpus)
    updates = [None] * args.steps if online else read(args.run / "result.json")["updates"][: args.steps]
    live = None
    if online and rank == 0:
        from .live import LiveGroups

        live = LiveGroups(args, entry)
    if args.steps < 1 or len(updates) != args.steps or adapter_digest(adapter) != initial["weight_sha256"]:
        raise ValueError("Invalid step count or checkpoint")
    budget = entry["configuration"]["group_size"] * entry["configuration"]["turn_limit"]
    cfg = actor_config(
        model,
        AutoConfig.from_pretrained(model, local_files_only=True),
        args.output,
        budget,
        world_size=world,
        lr=entry["configuration"].get("lr", 2e-5),
        use_decoupled_loss=True,
        rejection_sampling=RejectionSamplingConfig(action="clamp", lower=0.25, upper=4.0),
    )
    actor = AgentActor(cfg)
    actor.create_process_group(parallel_strategy=ModelAllocation.from_str(cfg.backend).parallel)
    try:
        actor.initialize(
            None,
            FinetuneSpec(total_train_epochs=1, dataset_size=budget * args.steps, train_batch_size=budget),
        )
        load_served_adapter(actor.model, adapter)
        current = digest_trainable(actor.model)
        if current != initial["weight_sha256"]:
            raise ValueError("FSDP did not restore the initial adapter")
        if live:
            live.start()
        stats = []
        published = {initial["revision"]: current}
        for step, record in enumerate(updates):
            if online:
                message = [live.take(step) if live else None]
                dist.broadcast_object_list(message, src=0, group=actor.cpu_group)
                record = message[0]
            group = read(
                (args.output if online else args.run)
                / "groups"
                / f"{record['group']:04d}"
                / "rollouts.json"
            )
            policy = group["policy"]
            version = initial["revision"] + step
            age = version - policy["revision"]
            if policy["weight_sha256"] != record["behavior_sha256"] or age != record["lag"] or age < 0:
                raise ValueError("Unverified behavior policy")
            if online and published.get(policy["revision"]) != policy["weight_sha256"]:
                raise ValueError("Uncommitted online behavior version")
            if online and age > 1:
                raise ValueError("Policy lag exceeded the live window")
            actor.set_version(version)
            dist.barrier()
            torch.cuda.synchronize()
            training_started_ns = time.time_ns()
            start = time.perf_counter()
            rows, masks, _ = training_batch(
                group["episodes"],
                actor.model_config.image_token_id,
                policy["revision"],
                alias=policy["alias"],
            )
            batches = partition(rows, world)[rank]
            actor.config.mb_spec.n_mbs = len(batches)
            actor.training_record = {"lag": age}
            actor.step_stats = None
            io = time.perf_counter() - start
            for b, logp in zip(batches, actor.compute_logp(batches), strict=True):
                b["prox_logp"] = logp
            actor.ppo_update(batches)
            actor.step_lr_scheduler()
            torch.cuda.synchronize()
            optimizer_finished_ns = time.time_ns()
            seconds = time.perf_counter() - start
            grad = float(actor.step_stats["grad_norm"])
            digest = digest_trainable(actor.model)
            local = dict(
                rank=rank,
                seconds=seconds,
                io_s=io,
                tokens=sum(int(b["loss_mask"].sum()) for b in batches),
                microbatches=len(batches),
                grad=grad,
                digest=digest,
                mae=actor.training_record["logp_mae"],
                peak_mib=torch.cuda.max_memory_allocated() / 2**20,
            )
            peers = [None] * world
            dist.all_gather_object(peers, local)
            if (
                not actor.step_stats["update_successful"]
                or digest == current
                or not math.isfinite(grad)
                or grad <= 0
                or any(p["digest"] != digest for p in peers)
                or sum(p["tokens"] for p in peers) != masks["trained_tokens"]
            ):
                raise RuntimeError("Invalid synchronized optimizer step")
            current = digest
            stats.append(
                dict(
                    step=step + 1,
                    training_started_ns=training_started_ns,
                    optimizer_finished_ns=optimizer_finished_ns,
                    group=record["group"],
                    policy=policy["weight_sha256"],
                    tokens=masks["trained_tokens"],
                    seconds=max(p["seconds"] for p in peers),
                    original_match=None if online else digest == record["parameter_sha256_after"],
                    ranks=peers,
                    revision=version + 1,
                    lag=age,
                    context_loss=masks["context_tokens_in_loss"],
                )
            )
            if online:
                folder = args.output / "checkpoints" / f"v{version + 1}" / "adapter"
                actor.save(SaveLoadMeta(str(folder), "hf", with_optim=False))
                if live:
                    stats[-1]["publication"] = live.publish(version + 1, current, folder)
                dist.barrier(group=actor.cpu_group)
                published[version + 1] = current
            if rank == 0:
                print("Update", step + 1, grad, stats[-1]["seconds"], flush=True)
                store_json(args.output / "steps.json", stats)
        actor.save(SaveLoadMeta(str(args.output / "adapter"), "hf", with_optim=False))
        if rank == 0:
            if adapter_digest(args.output / "adapter") != current:
                raise RuntimeError("Exported LoRA differs from synchronized model")
            check = live.verify() if live else None
            store_json(
                args.output / "result.json",
                dict(world=world, initial=initial["weight_sha256"], updates=stats, canary=check),
            )
        dist.barrier(group=actor.cpu_group)
    finally:
        try:
            if live:
                live.close()
        finally:
            actor.destroy()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-run", dest="run", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--steps", type=int, default=8)
    p.add_argument(
        "--serve-gpus", type=int, nargs="+", help="Enable online rollouts on separate policy GPUs"
    )
    p.add_argument("--render-gpus", type=int, nargs="+")
    p.add_argument("--port", type=int, default=29560)
    p.add_argument("--memory-fraction", type=float, default=0.34)
    args = p.parse_args()
    if args.serve_gpus:
        devices = set(map(int, os.environ["CUDA_VISIBLE_DEVICES"].split(",")))
        if (
            not args.render_gpus
            or len(set(args.serve_gpus)) != len(args.serve_gpus)
            or devices.intersection(args.serve_gpus)
            or min(args.serve_gpus + args.render_gpus) < 0
            or not 0 < args.memory_fraction < 1
            or not 0 < args.port <= 65536 - len(args.serve_gpus)
        ):
            p.error("Use distinct policy devices outside the actor set and provide render devices")
    train(args)
