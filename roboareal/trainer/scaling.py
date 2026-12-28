"""Measure native AReaL FSDP updates against a fixed sequence of recorded RUA groups.

This single-host driver supports both trainable parameterizations:
LoRA adapters publish by disk path as before; full-parameter policies stream
the complete model over NCCL/XCCL and commit a versioned binding in place.
"""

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

from roboareal.backends.publication import store_json, adapter_digest, weight_kind, weight_path
from roboareal.parameterization import resolve_training_spec
from roboareal.synchronization import (
    full_weight_update_meta,
    validate_full_publication,
    commit_full_publication,
)
from .native import actor_config, digest_trainable, load_served_adapter
from .async_train import AgentActor


def read(path):
    return json.loads(path.read_text())


class ReplayActor(AgentActor):
    """Optional LoRA gradient audit before clipping or Adam."""

    gradient_path = None

    def optimizer_step(self):
        if self.gradient_path:
            from safetensors.torch import save_file
            from torch.distributed.tensor import DTensor

            gradients = {}
            for name, param in self.model.named_parameters():
                if not param.requires_grad or param.grad is None:
                    continue
                grad = param.grad.detach()
                if isinstance(grad, DTensor):
                    grad = grad.full_tensor()
                if dist.get_rank() == 0:
                    gradients[name] = grad.cpu().contiguous()
            if dist.get_rank() == 0:
                if not gradients:
                    raise RuntimeError("No trainable gradients found for the audit")
                save_file(gradients, self.gradient_path)
        return super().optimizer_step()


def train(args):
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    if rank == 0:
        args.output.mkdir(parents=True)
    entry = read(args.run / "run.json")
    configuration = entry["configuration"]
    seed = configuration.get("seed")
    torch.manual_seed(812 if seed is None else seed)
    if seed is not None:
        import random
        import numpy as np

        random.seed(seed)
        np.random.seed(seed)
    model = configuration["model"]
    initial = entry["initial"]
    kind = weight_kind(initial)
    model_config = AutoConfig.from_pretrained(model, local_files_only=True)
    spec = resolve_training_spec(
        getattr(args, "train_config", None) or configuration.get("train_config"), model_config
    )
    if spec.method != kind:
        raise ValueError(f"Training spec {spec.method!r} does not match initial binding kind {kind!r}")
    online = bool(args.serve_gpus)
    collected = getattr(args, "collected_group", None)
    if args.steps < 1:
        raise ValueError("Replay must include at least one update")
    if collected:
        if online or args.steps != 1:
            raise ValueError("A collected group requires one offline update")
        group = read(collected)
        if group["policy"] != initial or not group["episodes"]:
            raise ValueError("Collected group must match the initial policy")
        updates = [dict(group=group["group"], behavior_sha256=initial["weight_sha256"], lag=0)]
    else:
        updates = [None] * args.steps if online else read(args.run / "result.json")["updates"][: args.steps]
        if len(updates) != args.steps:
            raise ValueError("The source run has fewer committed updates than requested")
    live = None
    if online and rank == 0:
        from .live import LiveGroups

        live = LiveGroups(args, entry)
    if kind == "lora":
        if adapter_digest(weight_path(initial)) != initial["weight_sha256"]:
            raise ValueError("Initial LoRA checkpoint does not match its digest")
    else:
        if not weight_path(initial).is_dir():
            raise FileNotFoundError(weight_path(initial))
        # The full-weight identity is FSDP-placement-bound; it is verified after
        # loading the actor above. Exported HF files use full_model_digest.
    budget = configuration["group_size"] * configuration["turn_limit"]
    cfg = actor_config(
        model,
        model_config,
        args.output,
        budget,
        world_size=world,
        lr=configuration.get("lr") or 2e-5,
        spec=spec,
        use_decoupled_loss=True,
        rejection_sampling=RejectionSamplingConfig(action="clamp", lower=0.25, upper=4.0),
    )
    actor = ReplayActor(cfg)

    def replay_flag(name):
        override = getattr(args, name, None)
        return (
            override
            if override is not None
            else bool((configuration.get("backend_options") or {}).get(name, False))
        )

    actor.frozen_inputs = replay_flag("frozen_inputs")
    if actor.frozen_inputs and spec.method != "lora":
        raise ValueError("Frozen inputs require LoRA")
    options = configuration.get("backend_options") or {}
    actor.calls_per_microbatch = configuration.get("calls_per_microbatch", 1)
    actor.packing_checked = False
    actor.skip_zero = bool(options.get("skip_zero", False))
    if getattr(args, "capture_gradients", False):
        if not collected or kind != "lora":
            raise ValueError("Gradient audits require a fixed LoRA replay")
        actor.gradient_path = args.output / "gradients.safetensors"
    actor.response_logits = replay_flag("response_logits")
    actor.train_spec = spec
    actor.create_process_group(parallel_strategy=ModelAllocation.from_str(cfg.backend).parallel)
    from .distributed import ActorGroup

    meta = None
    try:
        horizon = args.steps if online else configuration.get("steps", args.steps)
        actor.initialize(
            None, FinetuneSpec(total_train_epochs=1, dataset_size=budget * horizon, train_batch_size=budget)
        )
        actor.ranks = ActorGroup(rank, world, actor.cpu_group)
        if kind == "lora":
            load_served_adapter(actor.model, weight_path(initial))
        elif weight_path(initial).resolve() != Path(model).resolve():
            from areal.api.io_struct import SaveLoadMeta as SLM

            actor.load(SLM(str(weight_path(initial)), "hf", with_optim=False))
        current = digest_trainable(actor.model)
        if current != initial["weight_sha256"]:
            raise ValueError(
                f"FSDP did not restore the initial policy weights: {current} != {initial['weight_sha256']}"
            )
        if live:
            live.start()
        if online and kind == "full":
            meta = full_weight_update_meta(getattr(args, "chunked_mem_mb", 1024))
            # Non-zero ranks only participate in FSDP collectives during the
            # broadcast; AReaL still requires a connected engine handle.
            actor.connect_engine(live.rollout if (rank == 0 and live) else object(), meta)
        stats = []
        published = {initial["revision"]: current}
        for step, record in enumerate(updates):
            if online:
                message = [live.take(step) if live else None]
                dist.broadcast_object_list(message, src=0, group=actor.cpu_group)
                record = message[0]
            if not collected:
                group = read(
                    (args.output if online else args.run)
                    / "groups"
                    / f"{record['group']:04d}"
                    / "rollouts.json"
                )
            policy = group["policy"]
            if collected and (
                len({row["identity"] for row in group["episodes"]}) != len(group["episodes"])
                or any(row["policy_version"] != policy["weight_sha256"][:16] for row in group["episodes"])
            ):
                raise ValueError("Duplicate or mixed-version external episodes")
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
            start = time.perf_counter()
            batches = actor.training_shard(group, age)
            training_started_ns = actor.training_record["training_started_ns"]
            masks = actor.training_record["masks"]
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
                response_logits=actor.response_logits,
                input_tokens=sum(b["input_ids"].numel() for b in batches),
                tokens=sum(int(b["loss_mask"].sum()) for b in batches),
                microbatches=actor.training_record["microbatches"],
                phases=actor.phase_clock.report(),
                removed_input_hooks=actor.removed_input_hooks,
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
                    original_match=None
                    if online or collected
                    else digest == record["parameter_sha256_after"],
                    masks=masks,
                    logp_p95=actor.training_record["logp_p95"],
                    ranks=peers,
                    revision=version + 1,
                    lag=age,
                    context_loss=masks["context_tokens_in_loss"],
                )
            )
            if online:
                if kind == "lora":
                    folder = args.output / "checkpoints" / f"v{version + 1}" / "adapter"
                    actor.save(SaveLoadMeta(str(folder), "hf", with_optim=False))
                    if live:
                        stats[-1]["publication"] = live.publish(version + 1, current, folder)
                else:
                    # Quiesce in-flight rollouts before swapping the single resident copy.
                    quiesce_started = time.time_ns()
                    if rank == 0:
                        live.quiesce()
                        # Request fence: no new lease may enter for the old alias
                        # while its only resident full-weight copy is rewritten.
                        live.begin_inplace_publish(version + 1)
                    dist.barrier(group=actor.cpu_group)
                    quiesce_finished = time.time_ns()
                    old = validate_full_publication(
                        live.registry if live else args.output / "registry", version + 1, actor.get_version()
                    )
                    sync_started = time.time_ns()
                    actor.update_weights(meta)
                    sync_finished = time.time_ns()
                    if rank == 0:
                        report = commit_full_publication(
                            live.registry,
                            version + 1,
                            current,
                            old=old,
                            timing=dict(
                                publish_started_ns=quiesce_started,
                                quiesce_started_ns=quiesce_started,
                                quiesce_finished_ns=quiesce_finished,
                                sync_started_ns=sync_started,
                                sync_finished_ns=sync_finished,
                            ),
                            router=live.router,
                            ports=live.ports,
                        )
                        stats[-1]["publication"] = report
                        stats[-1]["quiesce_s"] = (quiesce_finished - quiesce_started) / 1e9
                        stats[-1]["sync_s"] = (sync_finished - sync_started) / 1e9
                    actor.set_version(version + 1)
                    if rank == 0 and live:
                        live.rollout.set_version(version + 1)
                        live.end_inplace_publish()
                    dist.barrier(group=actor.cpu_group)
                published[version + 1] = current
            if rank == 0:
                print("Update", step + 1, grad, stats[-1]["seconds"], flush=True)
                store_json(args.output / "steps.json", stats)
        if kind == "lora":
            final_dir = args.output / "adapter"
        else:
            final_dir = args.output / "model"
        actor.save(SaveLoadMeta(str(final_dir), "hf", with_optim=False))
        if rank == 0:
            exported_full_sha = None
            if kind == "lora":
                if adapter_digest(final_dir) != current:
                    raise RuntimeError("Exported LoRA differs from synchronized model")
            else:
                from roboareal.weights import full_model_digest

                exported_full_sha = full_model_digest(final_dir)
            check = live.verify() if live else None
            store_json(
                args.output / "result.json",
                dict(
                    world=world,
                    initial=initial,
                    weight_kind=kind,
                    train_spec=spec.to_dict(),
                    updates=stats,
                    canary=check,
                    exported_model_sha256=exported_full_sha,
                ),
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
        "--frozen-inputs",
        action=argparse.BooleanOptionalAction,
        help="Remove forced PEFT input gradients with non-reentrant checkpointing",
    )
    p.add_argument(
        "--response-logits",
        action=argparse.BooleanOptionalAction,
        help="Use response-only HF vocabulary projection",
    )
    p.add_argument(
        "--capture-gradients", action="store_true", help="Export gradients for a fixed LoRA replay"
    )
    p.add_argument(
        "--collected-group", type=Path, help="One fresh external rollout group at the starting revision"
    )
    p.add_argument("--train-config", type=Path, help="Explicit LoRA/full parameterization JSON")
    p.add_argument("--chunked-mem-mb", type=int, default=1024)
    p.add_argument("--serve-gpus", type=int, nargs="+", help="Enable online rollouts on separate policy GPUs")
    p.add_argument("--render-gpus", type=int, nargs="+")
    p.add_argument("--port", type=int, default=29560)
    p.add_argument("--memory-fraction", type=float, default=0.34)
    args = p.parse_args()
    if args.train_config:
        args.train_config = args.train_config.resolve(strict=True)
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
