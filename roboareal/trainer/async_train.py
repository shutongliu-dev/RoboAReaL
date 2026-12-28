"""Train version-pinned robot agent groups with the native AReaL PPOTrainer loop."""

from copy import copy
import importlib
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

import torch
from areal.api import FinetuneSpec
from areal.api.alloc_mode import ModelAllocation
from areal.api.cli_args import PPOConfig, RejectionSamplingConfig
from areal.api.io_struct import SaveLoadMeta, WeightUpdateMeta
from areal.engine.fsdp_engine import FSDPPPOActor
from areal.trainer.rl_trainer import PPOTrainer, _EmptyDataLoader
from transformers import AutoConfig

from roboareal.backends.journal import read_json
from roboareal.metrics import device_samples
from roboareal.backends.publication import (
    active_binding,
    adapter_digest,
    make_binding,
    native_rollout,
    publish_native,
    restore_served_binding,
    store_json,
    disk_update,
    sync_checkpoint,
    weight_path,
    weight_kind,
)
from roboareal.synchronization import (
    commit_full_publication,
    full_weight_update_meta,
    validate_full_publication,
)
from roboareal.weights import full_model_digest, optimizer_fingerprints

from roboareal.rollout.groups import RolloutGroups, policy_lag, reject_ready_group
from .native import (
    actor_config,
    digest_trainable,
    load_served_adapter,
    training_batch,
    resolve_lora_targets,
)
from roboareal.inference.launch import engine_config, distributed_launch_keys, serve_policy
from .distributed import ActorGroup, RolloutGate
from .partition import align_vision_microbatches, partition, uses_vision
from .randomness import restore_rng, save_rng
from .response_logits import ResponseLogits
from .profiling import StepClock
from .frozen import install_lora


class SamplingBudgetReached(Exception):
    """The workflow drained all admissible inputs before reaching the update target."""


class AgentActor(ResponseLogits, FSDPPPOActor):
    train_spec = None
    frozen_inputs = False
    removed_input_hooks = 0
    ranks = ActorGroup()

    def _prepare_mb_list(self, *args, **kwargs):
        result = super()._prepare_mb_list(*args, **kwargs)
        ranks = getattr(self, "ranks", None)
        if self.is_vision_model and ranks is not None and ranks.world > 1:
            return align_vision_microbatches(result, ranks)
        return result

    def _apply_peft_wrapper(self):
        spec = getattr(self, "train_spec", None) or getattr(self.config, "roboareal_spec", None)
        if spec is not None and spec.method == "lora" and spec.lora.layers is not None:
            self.config.target_modules = resolve_lora_targets(self.model, spec)
        if not self.frozen_inputs:
            return super()._apply_peft_wrapper()
        result, self.removed_input_hooks = install_lora(self.model, super()._apply_peft_wrapper)
        return result

    def _next_group(self, dataloader, workflow, should_accept_fn, dynamic_bs):
        executor = self.rollout_engine.workflow_executor
        ready = executor.prepare_batch(dataloader, workflow, should_accept_fn, dynamic_bs=dynamic_bs)
        if not ready:
            return None
        (group,) = ready
        if group.get("exhausted"):
            return {"exhausted": True}
        decision = workflow.check(group, "consumption")
        if not decision["accepted"]:
            reject_ready_group(executor.staleness_manager)
            return None
        return decision

    def prepare_batch(self, dataloader, *, workflow, should_accept_fn, dynamic_bs, **kwargs):
        decision = self.ranks.primary(
            lambda: self._next_group(dataloader, workflow, should_accept_fn, dynamic_bs)
        )
        if decision is None:
            return []
        if decision.get("exhausted"):
            raise SamplingBudgetReached
        directory = workflow.args.output / "groups" / f"{decision['group']:04d}"
        group = read_json(directory / "rollouts.json")
        if (
            decision["group"] != group["group"]
            or decision["behavior_revision"] != group["policy"]["revision"]
            or group["policy"] != read_json(directory / "admission.json")["policy"]
        ):
            raise ValueError("Group changed between admission and FSDP dispatch")
        return self.training_shard(group, decision["lag"])

    def training_shard(self, group, lag):
        """Use one collation, mask, packing and profiling path for live and recorded groups."""
        torch.cuda.reset_peak_memory_stats()
        binding = group["policy"]
        self.training_record = {
            "group": group["group"],
            "behavior_revision": binding["revision"],
            "behavior_sha256": binding["weight_sha256"],
            "lag": lag,
            "training_started_ns": time.time_ns(),
        }
        self.phase_clock = StepClock(torch.cuda.Event)
        if "admitted_ns" in group:
            self.training_record.update(
                rollout_admitted_ns=group["admitted_ns"],
                rollout_completed_ns=group["completed_ns"],
                rewards=group["rewards"],
            )
        batches, masks, advantages = training_batch(
            group["episodes"],
            self.model_config.image_token_id,
            binding["revision"],
            alias=binding["alias"],
            skip_zero=self.skip_zero,
        )
        self.training_record.update(masks=masks, advantages=advantages)
        batches = partition(batches, self.ranks.world)[self.ranks.rank]
        self.rank_tokens = sum(int(batch["loss_mask"].sum()) for batch in batches)
        self.rank_input_tokens = sum(batch["input_ids"].numel() for batch in batches)
        width = self.calls_per_microbatch
        if self.ranks.world > 1 and len({uses_vision(row) for row in batches}) > 1:
            # Packed calls can merge one rank's image paths but not its peers'.
            width = 1
            self.training_record["modality_lockstep"] = True
        self.config.mb_spec.n_mbs = math.ceil(len(batches) / width)
        self.training_record["microbatches"] = self.config.mb_spec.n_mbs
        self.step_stats = None
        self.phase_clock.finish("collate")
        return batches

    def compute_logp(self, batches):
        scores = [
            value.detach().cpu().reshape_as(batch["logprobs"])
            for batch, value in zip(batches, super().compute_logp(batches), strict=True)
        ]
        if self.config.mb_spec.n_mbs < len(batches) and not self.packing_checked:
            # Reject layouts that corrupt sequence boundaries on this model/kernel.
            packed = self.config.mb_spec.n_mbs
            self.config.mb_spec.n_mbs = len(batches)
            reference = super().compute_logp(batches)
            error = torch.cat(
                [
                    (actual - ref.detach().cpu().reshape_as(actual))[b["loss_mask"].bool()]
                    for actual, ref, b in zip(scores, reference, batches, strict=True)
                ]
            ).abs()
            error = torch.cat(self.ranks.gather(error))
            discrepancy = error.mean().item()
            self.training_record["packing_mae"] = discrepancy
            if not torch.isfinite(error).all() or discrepancy > 0.05 or error.quantile(0.95) > 0.20:
                self.calls_per_microbatch = 1
                self.training_record["packing_fallback"] = True
                self.training_record["microbatches"] = len(batches)
                scores = [
                    r.detach().cpu().reshape_as(b["logprobs"])
                    for r, b in zip(reference, batches, strict=True)
                ]
            else:
                self.config.mb_spec.n_mbs = packed
            self.packing_checked = True
        differences = torch.cat(
            [
                (value - batch["logprobs"])[batch["loss_mask"].bool()]
                for value, batch in zip(scores, batches, strict=True)
            ]
        )
        differences = torch.cat(self.ranks.gather(differences))
        if not torch.isfinite(differences).all():
            raise ValueError("Non-finite proximal/behavior log-probability difference")
        mae, p95 = differences.abs().mean().item(), differences.abs().quantile(0.95).item()
        lag = self.training_record["lag"]
        if lag == 0 and (mae > 0.15 or p95 > 0.50):
            raise ValueError(f"Current policy failed exact rollout parity: MAE={mae}, P95={p95}")
        self.training_record.update(logp_mae=mae, logp_p95=p95)
        self.phase_clock.finish("score")
        return scores

    def compute_advantages(self, batches, **kwargs):
        # Externally computed group rewards weight each physical
        # episode equally even when its provider calls have different lengths.
        return batches

    def forward_backward_batch(self, mb_list, process_output_fn, forward_only=False):
        if forward_only:
            return super().forward_backward_batch(mb_list, process_output_fn, forward_only=True)
        self.phase_clock.finish("update_setup")
        result = super().forward_backward_batch(mb_list, process_output_fn, forward_only=False)
        self.phase_clock.finish("forward_backward")
        return result

    def optimizer_step(self):
        stats = super().optimizer_step()
        self.phase_clock.finish("optimizer")
        if self.step_stats is not None:
            raise RuntimeError("Expected one optimizer update per PPOTrainer step")
        self.step_stats = stats
        self.training_record["optimizer_finished_ns"] = time.time_ns()
        return stats


class AgentTrainer(PPOTrainer):
    """Assemble the local SPMD actor and external environment for PPOTrainer.train."""

    def __init__(
        self,
        config,
        actor,
        rollout,
        endpoint,
        registry,
        output,
        steps,
        initial_revision,
        history=(),
        ranks=ActorGroup(),
        *,
        workflow=None,
        transfer=None,
        processor=None,
        overlap_checkpoint=False,
    ):
        self.config = config
        self.actor = actor
        self.ranks = ranks
        self.engine = rollout
        self.full = actor.train_spec.method == "full"
        self.rollout = RolloutGate(ranks, rollout, drain=workflow if self.full else None)
        self.processor = processor
        self.overlap_checkpoint = overlap_checkpoint
        self.endpoint = endpoint
        self.registry = registry
        self.output = output
        self.initial_revision = initial_revision
        self.train_dataloader = _EmptyDataLoader(batch_size=1, steps_per_epoch=steps)
        self.weight_update_meta = transfer or WeightUpdateMeta(
            type="disk", path=str(registry / "weights" / "weight_update")
        )
        self.ref = self.critic = self.teacher = self.eval_rollout = self.valid_dataloader = None
        self.mopd_execution_plan = self.recover_info = None
        self._should_offload_actor = self._should_offload_rollout = False
        self.saver = self  # Local synchronous checkpoints have no outstanding staging.
        self.replicas = []
        self.router = None
        self.updates = list(history)

    def maybe_wait_for_staging(self):
        pass

    def _evaluate_before_train(self, **kwargs):
        return False

    def _save_perf_tracer(self, step):
        pass

    def _update_weights_and_publish_version(self, meta, new_version):
        revision = self.initial_revision + meta.version
        previous = active_binding(self.registry)
        if new_version != meta.version or revision != previous["revision"] + 1:
            raise ValueError("PPOTrainer step does not match the next policy revision")
        stats = self.actor.step_stats
        started_ns = time.time_ns()
        after = digest_trainable(self.actor.model)
        if (
            not stats
            or not stats["update_successful"]
            or not math.isfinite(stats["grad_norm"])
            or stats["grad_norm"] <= 0
            or after == self.actor.loaded_digest
        ):
            raise ValueError(f"PPOTrainer did not make a valid parameter update: {stats}")
        training = self.actor.training_record
        if training["lag"] != policy_lag(previous["revision"], training["behavior_revision"]):
            raise ValueError("Behavior revision changed between consumption and update")
        training["actor_digest_started_ns"] = started_ns
        training["actor_digest_finished_ns"] = time.time_ns()
        directory = self.output / "checkpoints" / f"v{revision}"
        rank_info = self.ranks.gather(
            dict(
                rank=self.ranks.rank,
                microbatches=training["microbatches"],
                response_tokens=self.actor.rank_tokens,
                input_tokens=self.actor.rank_input_tokens,
                peak_mib=torch.cuda.max_memory_allocated() / 2**20,
                phases=self.actor.phase_clock.report(),
                removed_input_hooks=self.actor.removed_input_hooks,
                seconds=(training["optimizer_finished_ns"] - training["training_started_ns"]) / 1e9,
            )
        )
        if sum(lane["response_tokens"] for lane in rank_info) != training["masks"]["trained_tokens"]:
            raise RuntimeError("Supervised tokens were duplicated or lost when splitting a group")
        training["ranks"] = rank_info
        self.ranks.primary(lambda: directory.mkdir(parents=True))
        checkpoint = directory / ("model" if self.full else "adapter")
        training["checkpoint_started_ns"] = time.time_ns()
        self.actor.save(SaveLoadMeta(str(checkpoint), "hf", with_optim=True, processor=self.processor))
        rng = self.ranks.gather(save_rng(checkpoint, self.ranks.rank))
        rng_digest = rng[0] if self.ranks.world == 1 else rng
        training["checkpoint_written_ns"] = time.time_ns()

        def checkpoint_receipt():
            sync_checkpoint(checkpoint)
            if self.full and self.overlap_checkpoint:
                with ThreadPoolExecutor(max_workers=1) as reader:
                    future = reader.submit(full_model_digest, checkpoint)
                    fingerprints = optimizer_fingerprints(checkpoint, parallel=True)
                    hf_digest = future.result()
            else:
                fingerprints = optimizer_fingerprints(checkpoint)
                if self.full:
                    hf_digest = full_model_digest(checkpoint)
            if len(fingerprints) != self.ranks.world + 1:
                raise RuntimeError("Expected optimizer state on each rank and one shared scheduler")
            record = {
                **training,
                "optimizer": stats,
                "parameter_sha256_before": previous["weight_sha256"],
                "parameter_sha256_after": after,
                "source_revision": revision - 1,
                "checkpoint_verified_ns": time.time_ns(),
                "exported_optimizer_sha256": fingerprints,
                "rng_sha256": rng_digest,
                "update_steps": 1,
            }
            if self.full:
                record.update(
                    actor_sha256_before=self.actor.loaded_digest,
                    actor_sha256_after=after,
                    parameter_sha256_after=hf_digest,
                    digest_scheme="hf-safetensors-v1",
                )
            return record

        if self.full:
            # Only immutable CPU files are read concurrently with the GPU
            # broadcast. Failure leaves the previous active pointer untouched.
            if self.overlap_checkpoint:
                with ThreadPoolExecutor(max_workers=1) as pool:
                    pending = pool.submit(checkpoint_receipt) if self.ranks.leader else None
                    self._publish_in_place(meta, revision, lambda: pending.result(), checkpoint)
            else:
                record = self.ranks.primary(checkpoint_receipt)
                self._publish_in_place(meta, revision, lambda: record, checkpoint)
            self.actor.loaded_digest = after
            return
        record = self.ranks.primary(checkpoint_receipt)
        self.actor.loaded_digest = after
        if not self.ranks.leader:
            # AReaL's disk exporter gathers FSDP tensors on every rank. Only
            # rank zero sends the HTTP request and advances the registry.
            transfer = disk_update(self.registry, revision)
            self.actor.connect_engine(self.engine, transfer)
            self.actor.update_weights(transfer)
            self.actor.set_version(revision)
            self.updates.append(self.ranks.broadcast())
            return

        def prepare_commit(publication):
            # Do not let collectors see a revision until every replica confirms it.
            for replica in self.replicas:
                restore_served_binding(replica, publication["active"])
            if self.router:
                active = publication["active"]
                for port in self.router.services:
                    self.router.admit(port, active["alias"], active["weight_sha256"])
            store_json(directory / "native-update.json", {**record, "publication": publication})

        publication = publish_native(
            self.actor,
            endpoint=self.endpoint,
            registry=self.registry,
            revision=revision,
            digest=after,
            rollout=self.engine,
            prepare_commit=prepare_commit,
        )
        self.updates.append(self.ranks.broadcast({**record, "publication": publication}))

    def _publish_in_place(self, meta, revision, receipt, checkpoint):
        """Keep a failed transfer fenced until recovery launches fresh serving processes."""
        marker = self.registry / "updating.json"

        def fence():
            old = validate_full_publication(self.registry, revision, self.actor.get_version())
            self.router.retire(old["alias"], old["weight_sha256"])
            store_json(
                marker,
                {"previous": old, "target_revision": revision, "started_ns": time.time_ns()},
                immutable=True,
            )
            return old

        previous = self.ranks.primary(fence)
        started = time.time_ns()
        self.actor.update_weights(meta.with_version(revision))
        self.ranks.barrier()
        finished = time.time_ns()
        self.actor.set_version(revision)

        def commit():
            record = receipt()
            self.engine.set_version(revision)
            timing = dict(
                self.rollout.timings,
                publish_started_ns=started,
                overlap_checkpoint=self.overlap_checkpoint,
                sync_started_ns=started,
                sync_finished_ns=finished,
            )

            def stage(publication):
                store_json(
                    checkpoint.parent / "native-update.json",
                    {**record, "publication": publication},
                    immutable=True,
                )

            publication = commit_full_publication(
                self.registry,
                revision,
                record["parameter_sha256_after"],
                old=previous,
                timing=timing,
                router=self.router,
                ports=self.router.services,
                checkpoint=checkpoint,
                prepare_commit=stage,
            )
            marker.unlink()
            return {**record, "publication": publication}

        self.updates.append(self.ranks.primary(commit))

    def _save_training_state(self, **kwargs):
        if self.ranks.leader and self.updates:
            store_json(
                self.output / "progress.json",
                {
                    "committed_steps": len(self.updates),
                    "revision": self.updates[-1]["publication"]["active"]["revision"],
                },
            )

    def _export_and_commit_stats(self, epoch, epoch_step, global_step, actor_stats_before_exchange=None):
        stats = self.actor.export_stats()
        if not self.ranks.leader:
            return
        result = {"epoch": epoch, "epoch_step": epoch_step, "global_step": global_step, "metrics": stats}
        store_json(
            self.output / "checkpoints" / f"v{self.initial_revision + global_step + 1}" / "stats.json", result
        )


def run_training(
    args, journal, *, backend_factory=None, policy_context=serve_policy, runtime_keys=(), ranks=ActorGroup()
):
    seed = getattr(args, "seed", None)
    torch.manual_seed(812 if seed is None else seed)
    if seed is not None:
        import random
        import numpy as np

        random.seed(seed)
        np.random.seed(seed)
    args.workers = len(args.render_gpus)
    settings = read_json(args.config) if args.config else {}
    transient = {
        "resume",
        "workers",
        "profile_gpu",
        "parallel_replicas",
        "replica_gpus",
        "policy_gpu",
        "render_gpus",
        "port",
        "memory_fraction",
        *runtime_keys,
    }
    configuration = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
        if key not in transient
    }
    # Preserve compatibility with pre-option journals using the old defaults.
    if seed is None:
        configuration.pop("seed", None)
    if getattr(args, "lr", None) == 2e-5:
        configuration.pop("lr", None)
    if getattr(args, "calls_per_microbatch", None) == 1:
        configuration.pop("calls_per_microbatch", None)
    if getattr(args, "train_config", None) is None:
        configuration.pop("train_config", None)
    if not args.backend_options:
        configuration.pop("backend_options")
    configuration["deployment"] = settings
    if ranks.world > 1:
        configuration["actor_world_size"] = ranks.world
    model_config = AutoConfig.from_pretrained(args.model, local_files_only=True)
    from roboareal.parameterization import resolve_training_spec

    spec = resolve_training_spec(getattr(args, "train_config", None), model_config)
    full = spec.method == "full"
    if full and (
        getattr(args, "replica_gpus", []) or (args.backend_options or {}).get("provider", "vllm") != "vllm"
    ):
        raise ValueError("Full training requires one vLLM replica")
    registry, traces = journal.registry, args.output / "policy-traces"
    # The original input checkpoint can seed a run even if its active registry later advances.
    base = read_json(args.initial / "native-update.json")
    if full and base.get("digest_scheme") != "hf-safetensors-v1":
        raise ValueError("Full initialization requires a portable HF weight receipt")
    if args.resume and (args.output / "run.json").exists():
        saved = read_json(args.output / "run.json")["configuration"]
        for name in ("lr", "calls_per_microbatch"):
            if name in saved:
                configuration[name] = getattr(args, name)
        initial, old, history = ranks.primary(lambda: journal.recover(configuration))
    else:
        start = base["source_revision"] + 1
        source = Path(args.model) if full else args.initial / "adapter"
        old = initial = make_binding(
            f"roboareal-v{start}", start, base["parameter_sha256_after"], source, kind=spec.method
        )
        digest = full_model_digest if full else adapter_digest
        if ranks.primary(lambda: digest(source)) != initial["weight_sha256"]:
            raise ValueError("Initial checkpoint does not match its digest")
        ranks.primary(lambda: journal.initialize(initial, configuration))
        history = []
    if weight_kind(old) != spec.method:
        raise ValueError("Requested parameterization changed during resume")
    if len(history) >= args.steps and (args.output / "result.json").exists():
        result = read_json(args.output / "result.json")
        if result["final"] != old or len(result["updates"]) != len(history):
            raise ValueError("Result does not match the committed checkpoint chain")
        return
    if len(history) > args.steps:
        raise ValueError("Run has more committed updates than the requested training horizon")
    revision = old["revision"]
    weights = (
        weight_path(old) if full else (journal.checkpoint(revision) if history else args.initial) / "adapter"
    )
    previous = history[-1] if history else base
    if full:
        if args.resume and ranks.primary(lambda: full_model_digest(weights)) != old["weight_sha256"]:
            raise ValueError("The model does not match the committed HF digest")
    elif (
        adapter_digest(weights) != old["weight_sha256"]
        or adapter_digest(weight_path(old)) != old["weight_sha256"]
    ):
        raise ValueError("The current checkpoint and served adapter do not match the journal")
    optimizer_state = previous.get("exported_optimizer_sha256")
    if optimizer_state and ranks.primary(lambda: optimizer_fingerprints(weights)) != optimizer_state:
        raise ValueError("Initial optimizer checkpoint does not match its digest")
    traces.mkdir(exist_ok=True)
    pending, next_group = ranks.primary(
        lambda: journal.backlog({row["group"] for row in history}, revision, args.max_lag, resident_only=full)
    )
    completed = [group for group in pending if (journal.groups / f"{group:04d}" / "rollouts.json").exists()]
    if ranks.leader:
        store_json(
            args.output / f"startup-{time.time_ns()}.json",
            {
                "revision": revision,
                "committed_steps": len(history),
                "pending_groups": pending,
                "ready_groups": completed,
                "workers": args.workers,
                "actor_world_size": ranks.world,
                "memory_fraction": args.memory_fraction,
            },
        )
    if backend_factory is None:
        module, name = args.environment.split(":", 1)
        backend_factory = getattr(importlib.import_module(module), name)
    from roboareal.inference.router import ReplicaPool

    replicas = getattr(args, "replica_gpus", [])
    ports = [args.port + j for j in range(len(replicas) + 1)]
    endpoints = [f"http://127.0.0.1:{port}" for port in ports]
    args.router = ReplicaPool(ports, probe_after_s=(args.backend_options or {}).get("probe_after_s", 15.0))
    backend = backend_factory(args, settings, traces) if ranks.leader else None
    args.processor_cache = (args.backend_options or {}).get("processor_cache_gb", 0)
    args.max_sequences = (args.backend_options or {}).get("max_sequences", 0)
    train_cfg = actor_config(
        str(weights) if full else args.model,
        model_config,
        args.output,
        args.group_size * args.turn_limit,
        lr=getattr(args, "lr", 2e-5),
        spec=spec,
        world_size=ranks.world,
        use_decoupled_loss=True,
        rejection_sampling=RejectionSamplingConfig(action="clamp", lower=0.25, upper=4.0),
    )
    if (args.backend_options or {}).get("skip_zero", False):
        train_cfg.kl_ctl = 0.0
    opts = args.backend_options or {}
    proxy = opts.get("provider") == "areal-sglang"
    if proxy and (replicas or not ranks.primary(lambda: hasattr(backend, "connect_engine"))):
        raise ValueError("The AReaL proxy requires a single server and a compatible external agent")
    inference_cfg = engine_config(
        args,
        full=full,
        experiment=train_cfg.experiment_name,
        trial=train_cfg.trial_name,
        concurrency=ranks.primary(
            lambda: getattr(backend, "concurrency", max(1, args.workers // args.group_size))
        ),
    )
    steps = args.steps - len(history)
    config = (
        PPOConfig(
            actor=train_cfg,
            rollout=inference_cfg,
            dynamic_bs=True,
            **({"seed": seed} if seed is not None else {}),
            total_train_epochs=1,
            total_train_steps=steps,
        )
        if steps
        else None
    )
    endpoint = f"http://127.0.0.1:{args.port}"
    with ExitStack() as stack:
        if ranks.leader and getattr(args, "profile_gpu", False):
            devices = {*map(int, os.environ["CUDA_VISIBLE_DEVICES"].split(",")), args.policy_gpu, *replicas}
            if not args.worker_host:
                devices.update(args.render_gpus)
            devices.update(getattr(backend, "service_gpus", ()))
            stack.enter_context(device_samples(args.output.with_suffix(".gpu"), devices))
        if getattr(backend, "close", None):
            stack.callback(backend.close)
        if ranks.leader:
            # vLLM owns a separate rank-0 group. Its launcher must not see torchrun's rendezvous.
            rank_env = {key: os.environ.pop(key) for key in distributed_launch_keys(os.environ)}
            try:
                logs = args.output / "sessions" / str(time.time_ns())
                logs.mkdir(parents=True)
                contexts = [policy_context(args, logs, traces, registry, old)]
                for gpu, port in zip(replicas, ports[1:], strict=True):
                    peer = copy(args)
                    peer.policy_gpu, peer.port = gpu, port
                    folder = logs / f"replica-{gpu}"
                    folder.mkdir()
                    contexts.append(policy_context(peer, folder, traces, registry, old))
                if len(contexts) > 1 and getattr(args, "parallel_replicas", False):
                    from roboareal.inference.services import start_together

                    stack.enter_context(start_together(contexts))
                else:
                    for context in contexts:
                        stack.enter_context(context)
            finally:
                os.environ.update(rank_env)
            bindings = {}
            for group in pending:
                if group not in completed:
                    entry = read_json(journal.groups / f"{group:04d}" / "admission.json")["policy"]
                    if entry["revision"] != revision:
                        bindings[entry["alias"]] = entry
            if history and not full and hasattr(backend, "evaluate_versions"):
                for entry in [initial] + [r["publication"]["active"] for r in history[:-1]]:
                    bindings[entry["alias"]] = entry
            for entry in bindings.values():
                for service in endpoints:
                    restore_served_binding(service, entry, sglang=proxy)
            for entry in [old, *bindings.values()]:
                for port in ports:
                    args.router.admit(port, entry["alias"], entry["weight_sha256"])
        ranks.barrier()
        if steps == 0:

            def finish_evaluation():
                if getattr(backend, "evaluate_versions", None):
                    backend.evaluate_versions(initial, history)
                store_json(
                    args.output / "result.json",
                    {
                        "updates": history,
                        "initial": initial,
                        "final": old,
                        "status": "completed",
                        "target_updates": args.steps,
                        "optimizer_restored": None,
                        "rng_restored": None,
                    },
                )

            ranks.primary(finish_evaluation)
            return
        actor = AgentActor(train_cfg)
        actor.ranks = ranks
        actor.response_logits = bool((args.backend_options or {}).get("response_logits", False))
        actor.train_spec = spec
        actor.frozen_inputs = (args.backend_options or {}).get("frozen_inputs", False)
        if type(actor.frozen_inputs) is not bool or (actor.frozen_inputs and spec.method != "lora"):
            raise ValueError("frozen_inputs is a boolean optimization for LoRA only")
        actor.calls_per_microbatch = getattr(args, "calls_per_microbatch", 1)
        actor.packing_checked = False
        actor.skip_zero = bool((args.backend_options or {}).get("skip_zero", False))
        if actor.skip_zero and (
            getattr(train_cfg, "entropy_coeff", 0.0) or getattr(train_cfg, "kl_ctl", 0.0)
        ):
            raise ValueError("Zero-advantage pruning requires a policy-only objective")
        actor.create_process_group(parallel_strategy=ModelAllocation.from_str(train_cfg.backend).parallel)
        try:
            tokens = args.group_size * args.turn_limit
            # Rebuilding a LambdaLR with only the remaining steps would change its
            # decay curve even after loading the original last_epoch.
            actor.initialize(
                None,
                FinetuneSpec(total_train_epochs=1, dataset_size=tokens * args.steps, train_batch_size=tokens),
            )
            processor = None
            if full:
                if ranks.leader:
                    from transformers import AutoProcessor

                    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
            else:
                load_served_adapter(actor.model, weights)
            actor.set_version(revision)
            actor.loaded_digest = digest_trainable(actor.model)
            expected = previous.get("actor_sha256_after") if full else old["weight_sha256"]
            if expected is not None and expected != actor.loaded_digest:
                raise ValueError("Actor failed to load the initial served checkpoint")
            if optimizer_state:
                actor._load_optimizer_state(str(weights))
                actor._load_lr_scheduler_state(str(weights))
            with ExitStack() as resources:
                rollout = pool = None
                if ranks.leader:
                    pool = resources.enter_context(
                        ThreadPoolExecutor(max_workers=getattr(backend, "workers", args.workers))
                    )
                    rollout = resources.enter_context(
                        native_rollout(
                            endpoint, registry, inference_cfg, keep_requests=not full, full_weight=full
                        )
                    )
                    rollout.set_version(revision)
                    if hasattr(backend, "connect_engine"):
                        backend.connect_engine(rollout, resources, actor.model_config.image_token_id)
                    manager = rollout.workflow_executor.staleness_manager
                    manager.on_version_recovered(revision)
                else:
                    rollout = ranks
                # prepare_batch runs before PPOTrainer's first weight update.
                transfer = full_weight_update_meta(opts.get("weight_chunk_mb", 512)) if full else None
                actor.connect_engine(
                    rollout, transfer or WeightUpdateMeta(type="disk", path=str(registry / "weights"))
                )
                workflow = RolloutGroups(
                    args, registry, pool, backend=backend, backlog=(pending, next_group), budget=steps
                )
                if hasattr(backend, "bind_capacity"):
                    backend.bind_capacity(workflow.has_capacity)
                trainer = AgentTrainer(
                    config,
                    actor,
                    rollout,
                    endpoint,
                    registry,
                    args.output,
                    steps,
                    revision,
                    history,
                    ranks=ranks,
                    workflow=workflow,
                    transfer=transfer,
                    processor=processor,
                    overlap_checkpoint=opts.get("overlap_checkpoint", False),
                )
                trainer.replicas = endpoints[1:]
                trainer.router = args.router
                if previous.get("rng_sha256"):
                    rng = previous["rng_sha256"]
                    if (isinstance(rng, list) and len(rng) != ranks.world) or (
                        not isinstance(rng, list) and ranks.world > 1
                    ):
                        raise ValueError("Training RNG requires the same number of actor ranks")
                    restore_rng(weights, rng[ranks.rank] if isinstance(rng, list) else rng, ranks.rank)
                status = "completed"
                try:
                    trainer.train(workflow=workflow, dynamic_filter_fn=workflow.accept)
                except SamplingBudgetReached:
                    status = "budget_exhausted"
                    print(
                        f"Sampling budget exhausted after {len(trainer.updates)}/{args.steps} updates",
                        flush=True,
                    )
                finally:
                    workflow.stopping.set()
                final = active_binding(registry)
                if (status == "completed" and len(trainer.updates) != args.steps) or final[
                    "revision"
                ] != initial["revision"] + len(trainer.updates):
                    raise RuntimeError("PPOTrainer exited without committing all updates")

                def evaluate():
                    if trainer.updates and getattr(backend, "evaluate_versions", None):
                        backend.evaluate_versions(initial, trainer.updates)

                ranks.primary(evaluate)
        finally:
            # PyTorch finalizes XCCL communicators collectively. Release the
            # inference peer before the training engine waits for its shutdown.
            try:
                if full:
                    stack.close()
            finally:
                actor.destroy()
    if not ranks.leader:
        return
    store_json(args.output / "routing.json", args.router.services)
    store_json(
        args.output / "result.json",
        {
            "updates": trainer.updates,
            "initial": initial,
            "final": final,
            "status": status,
            "target_updates": args.steps,
            "optimizer_restored": bool(optimizer_state),
            "rng_restored": bool(previous.get("rng_sha256")),
        },
    )
