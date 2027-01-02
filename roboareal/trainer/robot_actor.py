"""AReaL v1 FSDP extension for variable-length, multi-call robot episodes."""

import json
import logging
import math
from pathlib import Path
import re
import time

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from areal import PPOTrainer
from areal.api.io_struct import WeightUpdateMeta
from areal.engine.fsdp_engine import FSDPPPOActor
from areal.engine.fsdp_utils.checkpoint import DCPState
from areal.infra.scheduler.local import LocalScheduler
from areal.trainer.ppo.actor import PPOActorController
from areal.utils.data import MicroBatchList

from roboareal.backends.publication import adapter_digest, store_json
from roboareal.rollout.consumption import ReadyGroups, group_ticket
from roboareal.rollout.groups import reject_ready_group
from roboareal.rollout.ledger import Ledger
from roboareal.rollout.policies import archive_policy
from roboareal.rollout.prefixes import prefix_counts
from roboareal.trajectory import group_advantages
from .frozen import install_lora
from .logprob_parity import TrainingLogprobs, check_logprobs, maxima
from .partition import order_modalities
from .response_logits import ResponseLogits
from .sglang import verify_replicas


def adapter_receipt(update_path, revision):
    return Path(update_path).parent / f"weight_update_v{revision}.robot.json"


def read_adapter_record(update_path, revision):
    return json.loads(adapter_receipt(update_path, revision).read_text(encoding="utf-8"))


def record_adapter(path, update_path, revision):
    # AReaL deletes the disk transport directory after loading. Record its
    # digest next to it before allowing the worker to signal publication.
    dest = adapter_receipt(update_path, revision)
    record = dict(revision=revision, weight_sha256=adapter_digest(Path(path)))
    try:
        store_json(dest, record, immutable=True)
    except FileExistsError:
        if json.loads(dest.read_text(encoding="utf-8")) != record:
            raise ValueError(f"Different LoRA weights for existing revision {revision}") from None


def _local_advantages(data, version, max_lag):
    batches = []
    tokens = episodes = 0
    for item in data:
        group = item["rollout_group"].validate_rows(len(item["input_ids"]))
        scores = group_advantages(list(group.rewards))
        raw = item["loss_mask"].bool()
        if raw[:, 0].any() or (raw & ~item["attention_mask"].bool()).any() or not raw.any(dim=1).all():
            raise ValueError("Invalid robot response boundary")
        versions = item["versions"][raw].unique()
        if versions.numel() != 1 or not 0 <= version - int(versions.item()) <= max_lag:
            raise ValueError("Mixed, stale or future robot policy at consumption")
        if "robot_dispatch" in item and group_ticket(item)[1] != int(versions.item()):
            raise ValueError("Dispatch identity disagrees with the sampled token versions")
        mask = raw.float().roll(-1, dims=-1)
        counts = mask.sum(1).split(group.row_counts)
        weights = [score / float(count.sum()) for score, count in zip(scores, counts, strict=True)]
        per_row = mask.new_tensor(
            [w for w, n in zip(weights, group.row_counts, strict=True) for _ in range(n)]
        )
        rewards = mask.new_tensor(
            [r for r, n in zip(group.rewards, group.row_counts, strict=True) for _ in range(n)]
        )
        logp = item["logprobs"].roll(-1, dims=-1) * mask
        if not torch.isfinite(logp).all():
            raise ValueError("Non-finite behavior log probabilities")
        parity = None
        if item.get("prox_logp") is not None:
            prox = item["prox_logp"].to(logp.device).reshape_as(logp)
            delta = (prox - logp)[mask.bool()].abs().float()
            parity = check_logprobs(delta, current=int(versions.item()) == version)
        batches.append(
            dict(
                item,
                input_token_loss_mask=raw,
                loss_mask=mask,
                logprobs=logp,
                rewards=rewards,
                advantages=mask * per_row[:, None],
                tot_rewards=mask * rewards[:, None],
                kl_rewards=torch.zeros_like(mask),
            )
        )
        if parity is not None:
            batches[-1]["robot_logp_stats"] = parity
        tokens += int(mask.sum())
        episodes += len(scores)
    if not episodes:
        raise ValueError("Empty robot data-parallel shard")
    return batches, tokens, episodes


def episode_advantages(data, version, max_lag, cpu_group=None):
    """Match native.training_batch over the *global* set of selected responses."""
    error = None
    try:
        batches, tokens, episodes = _local_advantages(data, version, max_lag)
    except Exception as exc:
        if cpu_group is None:
            raise
        # Never leave other ranks blocked in the denominator reduction.
        error = exc
        batches, tokens, episodes = [], 0, 0
    totals = torch.tensor([tokens, episodes, int(error is not None)], dtype=torch.long, device="cpu")
    if cpu_group is not None:
        dist.all_reduce(totals, group=cpu_group)
    if totals[2]:
        if error is not None:
            raise error
        raise ValueError("Another actor rank rejected the robot batch")
    for batch in batches:
        batch["advantages"].mul_(int(totals[0]) / int(totals[1]))
    return batches


def batch_receipt(batches, version, cpu_group, *, packed=False):
    """Every group of one update across data-parallel ranks. Removes the identities
    from the batches so that only model inputs reach packing and the loss."""
    local, error = [], None
    try:
        for batch in batches:
            token, revision = group_ticket(batch)
            del batch["robot_dispatch"]
            counts = prefix_counts(batch) if packed else dict(calls=len(batch["input_ids"]))
            local.append(
                dict(
                    dispatch=token,
                    revision=revision,
                    episodes=len(batch["rollout_group"].rewards),
                    parity=batch.pop("robot_logp_stats", None),
                    **counts,
                    input_tokens=int(batch["attention_mask"].sum()),
                    tokens=int(batch["loss_mask"].sum()),
                )
            )
    except (KeyError, TypeError, ValueError, RuntimeError) as exc:
        # Join the gather first. Raising here would leave the other ranks blocked.
        local, error = None, exc
    shards = [None] * dist.get_world_size(cpu_group)
    dist.all_gather_object(shards, local, group=cpu_group)
    if any(shard is None for shard in shards):
        raise ValueError("An actor rank received a group without a valid identity") from error
    groups = [dict(row, rank=rank) for rank, shard in enumerate(shards) for row in shard]
    if len({row["dispatch"] for row in groups}) != len(groups):
        raise ValueError("Actor ranks received the same robot group")
    receipt = dict(
        version=version,
        revision=version + 1,
        groups=groups,
        batch_ns=time.time_ns(),
        rank_tokens=[sum(row["tokens"] for row in shard) for shard in shards],
    )
    pairs = [row.pop("parity") for row in groups]
    if any(pair is not None for pair in pairs):
        if any(
            (pair is not None) != (row["revision"] == version)
            for pair, row in zip(pairs, groups, strict=True)
        ):
            raise ValueError("Incomplete current-policy probability checks")
        receipt["logp_error"] = maxima(pairs)
    return receipt


def update_applied(stats):
    """AReaL skips the optimizer on a non-finite gradient but still advances the version."""
    norm = float(stats["grad_norm"])
    return bool(stats["update_successful"]) and math.isfinite(norm) and norm > 0


def lockstep(layout, cpu_group, device):
    """Equalize visual and text forwards without changing loss or output order.

    Called after AReaL computes total loss weight. Extra forwards participate in
    sharded collectives only. Reuse a local real input whenever possible.
    """
    parts = [[], []]
    for item in layout:
        parts[int("pixel_values" in item.padded_mb)].append(item)
    sizes = [None] * dist.get_world_size(cpu_group)
    dist.all_gather_object(sizes, tuple(map(len, parts)), group=cpu_group)
    if len(set(sizes)) == 1:
        return layout, None
    items, active = [], []
    for kind, local in enumerate(parts):
        counts = [s[kind] for s in sizes]
        target = max(counts)
        if not target:
            continue
        example = min(local, key=lambda x: x.padded_mb["input_ids"].numel()) if local else None
        if min(counts) == 0:
            src = next(i for i, count in enumerate(counts) if count)
            payload = [example.to("cpu") if dist.get_rank(cpu_group) == src else None]
            dist.broadcast_object_list(payload, src=dist.get_global_rank(cpu_group, src), group=cpu_group)
            if not local:
                example = payload[0].to(device)
        extra = target - len(local)
        items.extend(local + [example] * extra)
        active.extend([True] * len(local) + [False] * extra)
    return MicroBatchList(
        data=layout.data,
        mb_spec=layout.mb_spec,
        mbs=[i.orig_mb for i in items],
        padded_mbs=[i.padded_mb for i in items],
        padding_lengths=[i.padding_length for i in items],
        group_lens=[i.padded_mb["input_ids"].numel() for i in items],
        padded_to_lengths=[i.padded_to_length for i in items],
        old_cu_seqlens_list=[i.old_cu_seqlens for i in items],
    ), iter(active)


class _LoRARecoveryState(DCPState):
    """Keep AReaL's sharded optimizer and all buffers, omit frozen parameters.

    The controller checks the base model manifest before restarting a trial.
    DCP calls state_dict on each rank to obtain its load destinations. Keep
    the omitted local tensors for AReaL's strict load without gathering them.
    """

    def state_dict(self):
        state = super().state_dict()
        model = state["model"]
        # Qwen ties the embedding and LM head. Both names occur in a checkpoint.
        self._frozen = {
            name: model.pop(name)
            for name, param in self.model.named_parameters(remove_duplicate=False)
            if not param.requires_grad and name in model
        }
        return state

    def load_state_dict(self, state_dict):
        super().load_state_dict({**state_dict, "model": {**self._frozen, **state_dict["model"]}})


class RobotActor(ResponseLogits, FSDPPPOActor):
    response_logits = True
    removed_input_hooks = 0
    _training_logprobs = None
    ledger = receipt = trial = None

    @property
    def cpu_model_parallel_group(self):
        # AReaL's resolve_broadcast_target uses this mirror while the actor is
        # offloaded. A CUDA broadcast would access the suspended allocator,
        # even for control RPCs such as connect_engine. Only on one rank is
        # the existing world Gloo group necessarily the right MP group.
        return self.cpu_group if getattr(self, "world_size", None) == 1 else None

    def offload(self):
        # PPOTrainer 2.1.1 offloads the actor before launching SGLang and
        # again when applying its initial policy. TMS aborts the process on
        # a second pause. On one rank there is no collective left to join.
        if self.world_size == 1 and self.is_offload:
            return
        return super().offload()

    def destroy(self):
        # PPOTrainer destroys the rollout worker first. Restore the paused
        # allocation before FSDP frees its tensors, otherwise TMS tries to
        # release unmapped CUDA storage and aborts the actor process.
        if getattr(self, "is_offload", False) and self.world_size == 1:
            self.onload()
        return super().destroy()

    def _save_to_dcp(self, path, with_optim):
        if not (self.config.use_lora and with_optim):
            return super()._save_to_dcp(path, with_optim)
        dcp.save({"dcp": _LoRARecoveryState(self.model, self.optimizer)}, checkpoint_id=path)

    def _load_from_dcp(self, path, with_optim):
        if not (self.config.use_lora and with_optim):
            return super()._load_from_dcp(path, with_optim)
        dcp.load({"dcp": _LoRARecoveryState(self.model, self.optimizer)}, checkpoint_id=path)

    def _apply_peft_wrapper(self):
        names = [name for name, module in self.model.named_modules() if isinstance(module, torch.nn.Linear)]
        for target in self.config.target_modules:
            if sum(n == target or n.endswith("." + target) for n in names) != 1:
                raise ValueError(f"Expected exactly one LoRA projection matching {target}")
        if getattr(self.config, "frozen_inputs", False):
            result, self.removed_input_hooks = install_lora(self.model, super()._apply_peft_wrapper)
            self.logger.info(f"Removed {self.removed_input_hooks} input gradient hooks for LoRA")
            return result
        return super()._apply_peft_wrapper()

    def _save_lora_to_hf(self, path):
        super()._save_lora_to_hf(path)
        match = re.fullmatch(r"weight_update_v(\d+)", Path(path).name)
        if match and dist.get_rank() == 0:
            record_adapter(path, path, int(match[1]))
            # Recovery republishes a revision before the first batch. The
            # interrupted launch has already archived that policy.
            if self.trial is not None:
                archive_policy(self.trial, path, **read_adapter_record(path, int(match[1])))

    def _prepare_mb_list(self, input_, **kwargs):
        # One sequence per microbatch isolates Qwen3.5 recurrent state.
        spec = self.config.mb_spec
        old = spec.n_mbs
        try:
            spec.n_mbs = len(input_["input_ids"])
            return order_modalities(super()._prepare_mb_list(input_, **kwargs))
        finally:
            spec.n_mbs = old

    def _prepare_mb_inputs(self, mb_item):
        inputs, ctx = super()._prepare_mb_inputs(mb_item)
        # AReaL 2.1.1 supplies linear text positions for Qwen3.5, bypassing
        # Transformers' multimodal RoPE. Each microbatch holds one complete
        # call, so the model can derive positions from its image grids.
        positions = inputs.get("position_ids")
        if (
            self.model_config.model_type in ("qwen3_5", "qwen3_5_moe")
            and inputs.get("image_grid_thw") is not None
            and positions is not None
            and positions.ndim == 2
        ):
            if inputs.get("mm_token_type_ids") is None:
                raise ValueError("Qwen3.5 image calls require multimodal token types")
            inputs.pop("position_ids")
        return inputs, ctx

    def forward_backward_batch(self, mb_list, process_output_fn, forward_only=False):
        work, active = lockstep(mb_list, self.cpu_group, self.device)

        def process(logits, ctx):
            if active is None or next(active):
                return process_output_fn(logits, ctx)
            return None if forward_only else logits.mean() * 0.0

        return super().forward_backward_batch(work, process, forward_only=forward_only)

    def compute_logp(self, data):
        # The upstream workflow emits token-aligned masks. Projection selects
        # the *preceding* hidden state, including during proximal recomputation.
        rows = [
            dict(
                item,
                input_token_loss_mask=item["loss_mask"].bool(),
                loss_mask=item["loss_mask"].roll(-1, dims=-1),
            )
            for item in data
        ]
        for row in rows:
            row.pop("robot_dispatch", None)
        return super().compute_logp(rows)

    def compute_advantages(self, data, *, max_lag, ledger):
        version = self.get_version()
        batches = episode_advantages(data, version, max_lag, self.cpu_group)
        self.receipt = batch_receipt(
            batches, version, self.cpu_group, packed=getattr(self.config, "pack_prefix_calls", False)
        )
        if dist.get_rank() == 0 and self.ledger is None:
            self.ledger = Ledger(Path(ledger), "learner", durable=True)
            self.trial = Path(ledger).parents[1]
        return batches

    def ppo_update(self, data):
        if self.config.should_compute_prox_logp():
            return super().ppo_update(data)
        audit = self._training_logprobs = TrainingLogprobs()
        try:
            return super().ppo_update(audit.label(data, self.get_version()))
        finally:
            self._training_logprobs = None

    def train_batch(self, input_, loss_fn, loss_weight_fn):
        if self._training_logprobs is not None:
            loss_fn = self._training_logprobs.wrap(loss_fn)
        return super().train_batch(input_, loss_fn, loss_weight_fn)

    def optimizer_step(self):
        receipt = self.receipt
        if receipt is None:
            raise RuntimeError("Expected one optimizer step per robot batch")
        if self._training_logprobs is not None:
            if pair := self._training_logprobs.verify(self.cpu_group):
                receipt["logp_error"] = pair
        if "logp_error" not in receipt and any(
            g["revision"] == receipt["version"] for g in receipt["groups"]
        ):
            raise ValueError("Missing current-policy probability checks")
        stats = super().optimizer_step()
        self.receipt = None
        applied = update_applied(stats)
        if self.ledger is not None:
            norm = float(stats["grad_norm"])
            self.ledger.append(
                "step", **receipt, applied=applied, grad_norm=norm if math.isfinite(norm) else None
            )
        if not applied:
            # Every rank sees the same reduced norm, so all of them stop here
            # instead of publishing unchanged weights as a new revision.
            raise ValueError(f"The robot update did not change the policy: {stats}")
        return stats


def _completed_groups(rollout):
    # A late rejection moves a group from accepted to rejected without completing it twice.
    stats = rollout.staleness_manager.get_stats()
    return stats.accepted + stats.rejected


class RobotController(PPOActorController):
    """Account for groups between AReaL's ready queue and the actor ranks."""

    ledger = learner_path = ready = None

    def connect_engine(self, rollout, meta):
        verify_replicas(rollout, meta.lora_name, 0, self.initial_adapter)
        return super().connect_engine(rollout, meta)

    def update_weights(self, meta):
        # Both the normal PPO loop and checkpoint recovery call this before
        # advancing the actor and rollout versions.
        result = super().update_weights(meta)
        verify_replicas(self.rollout, meta.lora_name, meta.version, meta.path)
        return result

    def prepare_batch(self, dataloader, *args, **kwargs):
        config = self.rollout.config
        if self.ready is None:
            self.ready = ReadyGroups(config.consumer_batch_size, config.max_head_offpolicyness)
        started, version, expired = time.time_ns(), self.get_version(), []
        fetch = super().prepare_batch

        def release(items):
            for item in items:
                reject_ready_group(self.rollout.staleness_manager)
            expired.extend(map(group_ticket, items))
            self.clear_batches(items)

        batch = self.ready.take(version, lambda: fetch(dataloader, *args, **kwargs), release)
        self.ledger.append(
            "batch",
            version=version,
            started_ns=started,
            held=len(self.ready.held),
            completed_groups=_completed_groups(self.rollout),
            groups=list(map(group_ticket, batch)),
            expired=expired,
        )
        return batch

    def compute_advantages(self, data):
        return super().compute_advantages(
            data, max_lag=self.rollout.config.max_head_offpolicyness, ledger=str(self.learner_path)
        )


class RobotTrainer(PPOTrainer):
    """Retain upstream scheduler, rollout controller, dispatch, update and recovery."""

    def __init__(self, config, *args, ledger, learner_path, **kwargs):
        # The upstream constructor creates the actor and exports revision zero.
        self.ledger, self.learner_path = ledger, learner_path
        try:
            super().__init__(config, *args, **kwargs)
        except (KeyboardInterrupt, SystemExit):
            # PPOTrainer already calls close() on ordinary exceptions.
            self.close()
            raise

    def close(self):
        try:
            super().close()
        finally:
            # A failed launch_server can leave a registered RPC worker before
            # PPOTrainer assigns self.rollout. Reap only this local scheduler's
            # remaining workers while its async cleanup can still run.
            scheduler = getattr(self, "scheduler", None)
            if isinstance(scheduler, LocalScheduler):
                try:
                    scheduler.delete_workers(reverse_order=True)
                except Exception:
                    logging.getLogger(__name__).exception("Failed to close local AReaL workers")

    def _create_train_engine(self, actor_config, alloc):
        actor = RobotController(train_engine=RobotActor, config=actor_config, scheduler=self.scheduler)
        actor.ledger, actor.learner_path = self.ledger, self.learner_path
        actor.create_process_group(parallel_strategy=alloc.parallel)
        return actor

    def _save_initial_lora_weights(self):
        path = super()._save_initial_lora_weights()
        self.actor.initial_adapter = path
        cfg = self.config
        update = WeightUpdateMeta.from_disk(cfg.experiment_name, cfg.trial_name, cfg.cluster.fileroot)
        record_adapter(path, update.path, 0)
        record = read_adapter_record(update.path, 0)
        archive_policy(Path(self.learner_path).parents[1], path, **record)
        self.ledger.append("initial", **record)
        return path

    def _update_weights_and_publish_version(self, meta, new_version):
        started = time.time_ns()
        completed = _completed_groups(self.rollout)
        result = super()._update_weights_and_publish_version(meta, new_version)
        # Reached only after every inference replica loaded the revision.
        stats = self.rollout.staleness_manager.get_stats()
        self.ledger.append(
            "published",
            started_ns=started,
            completed_before_publish=completed,
            **read_adapter_record(self.weight_update_meta.path, new_version),
            queue=dict(accepted=stats.accepted, rejected=stats.rejected, running=stats.running),
        )
        return result
