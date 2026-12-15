"""Model-call collation and Qwen LoRA operations shared by native trainers."""
import hashlib
from pathlib import Path
import re

import torch
from safetensors.torch import load_file
from torch.distributed.tensor import DTensor

from roboareal.trajectory import Turn, group_advantages

def optimizer_fingerprints(path, *, parallel=False):
    """Fingerprint the scheduler and every FSDP optimizer shard in a checkpoint."""
    path = Path(path)
    files = sorted(path.glob("optim_world_size_*_rank_*.pt"))
    scheduler = path / "lr_scheduler.pt"
    if not files or not scheduler.is_file():
        raise FileNotFoundError(f"Incomplete optimizer/scheduler checkpoint in {path}")
    def fingerprint(file):
        with file.open("rb") as stream:
            return file.name, hashlib.file_digest(stream, "sha256").hexdigest()
    if parallel and len(files) > 1:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=min(4, len(files))) as pool:
            return dict(pool.map(fingerprint, [scheduler, *files]))
    return dict(map(fingerprint, [scheduler, *files]))


def encode_turn(raw, image_token_id, policy_version):
    turn = Turn(tuple(raw["prompt_ids"]), tuple(raw["response_ids"]),
                tuple(raw["old_logps"]), raw["policy_version"])
    if turn.policy_version != policy_version:
        raise ValueError("Turn policy version does not match the manifest")
    ids = torch.tensor([turn.prompt_ids + turn.response_ids], dtype=torch.long)
    visual = ids.eq(image_token_id) if image_token_id is not None else torch.zeros_like(ids, dtype=torch.bool)
    spans = raw["vision_layout"].get("image", [])
    expected = torch.zeros_like(visual)
    for offset, length in spans:
        if offset < 0 or length < 1 or offset + length > len(turn.prompt_ids):
            raise ValueError("Recorded image span is outside of the actual prompt")
        if expected[:, offset:offset + length].any():
            raise ValueError("Image spans overlap")
        expected[:, offset:offset + length] = True
    if not torch.equal(expected, visual):
        raise ValueError("Recorded image spans disagree with token IDs")
    payload = raw["vision"]
    if (spans and set(payload) != {"pixel_values", "image_grid_thw"}) or (
            not spans and payload):
        raise ValueError("The recipe requires recorded Qwen image tensors")
    if spans and len(payload["image_grid_thw"]) != len(spans):
        raise ValueError("Image grid count does not match image spans")
    if raw.get("vision_refs") or raw.get("vision_ref"):
        pixels = payload["pixel_values"]
        grids = payload["image_grid_thw"].prod(dim=1).tolist()
        if not spans or sum(grids) != pixels.size(0) or any(
            grid <= 0 or grid % length or grid * spans[0][1] != grids[0] * length
            for grid, (_, length) in zip(grids, spans, strict=True)
        ):
            raise ValueError("Image grid sizes disagree with cached token layout")
    # AReaL's PPO actor consumes next-token positions after advantage preprocessing.
    mask = torch.tensor([turn.loss_mask], dtype=torch.float32).roll(-1, dims=-1)
    behavior = torch.zeros_like(mask)
    behavior[:, len(turn.prompt_ids) - 1:-1] = torch.tensor(turn.logprobs)
    batch = {
        "input_ids": ids, "attention_mask": torch.ones_like(ids, dtype=torch.bool),
        "loss_mask": mask, "logprobs": behavior, "mm_token_type_ids": visual.long(),
        "multi_modal_input": [payload],
    }
    return turn, batch


def training_batch(episodes, image_token_id, revision, *, alias=None, skip_zero=False):
    groups = {}
    for row in episodes:
        groups.setdefault(row["case"], []).append(row)
    advantages = {}
    for rows in groups.values():
        returns = [row["reward"] for row in rows]
        advantages.update(zip((row["identity"] for row in rows), group_advantages(returns), strict=True))
    if any("inclusion" in row for row in episodes):
        from roboareal.allocation import corrected_advantages
        advantages = corrected_advantages(episodes)
    if not any(advantages.values()):
        raise ValueError("No groups have a nonzero advantage")

    trace_stats = dict(turns=0, vision_turns=0, prompt_tokens=0, response_tokens=0,
                       context_tokens_in_loss=0, non_prefix_transitions=0, images=0, processor_hits=0)
    if alias is not None:
        trace_stats["provider_seconds"] = 0.0
    per_episode = []
    sampled_paths = set()
    for row in episodes:
        turns = []
        previous = ()
        for path in row["turns"]:
            if str(path) in sampled_paths:
                raise ValueError("A sampled response was counted twice across branches")
            sampled_paths.add(str(path))
            from roboareal.inference.features import load_trace
            raw = load_trace(path)
            if alias is not None and (raw.get("policy_revision"), raw.get("model_alias")) != (revision, alias):
                raise ValueError(f"Captured turn does not match the pinned rollout policy: {path}")
            if alias is not None:
                duration = raw["completed_at_ns"] - raw["captured_at_ns"]
                if duration < 0:
                    raise ValueError(f"Invalid provider timestamps: {path}")
                trace_stats["provider_seconds"] += duration / 10**9
            turn, batch = encode_turn(raw, image_token_id, row["policy_version"])
            turns.append(batch)
            trace_stats["turns"] += 1
            trace_stats["vision_turns"] += bool(raw["vision"])
            trace_stats["images"] += len(raw["vision_layout"].get("image", []))
            trace_stats["processor_hits"] += raw.get("processor_hits", int(raw.get("processor_hit", False)))
            trace_stats["prompt_tokens"] += len(turn.prompt_ids)
            trace_stats["response_tokens"] += len(turn.response_ids)
            trace_stats["context_tokens_in_loss"] += int(batch["loss_mask"][:, :len(turn.prompt_ids) - 1].sum())
            trace_stats["non_prefix_transitions"] += bool(previous) and turn.prompt_ids[:len(previous)] != previous
            previous = turn.prompt_ids
        if not turns:
            raise ValueError(f"No captured model calls for {row['identity']}")
        per_episode.append(turns)

    # With zero entropy/KL coefficients a zero-advantage pair contributes no
    # policy gradient. Preserve the original episode denominator after pruning.
    keep = [not skip_zero or advantages[row["identity"]] != 0. for row in episodes]
    retained = sum(int(turn["loss_mask"].sum()) for k, turns in zip(keep, per_episode, strict=True)
                   if k for turn in turns)
    trace_stats["trained_tokens"] = retained
    trace_stats["skipped_episodes"] = keep.count(False)
    flat = []
    for row, turns in zip(episodes, per_episode, strict=True):
        count = sum(int(turn["loss_mask"].sum()) for turn in turns)
        # Native token_mean with this multiplier recovers a mean of episode means.
        if skip_zero and advantages[row["identity"]] == 0.:
            continue
        weight = retained / (count * len(episodes))
        for batch in turns:
            mask = batch["loss_mask"]
            batch["advantages"] = mask * (advantages[row["identity"]] * weight)
            batch["rewards"] = torch.tensor([row["reward"]], dtype=torch.float32)
            batch["tot_rewards"] = mask * row["reward"]
            batch["kl_rewards"] = torch.zeros_like(mask)
            # AReaL logs version at target-token positions before shifting.
            batch["versions"] = torch.where(mask.roll(1, dims=-1).bool(), revision, -1)
            flat.append(batch)
    return flat, trace_stats, advantages


def digest_trainable(model):
    """Identify the parameterization actually attached to the actor.

    LoRA keeps the historical adapter digest for checkpoint compatibility.
    Full-parameter RL hashes every logical parameter by name, shape and dtype,
    gathering FSDP shards on its collective path.
    """
    names = []
    for name, parameter in sorted(model.named_parameters()):
        if parameter.requires_grad:
            names.append(name)
    if not names:
        raise ValueError("Model has no trainable parameters")
    if all(".lora_" in name for name in names):
        sha = hashlib.sha256()
        for name, parameter in sorted(model.named_parameters()):
            if parameter.requires_grad:
                data = parameter.detach()
                if isinstance(data, DTensor):
                    data = data.full_tensor()
                sha.update(data.to(dtype=torch.float32, device="cpu").numpy().tobytes())
        return sha.hexdigest()
    if any(".lora_" in name for name in names):
        raise ValueError("Mixed LoRA and base-model trainable parameters are not supported")
    from roboareal.weights import full_parameters_digest
    return full_parameters_digest(model)


@torch.no_grad()
def load_served_adapter(model, path):
    weights = load_file(path / "adapter_model.safetensors")
    parameters = {
        re.sub(r"\.default\.(weight|bias)$", r".\1", name): parameter
        for name, parameter in model.named_parameters() if parameter.requires_grad
    }
    if not weights or set(weights) != set(parameters):
        raise ValueError("Published adapter keys do not match native actor trainable parameters")
    for name, parameter in parameters.items():
        target = parameter.to_local() if isinstance(parameter, DTensor) else parameter
        source = weights[name]
        if isinstance(parameter,DTensor) and target.shape != source.shape:
            from torch.distributed.tensor import distribute_tensor
            source = distribute_tensor(source.to(target.device),parameter.device_mesh,parameter.placements).to_local()
        if target.shape != source.shape:
            raise ValueError(f"Published adapter tensor shape changed for {name}")
        target.copy_(source)


def actor_config(model, model_config, output, microbatches, *, lr=2e-5, world_size=1, spec=None, **extra):
    """Build AReaL's native actor config from an explicit parameterization."""
    from areal.api.cli_args import MicroBatchSpec, OptimizerConfig, PPOActorConfig
    from roboareal.parameterization import TrainingSpec, legacy_qwen35_lora_spec, resolve_training_spec

    if spec is None:
        spec = legacy_qwen35_lora_spec(model_config)
    elif isinstance(spec, dict):
        spec = TrainingSpec.from_dict(spec)
    kwargs = dict(
        backend=f"fsdp:d{world_size}t1c1", experiment_name="roboareal", trial_name=output.name,
        path=model, attn_impl="sdpa", dtype="bfloat16", optimizer_dtype="bfloat16",
        logprobs_chunk_size=128, disable_dropout=True, gradient_checkpointing=True,
        mb_spec=MicroBatchSpec(n_mbs=microbatches), ppo_n_minibatches=1,
        optimizer=OptimizerConfig(type="adam_bf16", lr=lr, weight_decay=0.0, warmup_steps=0),
        c_clip=3.0, loss_aggregation="token_mean",
    )
    if spec.method == "lora":
        lora = spec.lora
        kwargs.update(use_lora=True, lora_rank=lora.rank, lora_alpha=lora.alpha,
                      target_modules=list(lora.target_modules) or ["all-linear"])
    else:
        kwargs.update(use_lora=False)
    kwargs.update(extra)
    config = PPOActorConfig(**kwargs)
    # Keep the requested parameterization on the actor for target resolution.
    config.roboareal_spec = spec
    return config


def resolve_lora_targets(model, spec):
    """Resolve user LoRA module suffixes and layer scope against the loaded model.

    Without a layer filter PEFT can match the suffix list itself, preserving the
    legacy adapter layout. With a layer filter we construct concrete module names
    from the model that was actually loaded.
    """
    import torch.nn as nn
    lora = spec.lora
    if lora is None:
        raise ValueError("LoRA spec required")
    if lora.layers is None:
        return list(lora.target_modules) or ["all-linear"]
    allowed = set(lora.layers)
    found = []
    for name, module in model.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        if not any(name == target or name.endswith("." + target) for target in lora.target_modules):
            continue
        match = re.search(r"(?:^|\.)layers\.(\d+)(?:\.|$)", name)
        if match is None or int(match.group(1)) not in allowed:
            continue
        found.append(name)
    if not found:
        raise ValueError("LoRA target_modules/layers matched no trainable linear modules")
    return sorted(found)


def load_parameterized_weights(actor, path, spec):
    """Restore the trainable representation without assuming it is a LoRA adapter."""
    from pathlib import Path
    from areal.api.io_struct import SaveLoadMeta
    path = Path(path)
    if spec.method == "lora":
        load_served_adapter(actor.model, path)
    else:
        actor.load(SaveLoadMeta(str(path), "hf", with_optim=False))
