"""Model-call collation and Qwen LoRA operations shared by native trainers."""
import hashlib
import re

import torch
from safetensors.torch import load_file
from torch.distributed.tensor import DTensor

from roboareal.trajectory import Turn, group_advantages

OPTIMIZER_FILES = ("lr_scheduler.pt", "optim_world_size_1_rank_0.pt")


def optimizer_fingerprints(adapter):
    fingerprints = {}
    for filename in OPTIMIZER_FILES:
        with (adapter / filename).open("rb") as stream:
            fingerprints[filename] = hashlib.file_digest(stream, "sha256").hexdigest()
    return fingerprints


def encode_turn(raw, image_token_id, policy_version):
    turn = Turn(tuple(raw["prompt_ids"]), tuple(raw["response_ids"]),
                tuple(raw["old_logps"]), raw["policy_version"])
    if turn.policy_version != policy_version:
        raise ValueError("Turn policy version does not match the manifest")
    ids = torch.tensor([turn.prompt_ids + turn.response_ids], dtype=torch.long)
    visual = ids.eq(image_token_id)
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
                       context_tokens_in_loss=0, non_prefix_transitions=0)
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
    sha = hashlib.sha256()
    names = []
    for name, parameter in sorted(model.named_parameters()):
        if parameter.requires_grad:
            data = parameter.detach()
            if isinstance(data, DTensor):
                data = data.full_tensor()
            sha.update(data.to(dtype=torch.float32, device="cpu").numpy().tobytes())
            names.append(name)
    if not names or not all(".lora_" in name for name in names):
        raise ValueError("Expected only LoRA parameters to be trainable")
    return sha.hexdigest()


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


def actor_config(model, model_config, output, microbatches, *, lr=2e-5, world_size=1, **extra):
    from areal.api.cli_args import MicroBatchSpec, OptimizerConfig, PPOActorConfig

    from .initialize import targets as target_modules

    targets = target_modules(model_config.text_config.layer_types)
    return PPOActorConfig(
        backend=f"fsdp:d{world_size}t1c1", experiment_name="roboareal", trial_name=output.name,
        path=model, attn_impl="sdpa", dtype="bfloat16", optimizer_dtype="bfloat16",
        logprobs_chunk_size=128, disable_dropout=True, gradient_checkpointing=True,
        mb_spec=MicroBatchSpec(n_mbs=microbatches), ppo_n_minibatches=1,
        optimizer=OptimizerConfig(type="adam_bf16", lr=lr, weight_decay=0.0, warmup_steps=0),
        c_clip=3.0, loss_aggregation="token_mean",
        use_lora=True, lora_rank=8, lora_alpha=16, target_modules=targets, **extra,
    )
