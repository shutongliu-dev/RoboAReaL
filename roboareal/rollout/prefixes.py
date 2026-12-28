"""Fold identical causal histories within one validated robot episode."""

from __future__ import annotations

import torch


# Only ordinary HF exports have the loss and position semantics checked here.
# Token rewards, future per-token fields and unfamiliar media stay independent.
_FIELDS = {
    "input_ids",
    "attention_mask",
    "loss_mask",
    "logprobs",
    "versions",
    "turn_ids",
    "mm_token_type_ids",
    "multi_modal_input",
    "is_truncated",
    "rewards",
    "original_rewards",
}
_VISION = {"pixel_values", "image_grid_thw"}


def _eligible(row):
    fields = row.keys() - {"robot_dispatch"}
    if fields != _FIELDS or row["is_truncated"].any() or not row["attention_mask"].all():
        return False
    media = row["multi_modal_input"]
    if len(media) != 1 or (media[0] and media[0].keys() != _VISION):
        return False
    return all(torch.is_tensor(value) for value in media[0].values())


def _same(a, b):
    return a.dtype == b.dtype and torch.equal(a, b)


def _extends(parent, child, prompt_len):
    # Require a gap for tool feedback. This keeps each response boundary
    # recoverable from the mask even if it contains only one sampled token.
    n = parent["input_ids"].shape[1]
    if n >= prompt_len or parent.get("robot_dispatch") != child.get("robot_dispatch"):
        return False
    for key in ("input_ids", "mm_token_type_ids"):
        if not _same(parent[key], child[key][:, :n]):
            return False
    # Re-rendering the same placeholders can change the image. A new image
    # also changes the visual batch. Keep either case on the original path.
    left, right = parent["multi_modal_input"][0], child["multi_modal_input"][0]
    return (
        not child["mm_token_type_ids"][:, n:].any()
        and left.keys() == right.keys()
        and all(_same(left[k], right[k]) for k in left)
    )


def pack_prefix_calls(interactions, max_response_tokens):
    """Consume one episode's owned, unpadded AReaL exports after terminal filtering.

    Each incoming row has exactly one verified response suffix. Keep the longest
    real row in each chain and inherit the labels on earlier responses. No new
    token IDs, media, log probabilities or positions are generated.
    """
    if type(max_response_tokens) is not int or max_response_tokens < 1:
        raise ValueError("Expected a positive response projection budget")
    result = {}
    previous = previous_index = None
    used = 0
    for key, interaction in interactions.items():
        row = interaction.to_tensor_dict()
        if not _eligible(row):
            previous = None
            result[key] = interaction
            continue
        response = int(row["loss_mask"].sum())
        prompt_len = row["input_ids"].shape[1] - response
        if (
            previous is not None
            and previous_index == interaction.rollout_index
            and used + response <= max_response_tokens
            and _extends(previous, row, prompt_len)
        ):
            end = previous["input_ids"].shape[1]
            merged = {
                k: torch.cat([previous[k], row[k][:, end:]], dim=1)
                for k in ("loss_mask", "versions", "logprobs", "turn_ids")
            }
            merged["turn_ids"][:, prompt_len:] = previous["turn_ids"].max() + 1
            # The proxy has already serialized these interactions. The worker
            # owns the dictionaries, but their underlying tensors can be shared.
            row.update(merged)
            result.popitem()
            used += response
        else:
            used = response
        result[key] = interaction
        previous, previous_index = row, interaction.rollout_index
    return result


def prefix_counts(batch):
    """Original model calls and lengths before sharing, from response endings."""
    raw = batch["input_token_loss_mask"].bool()
    # RobotActor rejects a response at position zero. Roll thus uses a false
    # sentinel past the last column even when a row does not end in padding.
    ends = raw & ~raw.roll(-1, dims=-1)
    lengths = ends.nonzero(as_tuple=True)[1] + 1
    return dict(calls=lengths.numel(), unpacked_input_tokens=int(lengths.sum()), learner_rows=len(raw))
