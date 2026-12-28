"""Audit AReaL proximal log probabilities before the optimizer changes any weights."""

import torch
import torch.distributed as dist

from roboareal.rollout.ledger import LOGP_ERROR_LIMITS


def check_logprobs(delta, *, current):
    """Compare each current-policy rollout group with its learner probabilities."""
    if not delta.numel() or not torch.isfinite(delta).all():
        raise ValueError("Non-finite proximal log probabilities or empty group")
    if not current:
        return None
    mean, p95 = delta.mean(), delta.quantile(0.95)
    if mean > LOGP_ERROR_LIMITS[0] or p95 > LOGP_ERROR_LIMITS[1]:
        raise ValueError("Current policy failed rollout log-probability parity")
    return float(mean), float(p95)


def maxima(pairs):
    """Worst group for each statistic. Stale groups have no parity target."""
    current = [pair for pair in pairs if pair is not None]
    if current:
        return tuple(max(column) for column in zip(*current, strict=True))


class TrainingLogprobs:
    """Carry group identity through packing until AReaL calls its loss function.

    With reuse_train_logp the first learner probabilities only exist during
    backward preparation. Keep detached differences for one optimizer step, then
    reject a mismatch on every data-parallel rank before any of them can step.
    """

    def __init__(self):
        self.expected = []
        self.indices = []
        self.deltas = []

    def label(self, batches, version):
        tagged = []
        for index, batch in enumerate(batches, 1):
            # compute_advantages has already checked all response versions
            # within the group. Versions align with the input token, whereas
            # AReaL's loss_mask and logprobs align with the preceding position.
            raw = batch["input_token_loss_mask"]
            versions = batch["versions"][raw.bool()]
            self.expected.append((versions.numel(), int(versions[0]) == version))
            labels = batch["loss_mask"].to(torch.int32) * index
            tagged.append(dict(batch, robot_logp_group=labels))
        return tagged

    def wrap(self, loss_fn):
        def checked(logprobs, entropy, inputs, **kwargs):
            # The engine only calls the loss for real rows, never padding
            # microbatches added to keep FSDP collectives in sync.
            self.indices.append(inputs["robot_logp_group"].reshape(-1))
            old = inputs["logprobs"].reshape(-1)
            self.deltas.append((logprobs.detach().reshape(-1) - old.detach()).abs().float())
            return loss_fn(logprobs, entropy, inputs, **kwargs)

        return checked

    def _check(self):
        if not self.indices or not self.expected:
            raise ValueError("No training probabilities to verify")
        index = torch.cat(self.indices)
        delta = torch.cat(self.deltas)
        mask = index != 0
        index, delta = index[mask], delta[mask]
        if index.numel() != sum(count for count, _ in self.expected):
            raise ValueError("Training probabilities do not cover the robot batch")
        pairs = []
        for group, (count, current) in enumerate(self.expected, 1):
            values = delta[index == group]
            if values.numel() != count:
                raise ValueError("Training probabilities do not cover the robot group")
            pairs.append(check_logprobs(values, current=current))
        return maxima(pairs)

    def verify(self, cpu_group):
        error = pair = None
        try:
            pair = self._check()
        except (ValueError, RuntimeError, IndexError) as exc:
            error = exc
        # Reduce the two extrema in the existing error vote. An all-stale rank
        # contributes no statistic and never hides a failure on another rank.
        vote = torch.tensor(
            [int(error is not None), *(pair or (-1.0, -1.0))], device="cpu", dtype=torch.float64
        )
        if cpu_group is not None:
            dist.all_reduce(vote, op=dist.ReduceOp.MAX, group=cpu_group)
        if error is not None:
            raise error
        failed, mean, p95 = vote.tolist()
        if failed:
            raise ValueError("Another actor rank rejected training log probabilities")
        return (mean, p95) if mean >= 0 else None
