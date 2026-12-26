"""Audit AReaL proximal log probabilities before the optimizer changes any weights."""

import torch
import torch.distributed as dist


def check_logprobs(delta, *, current):
    """Compare each current-policy rollout group with its learner probabilities."""
    if not delta.numel() or not torch.isfinite(delta).all():
        raise ValueError("Non-finite proximal log probabilities or empty group")
    if current and (delta.mean() > .15 or delta.quantile(.95) > .50):
        raise ValueError("Current policy failed rollout log-probability parity")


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
        for group, (count, current) in enumerate(self.expected, 1):
            values = delta[index == group]
            if values.numel() != count:
                raise ValueError("Training probabilities do not cover the robot group")
            check_logprobs(values, current=current)

    def verify(self, cpu_group):
        error = None
        try:
            self._check()
        except (ValueError, RuntimeError, IndexError) as exc:
            error = exc
        failed = torch.tensor(int(error is not None), device="cpu")
        if cpu_group is not None:
            dist.all_reduce(failed, group=cpu_group)
        if error is not None:
            raise error
        if failed.item():
            raise ValueError("Another actor rank rejected training log probabilities")
