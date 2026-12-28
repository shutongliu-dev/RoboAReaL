"""Optional HF output projection at supervised positions, with AReaL loss semantics.

All context tokens still flow through the model with gradients. Only the final
independent vocabulary projections for untrained positions can be skipped.
"""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class ResponseRows:
    positions: torch.Tensor
    length: int

    @classmethod
    def from_mask(cls, mask, ids):
        # RoboAReaL's PPO inputs already have their loss mask shifted left.
        # The final real token never predicts a supervised token across a row.
        if ids.ndim > 2 or (ids.ndim == 2 and ids.shape[0] != 1) or mask.numel() > ids.numel():
            raise ValueError("Expected a single flattened FSDP microbatch")
        positions = mask.flatten().nonzero().flatten().to(ids.device)
        if not positions.numel():
            return None  # Keep upstream dummy/balancing rows connected to autograd.
        return cls(positions, ids.numel())

    def targets(self, inputs):
        labels = inputs.get("rolled_input_ids")
        if labels is None:
            labels = inputs["input_ids"].roll(-1, dims=-1)
        selected = labels.flatten().index_select(0, self.positions)
        return {"input_ids": selected, "rolled_input_ids": selected}

    def restore(self, values):
        if values.numel() != self.positions.numel():
            raise ValueError("The model did not honor logits_to_keep")
        return values.new_zeros(self.length).index_copy(0, self.positions, values.flatten())


class ResponseLogits:
    """Bridge HF logits_to_keep to AReaL FSDP's packed next-token score arrays."""

    response_logits = False
    _output_rows = None

    def _prepare_mb_inputs(self, mb_item):
        inputs, ctx = super()._prepare_mb_inputs(mb_item)
        self._output_rows = None
        if not self.response_logits:
            return inputs, ctx
        if (
            self.enable_tree_training
            or self.parallel_helper.sp_size != 1
            or self.parallel_helper.tp_size != 1
            or self.config.is_critic
            or getattr(self.config, "use_score_centering", False)
        ):
            raise ValueError("Response projection requires ordinary FSDP policy rows")
        if "loss_mask" not in ctx.mb_input:
            raise ValueError("Missing next-token mask for response projection")
        rows = ResponseRows.from_mask(ctx.mb_input["loss_mask"], inputs["input_ids"])
        if rows is not None:
            inputs["logits_to_keep"] = rows.positions
            # The upstream FSDP engine processes one row synchronously, including
            # its statistics and backward, before preparing the next row.
            self._output_rows = rows
        return inputs, ctx

    def _compute_logprobs(self, logits, inputs, ulysses_pad_size=0):
        rows = self._output_rows
        if rows is None:
            return super()._compute_logprobs(logits, inputs, ulysses_pad_size)
        if logits.shape[0] != rows.positions.numel():
            raise ValueError("Response projection unsupported by model")
        return rows.restore(super()._compute_logprobs(logits, rows.targets(inputs)))

    def _compute_logprobs_entropy(self, logits, inputs, ulysses_pad_size=0):
        rows = self._output_rows
        if rows is None:
            return super()._compute_logprobs_entropy(logits, inputs, ulysses_pad_size)
        if logits.shape[0] != rows.positions.numel():
            raise ValueError("Response projection unsupported by model")
        logp, entropy = super()._compute_logprobs_entropy(logits, rows.targets(inputs))
        return rows.restore(logp), rows.restore(entropy)

    def _get_vocab_min_max_logits(self, logits, ulysses_pad_size=0):
        values = super()._get_vocab_min_max_logits(logits, ulysses_pad_size)
        rows = self._output_rows
        return tuple(rows.restore(v) for v in values) if rows is not None else values
