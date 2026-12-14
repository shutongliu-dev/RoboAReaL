"""Per-call model inputs and episode-level credit assignment."""

import math
from dataclasses import dataclass
from statistics import mean, stdev


@dataclass(frozen=True)
class Turn:
    prompt_ids: tuple[int, ...]
    response_ids: tuple[int, ...]
    logprobs: tuple[float, ...]
    policy_version: str

    def __post_init__(self) -> None:
        if not self.policy_version or not self.prompt_ids or not self.response_ids:
            raise ValueError("A turn requires exact nonempty input, output and policy version")
        if len(self.response_ids) != len(self.logprobs) or not all(map(math.isfinite, self.logprobs)):
            raise ValueError("Each sampled token needs one finite rollout log-probability")

    @property
    def loss_mask(self) -> tuple[bool, ...]:
        return (False,) * len(self.prompt_ids) + (True,) * len(self.response_ids)


def group_advantages(rewards: list[float]) -> list[float]:
    if len(rewards) < 2 or not all(map(math.isfinite, rewards)):
        raise ValueError("A GRPO group requires at least two finite rewards")
    center = mean(rewards)
    scale = stdev(rewards) + 1e-6
    return [(reward - center) / scale for reward in rewards]
