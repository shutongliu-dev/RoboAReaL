"""Robot options on the upstream structured AReaL actor configuration."""

from dataclasses import dataclass, field

from areal.api.cli_args import GRPOConfig, PPOActorConfig


@dataclass
class RobotActorConfig(PPOActorConfig):
    frozen_inputs: bool = False
    pack_prefix_calls: bool = False


@dataclass
class RobotGRPOConfig(GRPOConfig):
    actor: RobotActorConfig = field(default_factory=RobotActorConfig)
