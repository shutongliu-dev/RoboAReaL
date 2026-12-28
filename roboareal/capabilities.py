"""Capability levels for opaque, observable and checkpointable agents."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
import json
import os
from pathlib import Path


class CapabilityLevel(IntEnum):
    OPAQUE = 0
    RESOURCE_OBSERVABLE = 1
    CHECKPOINTABLE = 2


CHECKPOINT_FEATURES = frozenset(
    {
        "snapshot",
        "restore",
        "fork",
        "serialize",
        "migrate",
        "agent_context",
        "tool_state",
        "controller_state",
        "rng",
        "pending_ops",
    }
)
_LEVEL1_OPTIMIZATIONS = (
    "episode-parallelism",
    "resource-tracing",
    "heterogeneous-scheduling",
    "dynamic-batching",
    "load-balancing",
    "backpressure",
)


class CapabilityError(ValueError):
    pass


@dataclass(frozen=True)
class CapabilityOffer:
    level: int = 0
    features: frozenset[str] = frozenset()
    contract: str = "generic-v1"
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        if isinstance(self.level, bool) or not isinstance(self.level, int) or not 0 <= self.level <= 2:
            raise CapabilityError("Capability level must be 0, 1 or 2")
        unknown = set(self.features) - CHECKPOINT_FEATURES
        if unknown:
            raise CapabilityError(f"Unknown capability features: {sorted(unknown)}")
        object.__setattr__(self, "features", frozenset(self.features))

    @property
    def portable_simulator(self):
        required = {"snapshot", "restore", "migrate", "controller_state", "rng", "pending_ops"}
        return self.level >= 2 and required <= self.features

    @property
    def replay_safe(self):
        return self.portable_simulator and self.metadata.get("isolated_replay") is True

    @property
    def as_dict(self):
        return self.to_dict()

    def to_dict(self):
        return {
            "level": int(self.level),
            "features": sorted(self.features),
            "contract": self.contract,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data):
        if not isinstance(data, dict):
            raise CapabilityError("Capability manifest must be a JSON object")
        level = data.get("level", 0)
        if isinstance(level, str):
            level = int(level) if level.isdecimal() else CapabilityLevel.__members__.get(level.upper())
        return cls(
            level=level,
            features=frozenset(data.get("features", [])),
            contract=str(data.get("contract", "generic-v1")),
            metadata=dict(data.get("metadata", {})),
        )

    @classmethod
    def resolve(cls, offer):
        """Adapters expose capabilities as an object, a manifest or a method."""
        if callable(offer):
            offer = offer()
        return offer if isinstance(offer, cls) else cls.from_dict(offer)

    @classmethod
    def discover(cls, *, env=None, manifest=None):
        """Read optional capabilities advertised by an external agent/process.

        Accepted manifest forms: a path, inline JSON, or ROBOAREAL_CAPABILITIES.
        Absence means an opaque, episode-level agent (Level 0).
        """
        env = os.environ if env is None else env
        raw = manifest if manifest is not None else env.get("ROBOAREAL_CAPABILITIES")
        if not raw:
            return cls()
        text = raw.strip()
        if text.startswith("{"):
            return cls.from_dict(json.loads(text))
        path = Path(text)
        if path.is_file():
            return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))
        raise CapabilityError(f"Capability manifest not found: {text}")


@dataclass(frozen=True)
class CapabilityNegotiation:
    level: int
    agent: CapabilityOffer
    environment: CapabilityOffer
    tools: dict
    optimizations: tuple[str, ...]
    reasons: tuple[str, ...] = ()

    def supports(self, optimization):
        return optimization in self.optimizations

    def to_dict(self):
        return {
            "level": int(self.level),
            "optimizations": list(self.optimizations),
            "reasons": list(self.reasons),
            "agent": self.agent.to_dict(),
            "environment": self.environment.to_dict(),
            "tools": {k: v.to_dict() for k, v in self.tools.items()},
        }


def default_offer(level=0, **features):
    return CapabilityOffer(level=level, features=frozenset(k for k, v in features.items() if v))


def negotiate_capabilities(agent=None, environment=None, tools=None, *, requested_level=2, stateful_tools=()):
    """Enable checkpointing only when every stateful participant can resume."""
    agent = CapabilityOffer() if agent is None else CapabilityOffer.resolve(agent)
    if environment is None:
        environment = CapabilityOffer(level=1, features={"snapshot", "restore"}, contract="environment-proxy")
    else:
        environment = CapabilityOffer.resolve(environment)
    tool_map = {name: CapabilityOffer.resolve(v) for name, v in (tools or {}).items()}

    level = 1 if requested_level > 0 else 0
    reasons = [
        "resource proxy boundary enables Level 1 observation"
        if level
        else "Level 0 requested: episode-level execution only"
    ]
    optimizations = list(_LEVEL1_OPTIMIZATIONS) if level else ["episode-parallelism"]
    if requested_level >= 2:
        features = agent.features | environment.features
        missing = []
        if agent.level < 2:
            missing.append("agent does not offer Level 2 checkpointing")
        if environment.level < 2:
            missing.append("environment does not offer Level 2 snapshot/restore")
        if not {"snapshot", "restore"} <= environment.features:
            missing.append("environment missing snapshot/restore features")
        if "agent_context" not in agent.features:
            missing.append("agent context is not serializable")
        if "controller_state" not in features:
            missing.append("controller state is not serializable")
        if "rng" not in features:
            missing.append("RNG state is not included")
        for name in sorted(set(stateful_tools) - {"stateless"}):
            offer = tool_map.get(name)
            if offer is None or offer.level < 2 or "tool_state" not in offer.features:
                missing.append(f"tool {name} is not checkpointable")
        if "pending_ops" not in features:
            missing.append("pending asynchronous operations cannot be proven quiescent")
        if missing:
            reasons.extend(missing)
            reasons.append("fallback: fresh episode replay (no state shortcut)")
        else:
            level = 2
            optimizations.extend(("snapshot", "restore"))
            if "fork" in features:
                optimizations.append("fork")
            if "migrate" in features:
                optimizations.append("migration")
            if "serialize" in features:
                optimizations.append("state-cache")
            if "fork" in features and environment.metadata.get("strategy") != "verified_replay":
                optimizations.append("prefix-reuse")
    return CapabilityNegotiation(level, agent, environment, tool_map, tuple(optimizations), tuple(reasons))
