"""Optional capability negotiation for opaque, observable and checkpointable agents.

Level 0 — Opaque: only episode-level parallelism and complete trajectory capture.
Level 1 — Resource-observable: the agent reaches models/environments/tools through
           proxies, enabling heterogeneous scheduling and cross-session visibility.
Level 2 — Checkpointable: snapshot/restore/fork/migration are negotiated per layer;
           a simulator snapshot alone is never treated as a complete agent state.
"""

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
_LEVEL2_OPTIMIZATIONS = (
    "snapshot",
    "restore",
    "fork",
    "prefix-reuse",
    "state-cache",
    "migration",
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
            names = {e.name.lower(): int(e) for e in CapabilityLevel}
            level = names.get(level.lower(), level)
        return cls(
            level=int(level),
            features=frozenset(data.get("features", [])),
            contract=str(data.get("contract", "generic-v1")),
            metadata=dict(data.get("metadata", {})),
        )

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
    """Take the weakest sufficient level and return a safe optimization set.

    A proof of *complete* state recovery requires agent context, environment,
    tool state, controller state, RNG and no pending asynchronous operation.
    Missing layers cause an explicit downgrade, never an implicit assumption.
    """
    if isinstance(agent, dict):
        agent = CapabilityOffer.from_dict(agent)
    if environment is None:
        environment = CapabilityOffer(
            level=1, features=frozenset({"snapshot", "restore"}), contract="environment-proxy"
        )
    if isinstance(environment, dict):
        environment = CapabilityOffer.from_dict(environment)
    agent = agent or CapabilityOffer()
    tool_map = {
        name: (v if isinstance(v, CapabilityOffer) else CapabilityOffer.from_dict(v))
        for name, v in (tools or {}).items()
    }
    reasons = []
    level = min(1, int(requested_level)) if requested_level >= 0 else 0
    # Every external agent can be observed at the resource proxy boundary even
    # without cooperating with hooks; an explicitly requested Level 0 stays old
    # episode-parallel-only semantics.
    if requested_level <= 0:
        level = 0
        reasons.append("Level 0 requested: episode-level execution only")
    else:
        reasons.append("resource proxy boundary enables Level 1 observation")
    if level == 1 and requested_level >= 2:
        level2 = True
        if agent.level < 2:
            level2 = False
            reasons.append("agent does not offer Level 2 checkpointing")
        if environment.level < 2:
            level2 = False
            reasons.append("environment does not offer Level 2 snapshot/restore")
        if not {"snapshot", "restore"}.issubset(environment.features):
            level2 = False
            reasons.append("environment missing snapshot/restore features")
        if not {"agent_context"}.issubset(agent.features):
            level2 = False
            reasons.append("agent context is not serializable")
        missing_controller = not ({"controller_state"} <= (agent.features | environment.features))
        if missing_controller:
            level2 = False
            reasons.append("controller state is not serializable")
        if not ({"rng"} <= (agent.features | environment.features)):
            level2 = False
            reasons.append("RNG state is not included")
        for name in sorted(set(stateful_tools) - {"stateless"}):
            offer = tool_map.get(name)
            if offer is None or offer.level < 2 or "tool_state" not in offer.features:
                level2 = False
                reasons.append(f"tool {name} is not checkpointable")
        if not ({"pending_ops"} <= (agent.features | environment.features)):
            level2 = False
            reasons.append("pending asynchronous operations cannot be proven quiescent")
        if level2:
            level = 2
    optimizations = list(_LEVEL1_OPTIMIZATIONS) if level >= 1 else ["episode-parallelism"]
    if level == 2:
        for feature, optimization in (
            ("snapshot", "snapshot"),
            ("restore", "restore"),
            ("fork", "fork"),
            ("migrate", "migration"),
            ("serialize", "state-cache"),
        ):
            if feature in (agent.features | environment.features):
                optimizations.append(optimization)
    if level == 2 and "fork" in optimizations and environment.metadata.get("strategy") != "verified_replay":
        optimizations.append("prefix-reuse")
    # Deduplicate while preserving readability.
    optimizations = tuple(dict.fromkeys(optimizations))
    if requested_level >= 2 and level < 2:
        reasons.append("fallback: fresh episode replay (no state shortcut)")
    return CapabilityNegotiation(
        level=level,
        agent=agent,
        environment=environment,
        tools=tool_map,
        optimizations=optimizations,
        reasons=tuple(reasons),
    )
