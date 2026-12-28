"""Physical-state bundles and capability-aware checkpoint virtualization."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import time
from typing import Any

from .states import StateStore, digest, validate


@dataclass
class StateBundle:
    """All layers needed to resume an agent at a quiescent decision boundary.

    Opaque and resource-observable runs may omit unobservable layers; a Level 2
    restore requires every layer, including controller and RNG state.
    """

    session_id: str
    contract: Any
    environment: dict[str, Any]
    agent_context: Any = None
    tool_state: dict[str, Any] = field(default_factory=dict)
    controller_state: Any = None
    rng: dict[str, Any] = field(default_factory=dict)
    pending_ops: list = field(default_factory=list)
    observations: list = field(default_factory=list)
    policy_revision: int | None = None
    trajectory_ref: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    parent: str | None = None
    schema: int = 1

    def validate(self, *, complete=False):
        if not self.session_id or not self.contract:
            raise ValueError("StateBundle needs a session and environment contract")
        if not isinstance(self.environment, dict):
            raise ValueError("environment state must be a mapping")
        physical = self.environment.get("physical")
        if self.environment.get("terminal") or (isinstance(physical, dict) and physical.get("terminal")):
            raise ValueError("Cannot virtualize after a terminal physical transition")
        if self.policy_revision is not None and (
            type(self.policy_revision) is not int or self.policy_revision < 0
        ):
            raise ValueError("A policy revision must be a nonnegative integer")
        if self.environment.get("contract", self.contract) != self.contract:
            raise ValueError("Physical environment contract differs from the bundle")
        if self.pending_ops:
            raise ValueError("StateBundle requires a quiescent boundary without pending operations")
        if self.tool_state.get("pending"):
            raise ValueError("Tool state has pending operations")
        if complete:
            missing = [
                name
                for name, value in (
                    ("agent_context", self.agent_context),
                    ("tool_state", self.tool_state),
                    ("controller_state", self.controller_state),
                    ("rng", self.rng),
                )
                if value in (None, {}, [])
            ]
            if missing:
                raise ValueError(f"Incomplete Level 2 state bundle: missing {missing}")
        return self

    def frame(self):
        self.validate()
        frame = dict(
            schema=1,
            contract=self.contract,
            node=self.session_id,
            physical=self.environment,
            context=self.agent_context,
            tools=self.tool_state,
            rng=self.rng,
            parent=self.parent,
            controller=self.controller_state,
            pending_ops=list(self.pending_ops),
            observations=list(self.observations),
            policy_revision=self.policy_revision,
            trajectory_ref=self.trajectory_ref,
            metadata=dict(self.metadata),
            state_schema=2,
        )
        return frame

    @classmethod
    def from_frame(cls, frame):
        validate(frame, digest(frame))
        return cls(
            session_id=frame["node"],
            contract=frame["contract"],
            environment=frame["physical"],
            agent_context=frame["context"],
            tool_state=frame["tools"],
            controller_state=frame.get("controller"),
            rng=frame["rng"],
            pending_ops=list(frame.get("pending_ops", [])),
            observations=list(frame.get("observations", [])),
            policy_revision=frame.get("policy_revision"),
            trajectory_ref=frame.get("trajectory_ref"),
            metadata=dict(frame.get("metadata", {})),
            parent=frame.get("parent"),
        )


@dataclass(frozen=True)
class StateHandle:
    key: str
    digest: str
    session_id: str
    policy_revision: int | None
    created_ns: int = field(default_factory=time.time_ns)

    def to_dict(self):
        return asdict(self)


class PhysicalStateVirtualizer:
    """Store, restore, fork and migrate layered states through StateStore."""

    def __init__(self, store: StateStore):
        self.store = store

    def save(self, bundle: StateBundle, *, complete=False):
        bundle.validate(complete=complete)
        key = self.store.save(
            contract=bundle.contract,
            node=bundle.session_id,
            physical=bundle.environment,
            context=bundle.agent_context,
            tools=bundle.tool_state,
            rng=bundle.rng,
            parent=bundle.parent,
            controller=bundle.controller_state,
            pending_ops=bundle.pending_ops,
            observations=bundle.observations,
            policy_revision=bundle.policy_revision,
            trajectory_ref=bundle.trajectory_ref,
            metadata=bundle.metadata,
        )
        return StateHandle(
            key=key,
            digest=digest(self.store.load(key)),
            session_id=bundle.session_id,
            policy_revision=bundle.policy_revision,
        )

    def load(self, key):
        return StateBundle.from_frame(self.store.load(key))

    def fork(self, parent_key, session_id, *, controller_state=None, rng=None, metadata=None, complete=False):
        parent = self.load(parent_key)
        child = StateBundle(
            session_id=session_id,
            contract=parent.contract,
            environment=dict(parent.environment),
            agent_context=parent.agent_context,
            tool_state=dict(parent.tool_state),
            controller_state=parent.controller_state if controller_state is None else controller_state,
            rng=dict(parent.rng if rng is None else rng),
            observations=list(parent.observations),
            policy_revision=parent.policy_revision,
            trajectory_ref=parent.trajectory_ref,
            metadata={**parent.metadata, **(metadata or {})},
            parent=parent_key,
        )
        return self.save(child, complete=complete)

    def migrate_export(self, key, *, known=(), known_pages=None):
        return self.store.export(key, known=known, known_pages=known_pages)

    def migrate_ingest(self, key, payload):
        return self.store.ingest(key, payload)
