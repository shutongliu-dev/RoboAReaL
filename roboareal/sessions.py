"""Agent-agnostic session ownership for agents, environments and tools.

Sessions record who owns which resources, the admitted policy revision, an
optional physical-state handle and the capability contract. They deliberately
do not contain prompt, planning or tool semantics.
"""

from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
import json
import os
from pathlib import Path
import secrets
import threading
import time


class SessionError(ValueError):
    pass


KINDS = ("agent", "environment", "tool", "service")
STATUSES = ("open", "quiesced", "recovering", "closed", "failed")


@dataclass
class Session:
    session_id: str
    kind: str
    owner: str
    status: str = "open"
    policy: dict | None = None
    state_key: str | None = None
    capabilities: dict = field(default_factory=dict)
    parent: str | None = None
    children: list[str] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)
    created_ns: int = field(default_factory=time.time_ns)
    updated_ns: int = field(default_factory=time.time_ns)
    closed_ns: int | None = None
    heartbeat_ns: int = field(default_factory=time.time_ns)
    generation: int = 0

    def to_dict(self):
        return asdict(self)


class SessionManager:
    """Thread-safe lifecycle and ownership store with optional JSON persistence."""

    def __init__(self, root=None):
        self.root = Path(root) if root is not None else None
        self.lock = threading.RLock()
        self._idle = threading.Condition(self.lock)
        self.sessions: dict[str, Session] = {}
        self._active = Counter()
        self._exclusive = {}
        self.recovered = False
        if self.root is not None and (self.root / "sessions.json").exists():
            self._load()

    def _load(self):
        data = json.loads((self.root / "sessions.json").read_text(encoding="utf-8"))
        for row in data.get("sessions", []):
            session = Session(**row)
            self.sessions[session.session_id] = session
        self.recovered = True

    def _persist(self):
        if self.root is None:
            return
        self.root.mkdir(parents=True, exist_ok=True)
        payload = {"schema": 1, "sessions": [s.to_dict() for s in self.sessions.values()]}
        temporary = self.root / f".sessions-{time.time_ns()}.tmp"
        temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(temporary, self.root / "sessions.json")

    def _new_id(self, kind):
        return f"{kind[:3]}-{secrets.token_hex(8)}"

    def create(
        self,
        kind,
        owner,
        *,
        session_id=None,
        policy=None,
        parent=None,
        state_key=None,
        capabilities=None,
        metadata=None,
    ):
        if kind not in KINDS:
            raise SessionError(f"Unknown session kind: {kind}")
        if not owner:
            raise SessionError("A session needs an owner")
        with self.lock:
            parent_session = None
            if parent is not None:
                parent_session = self._require_open(parent)
            session_id = session_id or self._new_id(kind)
            if session_id in self.sessions:
                raise SessionError(f"Duplicate session: {session_id}")
            session = Session(
                session_id=session_id,
                kind=kind,
                owner=owner,
                policy=dict(policy) if policy is not None else None,
                state_key=state_key,
                capabilities=dict(capabilities or {}),
                parent=parent,
                metadata=dict(metadata or {}),
            )
            self.sessions[session_id] = session
            if parent_session is not None:
                parent_session.children.append(session_id)
            self._persist()
            return session

    def _require_open(self, session_id):
        session = self.sessions.get(session_id)
        if session is None:
            raise SessionError(f"Unknown session: {session_id}")
        if session.status not in ("open", "quiesced"):
            raise SessionError(f"Session {session_id} is {session.status}")
        return session

    def get(self, session_id):
        with self.lock:
            session = self.sessions.get(session_id)
            if session is None:
                raise SessionError(f"Unknown session: {session_id}")
            return session

    def require_open(self, session_id):
        with self.lock:
            return self._require_open(session_id)

    @contextmanager
    def operation(self, session_id):
        """Keep a fence through queuing, execution and completion of side effects."""
        if session_id is None:
            yield
            return
        with self.lock:
            session = self._require_open(session_id)
            ids = {session_id}
            if session.kind == "environment" and session.metadata.get("agent_session"):
                ids.add(session.metadata["agent_session"])
            for sid in ids:
                current = self._require_open(sid)
                if (
                    current.status != "open"
                    or self._exclusive.get(sid, threading.get_ident()) != threading.get_ident()
                ):
                    raise SessionError(f"Session {sid} is at a decision boundary")
            self._active.update(ids)
        try:
            yield
        finally:
            with self.lock:
                for sid in ids:
                    self._active[sid] -= 1
                    if not self._active[sid]:
                        del self._active[sid]
                self._idle.notify_all()

    def drain(self, timeout):
        with self._idle:
            if not self._idle.wait_for(lambda: not self._active and not self._exclusive, timeout):
                raise TimeoutError("Timed out waiting for active session operations to finish")

    @contextmanager
    def boundary(self, session_id):
        """Take an exclusive, fail-fast decision boundary without blocking other agents."""
        with self.lock:
            session = self._require_open(session_id)
            if self._active[session_id] or session_id in self._exclusive:
                raise SessionError(f"Session {session_id} has pending operations")
            self._exclusive[session_id] = threading.get_ident()
        try:
            yield session
        finally:
            with self.lock:
                del self._exclusive[session_id]
                self._idle.notify_all()

    def update(self, session_id, **fields):
        allowed = {
            "status",
            "policy",
            "state_key",
            "capabilities",
            "metadata",
            "heartbeat_ns",
            "generation",
            "closed_ns",
        }
        unknown = set(fields) - allowed
        if unknown:
            raise SessionError(f"Unsupported session fields: {sorted(unknown)}")
        with self.lock:
            session = self.get(session_id)
            if "policy" in fields and session.policy is not None and session.policy != fields["policy"]:
                raise SessionError("A session cannot switch behavior policy")
            if "status" in fields and fields["status"] not in STATUSES:
                raise SessionError(f"Unknown session status: {fields['status']}")
            for key, value in fields.items():
                setattr(session, key, value)
            session.updated_ns = time.time_ns()
            self._persist()
            return session

    def bind_policy(self, session_id, binding):
        if not isinstance(binding, dict) or not binding.get("weight_sha256"):
            raise SessionError("Policy binding must include weight_sha256")
        return self.update(session_id, policy=dict(binding))

    def bind_state(self, session_id, state_key):
        return self.update(session_id, state_key=state_key)

    def heartbeat(self, session_id):
        return self.update(session_id, heartbeat_ns=time.time_ns())

    def quiesce(self, session_id):
        return self.update(session_id, status="quiesced")

    def close(self, session_id):
        with self.lock:
            session = self.get(session_id)
            if session.status == "closed":
                return session
            if self._active[session_id]:
                raise SessionError(f"Session {session_id} has pending operations")
            for child in session.children:
                child_session = self.sessions.get(child)
                if child_session is not None and child_session.status not in ("closed", "failed"):
                    raise SessionError(f"Close children before parent: {child}")
            now = time.time_ns()
            session.status, session.closed_ns, session.updated_ns = "closed", now, now
            self._persist()
            return session

    def fail(self, session_id):
        return self.update(session_id, status="failed", closed_ns=time.time_ns())

    def recover_stale(self, timeout_s=300.0):
        """Mark silent-owner sessions recoverable after a crash without losing history."""
        cutoff = time.time_ns() - int(timeout_s * 1e9)
        recovered = []
        with self.lock:
            for session in self.sessions.values():
                if session.status == "open" and session.heartbeat_ns < cutoff:
                    session.status = "recovering"
                    session.generation += 1
                    session.updated_ns = time.time_ns()
                    recovered.append(session.session_id)
            if recovered:
                self._persist()
        return recovered

    def lineage(self, session_id):
        with self.lock:
            result = []
            current = self.get(session_id)
            while current is not None:
                result.append(current)
                current = self.sessions.get(current.parent) if current.parent else None
            return list(reversed(result))

    def stats(self):
        with self.lock:
            counts = {}
            for session in self.sessions.values():
                counts[session.status] = counts.get(session.status, 0) + 1
            return {"sessions": len(self.sessions), "by_status": counts, "recovered": self.recovered}
