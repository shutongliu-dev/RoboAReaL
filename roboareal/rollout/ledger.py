"""Append-only group and update events from the processes that decide them.

Every file has one writer and one JSON object per line. A rollout worker records
how each dispatch settled, actor rank zero records optimizer steps, and the
controller records batches, expired groups and publications. A crash can only
damage the final line. Sequence numbers expose any record lost before it.

Records hold identities, counts, timings and error type names. Prompts, replies,
task contents, exception messages and paths never enter a ledger.
"""

from __future__ import annotations

import json
import os
import re
import secrets
import time
from pathlib import Path
from threading import Lock

SCHEMA = 1
# Maximum mean and p95 absolute learner vs rollout log-probability differences per current group.
LOGP_ERROR_LIMITS = (0.15, 0.50)
FOLDER = "ledger"
WORKER_FILE = "groups.jsonl"
_LAUNCH = re.compile(r"(controller|learner)-(\d{20}-[0-9a-f]{8})\.jsonl")


def launch_name() -> str:
    """Sortable by controller start, unique across restarts of one trial."""
    return f"{time.time_ns():020d}-{secrets.token_hex(4)}"


def role_path(root: Path, role: str, launch: str) -> Path:
    path = Path(root) / FOLDER / f"{role}-{launch}.jsonl"
    if not _LAUNCH.fullmatch(path.name):
        raise ValueError("Invalid ledger role or launch name")
    return path


class Ledger:
    """One process's events. Appends are whole lines and never rewrite history."""

    def __init__(self, path: Path, role: str, *, durable: bool, **header):
        self.path, self.durable = Path(path), durable
        self._lock, self._next, self._torn = Lock(), 0, False
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # O_EXCL: a restarted process opens its own file instead of extending one
        # whose tail may be torn or still in use.
        self._fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_APPEND, 0o600)
        try:
            self.append("open", schema=SCHEMA, role=role, **header)
        except BaseException:
            self.close()
            raise

    def append(self, kind: str, **fields) -> None:
        """Raise if a durable record cannot be stored. Others leave a sequence gap."""
        with self._lock:
            if self._fd is None:
                return
            record = dict(fields, kind=kind, seq=self._next, at_ns=time.time_ns())
            data = (json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n").encode()
            self._next += 1
            try:
                # Terminate a partial line left by an earlier failed write.
                self._write(b"\n" + data if self._torn else data)
                self._torn = False
                if self.durable:
                    os.fsync(self._fd)
            except OSError:
                self._torn = True
                if self.durable:
                    raise

    def _write(self, data: bytes) -> None:
        while data:
            written = os.write(self._fd, data)
            if written == 0:
                raise OSError("Ledger write made no progress")
            data = data[written:]

    def close(self) -> None:
        with self._lock:
            if self._fd is not None:
                os.close(self._fd)
                self._fd = None


def read_ledger(path: Path) -> tuple[list[dict], dict]:
    """Return the readable events in order, and what is known to be missing.

    An unterminated final line is a crash or a write in progress. Any other bad
    line, and any skipped sequence number, means that totals are lower bounds.
    """
    data = Path(path).read_bytes()
    *lines, tail = data.split(b"\n")
    events, corrupt = [], 0
    for line in lines:
        if not line:
            continue
        try:
            event = json.loads(line)
            if not isinstance(event, dict) or not isinstance(event["kind"], str):
                raise ValueError
            if type(event["seq"]) is not int or type(event["at_ns"]) is not int:
                raise ValueError
        except (KeyError, RecursionError, ValueError):
            corrupt += 1
            continue
        if event["seq"] <= (events[-1]["seq"] if events else -1):
            corrupt += 1
            continue
        events.append(event)
    if events and events[0]["seq"] == 0 and events[0].get("schema") != SCHEMA:
        raise ValueError("Unsupported ledger schema")
    lost = events[-1]["seq"] + 1 - len(events) if events else 0
    return events, dict(torn_tail=bool(tail), corrupt_lines=corrupt, lost_records=lost)


def launches(root: Path) -> list[str]:
    """Controller launches of a trial in start order."""
    found = (_LAUNCH.fullmatch(p.name) for p in (Path(root) / FOLDER).glob("controller-*.jsonl"))
    return sorted(m[2] for m in found if m)


class GroupTally:
    """Settle one dispatch after all of its samples have finished in any way."""

    def __init__(self, dispatch: str, size: int):
        self.dispatch, self.size = dispatch, size
        self.started_ns = time.time_ns()
        self.outcomes: dict[int, str] = {}
        self.errors: dict[str, int] = {}
        self.rewards: dict[int, float] = {}

    def finish(
        self, sample: int, outcome: str, *, reward: float | None = None, error: BaseException | None = None
    ) -> bool:
        """Record one sample. True exactly once, when the last sample arrives."""
        fresh = sample not in self.outcomes
        self.outcomes[sample] = outcome
        if reward is not None:
            self.rewards[sample] = reward
        if error is not None:
            name = type(error).__name__
            self.errors[name] = self.errors.get(name, 0) + 1
        return fresh and len(self.outcomes) == self.size

    def record(self, policy: dict | None, version: int) -> dict:
        """One unusable sample discards its group, because AReaL drops partial groups."""
        counts = {k: 0 for k in ("scored", "stale", "failed", "cancelled")}
        for outcome in self.outcomes.values():
            counts[outcome] += 1
        reason = next((k for k in ("failed", "cancelled", "stale") if counts[k]), None)
        if reason is None and max(self.rewards.values()) == min(self.rewards.values()):
            reason = "equal_reward"
        return dict(
            dispatch=self.dispatch,
            size=self.size,
            samples=counts,
            errors=self.errors,
            reason=reason,
            version=version,
            started_ns=self.started_ns,
            revision=policy["revision"] if policy else None,
            weight_sha256=policy["weight_sha256"] if policy else None,
        )
