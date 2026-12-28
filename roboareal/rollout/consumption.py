"""Re-check policy lag when the learner takes a finished group.

AReaL bounds admissions and the rollout worker checks lag as each episode ends.
An accepted group can still expire in the ready queue while the learner publishes
another revision. Training on it would break the lag bound, and raising on an
actor rank would end the job, so expired groups are returned here instead.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field

_ID = re.compile(r"[0-9a-f]{32}")


def group_ticket(item: dict) -> tuple[str, int]:
    """Dispatch identity and behavior revision, repeated on every row of one group."""
    rows = item.get("robot_dispatch")
    if not rows or any(row != rows[0] for row in rows):
        raise ValueError("Expected one dispatch identity per robot group")
    token, revision = rows[0]["id"], rows[0]["revision"]
    if not isinstance(token, str) or not _ID.fullmatch(token) or type(revision) is not int or revision < 0:
        raise ValueError("Invalid robot dispatch identity")
    return token, revision


@dataclass
class ReadyGroups:
    """Exact-size batches of unexpired groups, oldest first.

    A refill returns a whole batch, so the surplus is held for the next update
    and checked again there. Expired groups must be released before the refill.
    AReaL still counts them as accepted and could otherwise run out of capacity.
    """

    size: int
    max_lag: int
    held: list = field(default_factory=list)
    taken: set = field(default_factory=set)

    def _split(self, items: list, version: int) -> list:
        fresh, expired = [], []
        for item in items:
            _, revision = group_ticket(item)
            if revision > version:
                raise ValueError("Robot group was sampled by a future policy")
            (expired if version - revision > self.max_lag else fresh).append(item)
        self.held = fresh
        return expired

    def take(self, version: int, fetch: Callable[[], list], release: Callable[[list], None]) -> list:
        items = self.held
        while True:
            if expired := self._split(items, version):
                release(expired)
            if len(self.held) >= self.size:
                break
            arrived = fetch()
            if not arrived:
                raise RuntimeError("AReaL returned an empty robot batch")
            for item in arrived:
                token, _ = group_ticket(item)
                if token in self.taken:
                    raise ValueError("A robot group reached the learner twice")
                self.taken.add(token)
            items = self.held + list(arrived)
        batch, self.held = self.held[: self.size], self.held[self.size :]
        return batch
