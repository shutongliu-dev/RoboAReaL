"""High-level contracts independent of simulator and training engine."""

from dataclasses import dataclass
from concurrent.futures import Executor
from pathlib import Path
from queue import Queue
from typing import Any, Protocol, TypeVar

Observation = TypeVar("Observation", covariant=True)
Action = TypeVar("Action", contravariant=True)
State = TypeVar("State")
ForkState = TypeVar("ForkState", contravariant=True)
Job = TypeVar("Job", contravariant=True)
Result = TypeVar("Result", covariant=True)


@dataclass(frozen=True)
class TaskStatus:
    terminated: bool
    success: bool
    reason: str | None = None


class Environment(Protocol[Observation, Action]):
    async def reset(self, seed: int) -> Observation: ...
    async def observe(self) -> Observation: ...
    async def step(self, action: Action) -> Observation: ...
    async def get_task_status(self) -> TaskStatus: ...
    async def close(self) -> None: ...


class SnapshotEnvironment(Protocol[State]):
    async def snapshot(self) -> State: ...
    async def restore(self, snapshot: State) -> None: ...


class ForkableEnvironment(Protocol[ForkState, Observation, Action]):
    async def fork(self, snapshot: ForkState, seed: int) -> Environment[Observation, Action]: ...


class EpisodeHarness(Protocol[Job, Result]):
    async def run_episode(self, job: Job) -> Result: ...


class RolloutGroupBackend(Protocol):
    """Collect a group of exact provider traces under one immutable policy binding."""

    async def __call__(self, group_id: int, binding: dict[str, Any], output: Path,
                       slots: Queue[int], pool: Executor) -> list[dict[str, Any]]: ...
