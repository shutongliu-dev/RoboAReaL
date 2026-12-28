"""AReaL WorkflowExecutor bridge for external episode harnesses."""

import logging
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Generic, Sequence, TypeVar

from roboareal.interfaces import EpisodeHarness

Job = TypeVar("Job")
Result = TypeVar("Result")


@dataclass(frozen=True)
class FrozenPolicy:
    """One behavior policy per collection phase."""

    version: int

    def get_version(self) -> int:
        return self.version


class HarnessWorkflow(Generic[Job, Result]):
    def __init__(self, harness: EpisodeHarness[Job, Result]) -> None:
        self.harness = harness

    async def arun_episode(self, engine: Any, data: dict[str, Any]) -> dict[str, Any]:
        try:
            return {"index": data["index"], "episode": await self.harness.run_episode(data["job"])}
        except Exception as error:
            # Return the failure as data so the caller can distinguish it from a dropped item.
            return {"index": data["index"], "error": f"{type(error).__name__}: {error}"}


def collect(
    harness: EpisodeHarness[Job, Result],
    jobs: Sequence[Job],
    *,
    slots: int,
    timeout: float,
    version: int,
) -> list[Result]:
    if not jobs or slots < 1 or timeout <= 0 or version < 0:
        raise ValueError("Expected nonempty work and valid limits")

    from areal.infra.workflow_executor import WorkflowExecutor

    config = SimpleNamespace(
        max_concurrent_rollouts=min(len(jobs), slots),
        consumer_batch_size=len(jobs),
        max_head_offpolicyness=0,
        queue_size=len(jobs),
        enable_rollout_tracing=False,
        check_trajectory_format=False,
        dump_to_file=False,
        deterministic_sampling=False,
    )
    executor = WorkflowExecutor(config, FrozenPolicy(version))
    executor.initialize(logger=logging.getLogger(__name__))
    workflow = HarnessWorkflow(harness)
    results = {}
    try:
        for index, job in enumerate(jobs):
            executor.submit(data={"index": index, "job": job}, workflow=workflow, is_eval=True)
        for _ in jobs:
            (result,) = executor.wait(1, timeout=timeout)
            if result is None or result["index"] in results:
                raise RuntimeError("AReaL dropped or duplicated an episode")
            if "error" in result:
                raise RuntimeError(result["error"])
            results[result["index"]] = result["episode"]
        return [results[index] for index in range(len(jobs))]
    finally:
        executor.destroy()
