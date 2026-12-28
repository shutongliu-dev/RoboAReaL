"""Version-pinned rollout groups for AReaL's asynchronous workflow queue."""

import asyncio
import math
import subprocess
import time
from collections import deque
from queue import Queue
from threading import Condition, Event

from areal.api.workflow_api import RolloutWorkflow
from areal.infra.workflow_executor import WorkflowContractError

from roboareal.backends.journal import read_json
from roboareal.backends.publication import active_binding, store_json
from roboareal.interfaces import RolloutGroupBackend
from roboareal.inference.episodes import AmbiguousTerminalCall


def policy_lag(current, behavior):
    if behavior < 0 or behavior > current:
        raise ValueError(f"Invalid behavior revision {behavior} for active revision {current}")
    return current - behavior


def reject_ready_group(manager):
    # AReaL already counted this result as accepted. Return capacity when it
    # expires in the ready queue after the completion filter accepted it.
    with manager.lock:
        manager.rollout_stat.accepted -= 1
        manager.rollout_stat.rejected += 1


class RolloutGroups(RolloutWorkflow):
    def __init__(self, args, registry, pool, *, backend: RolloutGroupBackend, backlog=((), 0), budget=None):
        self.args = args
        self.registry = registry
        self.pool = pool
        pending, next_id = backlog
        self.pending = deque(pending)
        self.next_id = next_id
        self.consumed = set()
        self.backend = backend
        self.budget = budget
        self.reserved = set()
        self.lock = Condition()
        self.paused = False
        self.collecting = set()
        self.stopping = Event()
        self.slots = Queue()
        for gpu in args.render_gpus:
            self.slots.put(gpu)

    def has_capacity(self):
        with self.lock:
            return (
                not self.stopping.is_set()
                and (self.budget is None or len(self.reserved) < self.budget)
                and (bool(self.pending) or self.next_id < self.args.max_groups)
            )

    def quiesce(self):
        """Fence admissions, then drain entire episodes, including gaps between model calls."""
        with self.lock:
            self.paused = True
            if not self.lock.wait_for(lambda: not self.collecting, timeout=self.args.episode_timeout * 2):
                raise TimeoutError(f"Pending groups blocked in-place publication: {sorted(self.collecting)}")

    def reopen(self):
        with self.lock:
            self.paused = False

    async def arun_episode(self, engine, data):
        # AReaL may ask for another group while the last optimizer step is
        # still running. Reserve only enough groups for the remaining steps.
        while not self.stopping.is_set():
            with self.lock:
                if not self.paused and (self.budget is None or len(self.reserved) < self.budget):
                    resuming = bool(self.pending)
                    if resuming or self.next_id < self.args.max_groups:
                        group_id = self.pending.popleft() if resuming else self.next_id
                        if not resuming:
                            self.next_id += 1
                        self.reserved.add(group_id)
                        self.collecting.add(group_id)
                        break
                    if not self.reserved - self.consumed:
                        # AReaL prefetches beyond the final admissible group.
                        # Drain pending decisions before reporting end of input.
                        return {"exhausted": True}
            await asyncio.sleep(0.05)
        else:
            return None
        try:
            return await self._collect(group_id, resuming)
        finally:
            with self.lock:
                self.collecting.remove(group_id)
                self.lock.notify_all()

    async def _collect(self, group_id, resuming):
        output = self.args.output / "groups" / f"{group_id:04d}"
        finished = output / "rollouts.json"
        if resuming:
            if finished.exists():
                return read_json(finished)
            admission = read_json(output / "admission.json")
        else:
            output.mkdir(parents=True)
            admission = {
                "group": group_id,
                "policy": active_binding(self.registry),
                "admitted_ns": time.time_ns(),
            }
            store_json(output / "admission.json", admission)
        binding = admission["policy"]
        if policy_lag(active_binding(self.registry)["revision"], binding["revision"]) > self.args.max_lag:
            store_json(
                output / "discard.json", {"reason": "stale_before_sampling", "checked_ns": time.time_ns()}
            )
            with self.lock:
                self.reserved.discard(group_id)
            return None
        try:
            rows = await self.backend(group_id, binding, output, self.slots, self.pool)
            rewards = [row["reward"] for row in rows]
            variable = getattr(self.backend, "incremental_pairs", False) is True
            if (
                (len(rows) not in (2, 4) if variable else len(rows) != self.args.group_size)
                or len({row["identity"] for row in rows}) != len(rows)
                or not all(math.isfinite(reward) for reward in rewards)
                or any(row["policy_version"] != binding["weight_sha256"][:16] for row in rows)
            ):
                raise ValueError("Rollout backend returned an invalid or mixed-policy group")
        except (OSError, subprocess.TimeoutExpired, AmbiguousTerminalCall) as error:
            with self.lock:
                self.reserved.discard(group_id)
            reason = (
                "ambiguous_terminal" if isinstance(error, AmbiguousTerminalCall) else "worker_unavailable"
            )
            store_json(
                output / "completion.json",
                {"accepted": False, "reason": reason, "checked_ns": time.time_ns(), "error": str(error)},
            )
            return None
        except Exception as error:
            raise WorkflowContractError(f"Rollout group {group_id} failed: {error}") from error
        result = {**admission, "completed_ns": time.time_ns(), "episodes": rows, "rewards": rewards}
        store_json(finished, result)
        return result

    def check(self, result, phase):
        current = active_binding(self.registry)["revision"]
        age = policy_lag(current, result["policy"]["revision"])
        reason = None
        if age > self.args.max_lag:
            reason = "stale"
        elif max(result["rewards"]) == min(result["rewards"]):
            reason = "equal_rewards"
        elif getattr(self.backend, "incremental_pairs", False) is True:
            from roboareal.allocation import corrected_advantages

            if not any(corrected_advantages(result["episodes"]).values()):
                reason = "equal_pairs"
        record = {
            "phase": phase,
            "group": result["group"],
            "active_revision": current,
            "behavior_revision": result["policy"]["revision"],
            "lag": age,
            "accepted": reason is None,
            "reason": reason,
            "checked_ns": time.time_ns(),
        }
        store_json(self.args.output / "groups" / f"{result['group']:04d}" / f"{phase}.json", record)
        with self.lock:
            if reason:
                self.reserved.discard(result["group"])
            elif phase == "consumption":
                self.consumed.add(result["group"])
        return record

    def accept(self, result):
        return result.get("exhausted") is True or self.check(result, "completion")["accepted"]
