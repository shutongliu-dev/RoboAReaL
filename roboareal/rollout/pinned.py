"""Native grouped workflow, with one immutable behavior policy per physical task."""

import asyncio
import atexit
from contextlib import ExitStack
import json
from pathlib import Path
import re
import secrets
from threading import Lock
from weakref import WeakKeyDictionary

from areal.api.io_struct import get_versioned_lora_name
from areal.api.workflow_api import RolloutWorkflow
from areal.infra import workflow_context
from areal.infra.workflow_executor import WorkflowContractError

from roboareal.inference.areal_proxy import PinnedEngine, serve_proxy
from roboareal.inference.episodes import call_disposition
from .cluster import _pool
from .ledger import GroupTally


class _EngineView:
    """Use AReaL's own request/retry loop with a session-local get_version."""

    def __init__(self, engine):
        self.engine = engine

    def __getattr__(self, name):
        return getattr(self.engine, name)

    def get_version(self):
        return self.engine.get_version()

    async def agenerate(self, req):
        # RemoteInfEngine.agenerate consults self.get_version on every resume.
        return await type(self.engine).agenerate(self, req)


class _SGLangWorkerEngine(PinnedEngine, _EngineView):
    # AReaL 2.1.1 selects SGLang tool-schema normalization by class name.
    pass


_lock = Lock()
_listener = None
_stack = ExitStack()
_failures = WeakKeyDictionary()
_failure_lock = Lock()


def _worker_admission(engine):
    # The v1 controller already limits all admissions. Its worker has a second
    # counter that never sees late rejections in RobotController.prepare_batch.
    # Use AReaL's own no-lag-limit convention on that local counter only. The
    # concurrency limit, global budget and per-episode lag checks stay intact.
    manager = engine.workflow_executor.staleness_manager
    with manager.lock:
        manager.max_staleness = int(1e12)


def _count_failure(engine):
    # AReaL instantiates a new workflow for every group. Share the streak
    # across groups on one engine without retaining it after destruction.
    with _failure_lock:
        count = _failures.get(engine, 0) + 1
        _failures[engine] = count
        return count


def close_proxy():
    global _listener
    with _lock:
        if _listener is not None:
            _stack.close()
            _listener = None
            atexit.unregister(close_proxy)


def worker_proxy(engine):
    # AReaL's v1 ASGI service has process-global session state. A rollout RPC
    # worker owns one inference engine and shares its loopback proxy across tasks.
    global _listener
    with _lock:
        if _listener is None:
            _listener = _stack.enter_context(serve_proxy(_SGLangWorkerEngine(engine)))
            atexit.register(close_proxy)
            engine.register_destroy_callback("robot-proxy", close_proxy)
        if _listener.engine.engine is not engine:
            raise RuntimeError("A pinned proxy cannot serve two inference engines")
        return _listener


def read_policy(update_path, name, revision):
    path = Path(update_path).parent / f"weight_update_v{revision}.robot.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    if record["revision"] != revision or not re.fullmatch("[0-9a-f]{64}", record["weight_sha256"]):
        raise ValueError("Missing or inconsistent LoRA publication")
    return dict(record, alias=get_versioned_lora_name(name, revision), kind="lora")


def select_interactions(records, capture, outcome, *, dispatch=None, prefix_budget=None):
    """Validate each export against a unique provider call, then cut at termination."""
    selected = {}
    for key, interaction in records.items():
        row = interaction.to_tensor_dict()
        ids = row["input_ids"].flatten().tolist()
        mask = row["loss_mask"].flatten().tolist()
        split = next((i for i, v in enumerate(mask) if v), 0)
        if not split or len(ids) != len(mask) or not all(mask[split:]):
            raise ValueError("Expected one response suffix per HF interaction")
        versions = row["versions"].flatten().tolist()
        if len(versions) != len(ids) or set(versions[split:]) != {capture.revision}:
            raise ValueError("Mixed behavior versions in robot rollout")
        times = capture.consume(ids[:split], ids[split:], row["logprobs"].flatten().tolist()[split:])
        if call_disposition(*times, **outcome["timing"]) != "train":
            continue
        # Some agents make a text-only planning call before observing the robot.
        # AReaL concat requires the same keys on visual and text rows.
        row.setdefault("multi_modal_input", [{}])
        row.setdefault("mm_token_type_ids", row["input_ids"].new_zeros(row["input_ids"].shape))
        interaction.rollout_reward = interaction.reward = outcome["reward"]
        for field in ("rewards", "original_rewards"):
            row[field] = row["rewards"].new_tensor([outcome["reward"]])
        if dispatch is not None:
            # Plain metadata stays readable on the controller, where AReaL keeps
            # only references to the token tensors.
            row["robot_dispatch"] = [dict(id=dispatch, revision=capture.revision)]
        selected[key] = interaction
    capture.check()
    if not selected:
        raise ValueError("No model call before the terminal action")
    if prefix_budget is not None:
        from .prefixes import pack_prefix_calls

        return pack_prefix_calls(selected, prefix_budget)
    return selected


def informative_group(data):
    rewards = data["rollout_group"].rewards
    return max(rewards) != min(rewards)


class PinnedRobotWorkflow(RolloutWorkflow):
    """AReaL creates this once per submit and shares it among grouped samples."""

    def __init__(
        self,
        *,
        robot,
        output,
        model_name,
        update_path,
        controller_managed=False,
        generation=None,
        pack_prefix_calls=False,
    ):
        self.robot, self.output, self.model_name = robot, output, model_name
        self.update_path = update_path
        self._controller_managed = controller_managed
        self.generation = generation
        self.pack_prefix_calls = pack_prefix_calls
        self._failed = False
        self._task = self._binding = self._tally = self._policy = self._ledger = None
        # The dataset index repeats across epochs. Keep separate dispatches distinct.
        self._dispatch_id = secrets.token_hex(16)

    async def arun_episode(self, engine, data):
        ctx = workflow_context.get()
        index = data["robot_group"]
        if type(index) is not int or not 0 <= index < self.robot["groups_per_epoch"]:
            raise WorkflowContractError("Invalid robot task index")
        # Capture before the first await, including when a sibling waits for a slot.
        task = (ctx.task_id, index)
        if self._binding is None:
            if self._controller_managed:
                _worker_admission(engine)
            self._task = task
            self._tally = GroupTally(self._dispatch_id, ctx.group_size)
            self._binding = asyncio.create_task(
                asyncio.to_thread(
                    read_policy, self.update_path, engine.config.lora_name, engine.get_version()
                )
            )
        if self._task != task:
            raise RuntimeError("A pinned workflow cannot be reused across tasks")
        outcome, reward, error = "failed", None, None
        try:
            pool = await asyncio.to_thread(_pool, self.robot, self.output, engine, self.generation)
            self._ledger = pool.ledger
            selected, reward = await self._sample(engine, pool, ctx, index)
            # drop_incomplete_group discards the entire task after a stale sample.
            outcome = "stale" if selected is None else "scored"
            return selected
        except asyncio.CancelledError:
            outcome = "cancelled"
            raise
        except Exception as exc:
            error = exc
            # Fixed-size AReaL batches replace normal failures indefinitely.
            # Escalate one failure per group via its native terminal channel.
            if not self._failed:
                self._failed = True
                count = _count_failure(engine)
                if count >= self.robot.get("max_failed_groups", 8):
                    raise WorkflowContractError(
                        f"{count} consecutive robot groups failed on this worker. "
                        f"Last error: {type(exc).__name__}. Check the rollout worker log."
                    ) from exc
            raise
        finally:
            settled = self._tally.finish(ctx.sample_idx, outcome, reward=reward, error=error)
            if settled and not self._failed and "cancelled" not in self._tally.outcomes.values():
                # Stale and equal-reward groups are legitimate sampling outcomes.
                with _failure_lock:
                    _failures.pop(engine, None)
            if settled and self._ledger is not None:
                self._ledger.append("group", **self._tally.record(self._policy, engine.get_version()))

    async def _sample(self, engine, pool, ctx, index):
        policy = self._policy = await asyncio.shield(self._binding)
        revision = policy["revision"]
        if pool.prefetch and ctx.sample_idx == 0:
            # Prefetch the actual dispatch, even under shuffling and work stealing.
            pool.prefetch.submit(pool.adapter.preview_reset, index)
        proxy = await asyncio.to_thread(worker_proxy, engine)

        def invoke(url, key):
            timing = {}
            dispatch = dict(id=self._dispatch_id, sample=ctx.sample_idx, size=ctx.group_size)
            reward = pool.run_proxy_episode(
                index,
                url,
                self.model_name,
                key,
                binding=policy,
                timing=timing,
                dispatch=dispatch,
                cancel=proxy.routes.closing,
            )
            return dict(reward=reward, timing=timing)

        limit = self.generation["max_new_tokens"] if self.generation else None
        records, capture, outcome = await proxy.interactions(invoke, revision, max_new_tokens=limit)
        if engine.get_version() - revision > engine.config.max_head_offpolicyness:
            return None, outcome["reward"]
        selected = select_interactions(
            records,
            capture,
            outcome,
            dispatch=self._dispatch_id,
            prefix_budget=limit if self.pack_prefix_calls else None,
        )
        return selected, outcome["reward"]
