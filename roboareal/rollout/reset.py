"""Opt-in sharing of deterministic environment setup across external episodes.

Only actions before agent launch are eligible. No policy output, tool effect,
reward, conversation or agent RNG is shared.
"""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import dataclass, field
from functools import partial
from threading import Lock
import json
import time

from roboareal.capabilities import CapabilityOffer
from roboareal.state_pages import canonical
from roboareal.states import digest


@dataclass(frozen=True)
class ResetPlan:
    """A user-declared reproducible simulator reset and scripted prefix.

    The adapter must include every scene-changing input in seed, options or
    actions. Namespace scopes the contract across different physics builds.
    Each action is one environment adapter call and may contain many controls.
    """
    namespace: str
    seed: int
    options: dict = field(default_factory=dict)
    actions: tuple = ()

    def key(self):
        if not self.namespace or not isinstance(self.namespace, str) or type(self.seed) is not int:
            raise ValueError("Reset plan requires a simulator namespace and integer seed")
        return digest(dict(namespace=self.namespace, seed=self.seed, options=self.options, actions=self.actions))


_REQUIRED = {"snapshot", "restore", "migrate", "controller_state", "rng", "pending_ops"}


def shareable(offer):
    return offer.level >= 2 and _REQUIRED.issubset(offer.features)


def replay_plan(plan, reset, step, observe):
    # A simulator may consume or normalize mutable arguments in place. Never
    # hand it the adapter's shared plan, including on the uncached path.
    obs = reset(plan.seed, deepcopy(plan.options))
    for action in plan.actions:
        if isinstance(obs, dict) and obs.get("terminated"):
            raise ValueError("Terminal observation inside the reset prefix")
        obs = step(deepcopy(action))
    if isinstance(obs, dict) and obs.get("terminated"):
        raise ValueError("Terminal state cannot be an episode start")
    return observe()


def encode(state, observation):
    return canonical({"state": state, "observation": digest(observation)})


class _SpeculationError(Exception):
    """Only a background producer failed. Retry on a foreground worker."""


class ResetPrefetch:
    """One explicitly provisioned producer, no queue of speculative work.

    Only an adapter's pure preview hook is called. A speculative failure
    leaves no cached value. Foreground callers that joined the same build
    can safely rerun the reset on their own worker.
    """
    def __init__(self, factory, cache):
        if not cache.budget:
            raise ValueError("Reset lookahead requires nonzero reset_cache_bytes")
        self.factory, self.cache = factory, cache
        self.worker = self.future = None
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="reset-lookahead")
        self.lock = Lock()
        self.counts = Counter()
        self.error = None
        self.closed = False

    def submit(self, plan_factory, *args):
        with self.lock:
            if self.closed:
                raise RuntimeError("Reset prefetcher is closed")
            if self.future is not None and not self.future.done():
                self.counts["busy"] += 1
                return False
            self.future = self.executor.submit(self._run, plan_factory, *args)
            return True

    def _drop(self):
        if self.worker is not None:
            worker, self.worker = self.worker, None
            try:
                worker.close()
            except Exception as exc:
                self.counts["close_errors"] += 1
                self.error = type(exc).__name__

    def _produce(self, plan):
        try:
            if self.worker is None:
                self.worker = self.factory()
            worker = self.worker
            offer = worker.capabilities
            if callable(offer):
                offer = offer()
            if isinstance(offer, dict):
                offer = CapabilityOffer.from_dict(offer)
            if not shareable(offer):
                raise ValueError("The preparation worker cannot share its state")
            obs = replay_plan(plan, worker.reset, worker.step, worker.observe)
            return encode(worker.snapshot(), obs)
        except Exception as error:
            raise _SpeculationError from error

    def _run(self, plan_factory, *args):
        started = time.perf_counter_ns()
        try:
            plan = plan_factory(*args)

            _, status = self.cache.get_sync(plan.key(), partial(self._produce, plan))
            self.counts[status] += 1
        except Exception as error:
            self.counts["failed"] += 1
            self.error = type(error.__cause__ or error).__name__
            self._drop()
        finally:
            self.counts["wall_ns"] += time.perf_counter_ns() - started

    def close(self):
        with self.lock:
            self.closed = True
            self.executor.shutdown(wait=True)
            self._drop()
            return dict(**self.counts, last_error=self.error)


def prepare_environment(episode, plan, cache, *, timeout):
    """Restore a verified copy or run the identical reset sequence on this worker."""
    started = time.perf_counter_ns()
    key = plan.key()
    gateway = episode.gateway
    env = gateway.environments
    sid = episode.environment_id
    offer = CapabilityOffer.from_dict(gateway.sessions.get(sid).capabilities)
    can_share = shareable(offer)
    record = dict(plan=key, actions=len(plan.actions))

    def replay():
        return replay_plan(plan, partial(env.reset, sid), partial(env.step, sid), episode.observe)

    def produce():
        obs = replay()
        return encode(env.snapshot(sid), obs)

    if not cache.budget or not can_share:
        replay()
        record["source"] = "unsupported" if cache.budget and not can_share else "replay"
    else:
        try:
            payload, record["source"] = cache.get_sync(key, produce, timeout=timeout)
        except _SpeculationError:
            record["prefetch_failed"] = True
            payload, record["source"] = cache.get_sync(key, produce, timeout=timeout)
        record["bytes"] = len(payload)
        saved = json.loads(payload)
        record["state"] = digest(saved["state"])
        if record["source"] != "miss":
            result = env.restore(sid, saved["state"])
            if not isinstance(result, dict) or result.get("verified") is not True:
                raise ValueError("The simulator did not verify the shared reset state")
            episode.observe()
            if digest(episode.observation) != saved["observation"]:
                raise ValueError("Shared reset observation differs from replay")
    record["ms"] = (time.perf_counter_ns() - started) / 1e6
    episode.metrics["reset"] = record
    gateway.trace.append("environment.prefix", session_id=sid, **record)
    return record
