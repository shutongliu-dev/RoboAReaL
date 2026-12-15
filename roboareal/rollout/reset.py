"""Opt-in sharing of deterministic environment setup across external episodes.

Only actions before agent launch are eligible. No policy output, tool effect,
reward, conversation or agent RNG is shared.
"""

from dataclasses import dataclass, field
import json
import time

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


def prepare_environment(episode, plan, cache, *, timeout):
    """Restore a verified copy or run the identical reset sequence on this worker."""
    started = time.perf_counter_ns()
    key = plan.key()
    gateway = episode.gateway
    env = gateway.environments
    sid = episode.environment_id
    offer = gateway.sessions.get(sid).capabilities
    can_share = offer.get("level", 0) >= 2 and _REQUIRED.issubset(offer.get("features", ()))
    record = dict(plan=key, actions=len(plan.actions))

    def replay():
        obs = env.reset(sid, plan.seed, plan.options)
        for action in plan.actions:
            if isinstance(obs, dict) and obs.get("terminated"):
                raise ValueError("Terminal observation inside the reset prefix")
            obs = env.step(sid, action)
        if isinstance(obs, dict) and obs.get("terminated"):
            raise ValueError("Terminal state cannot be an episode start")
        episode.observe()

    def produce():
        replay()
        state = env.snapshot(sid)
        return canonical({"state": state, "observation": digest(episode.observation)})

    if not cache.budget or not can_share:
        replay()
        record["source"] = "unsupported" if cache.budget and not can_share else "replay"
    else:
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
