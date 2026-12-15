"""Reuse only a verified simulator transition. The agent and its tools still run."""

from copy import deepcopy
import json
from time import perf_counter_ns

from .capabilities import CapabilityError, CapabilityOffer
from .reuse import PrefixCache
from .state_pages import canonical
from .states import digest


class TransitionCache:
    """Single-flight simulation keyed by the full live state, contract and action.

    A hit installs a checkpoint into the caller's own simulator. Its cameras
    produce the observation locally. A terminal transition has no restorable
    successor, so each caller must execute it. Never cache agent side effects.
    """

    def __init__(self, budget, *, timeout=None):
        self.entries = PrefixCache(budget)
        self.timeout = timeout

    def check(self, offer):
        if callable(offer):
            offer = offer()
        if isinstance(offer, dict):
            offer = CapabilityOffer.from_dict(offer)
        if (not isinstance(offer, CapabilityOffer) or not offer.replay_safe
                or offer.metadata.get("deterministic_transitions") is not True):
            raise CapabilityError("Transition reuse requires a deterministic isolated simulator")

    def step(self, adapter, action):
        start = perf_counter_ns()
        self.check(getattr(adapter, "capabilities", None))
        contract = getattr(adapter, "contract", None)
        if callable(contract):
            contract = contract()
        if not contract:
            raise CapabilityError("Transition reuse needs a nonempty simulator contract")
        parent = adapter.snapshot()
        key = digest(dict(contract=contract, parent=parent, action=action))
        result = None

        def advance():
            nonlocal result
            result = adapter.step(deepcopy(action))
            if not isinstance(result, dict):
                raise ValueError("Transition reuse requires a complete observation dictionary")
            if result.get("terminated"):
                return b""
            return canonical({"state": adapter.snapshot(), "observation": digest(result)})

        payload, source = self.entries.get_sync(
            key, advance, size=lambda value: len(value) + len(key), timeout=self.timeout)
        reused = source != "miss" and bool(payload)
        if reused:
            saved = json.loads(payload)
            expected = digest(saved["state"])
            receipt = adapter.restore(saved["state"])
            if (not isinstance(receipt, dict) or receipt.get("verified") is not True
                    or digest(adapter.snapshot()) != expected):
                raise ValueError("Transition checkpoint was not restored exactly")
            result = adapter.observe()
            if digest(result) != saved["observation"]:
                raise ValueError("Observation diverged after transition reuse")
        elif source != "miss":
            result = adapter.step(deepcopy(action))
            if not result.get("terminated"):
                raise ValueError("Deterministic terminal transition changed")
        return result, dict(key=key, source=source, reused=reused, terminal=not payload,
                            payload_bytes=len(payload), elapsed_ns=perf_counter_ns() - start)
