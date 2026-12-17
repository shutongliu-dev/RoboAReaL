"""Single-flight physical transitions at command and optional control boundaries."""

from copy import deepcopy
from dataclasses import dataclass
import json
from time import perf_counter_ns

from .capabilities import CapabilityError, CapabilityOffer
from .reuse import PrefixCache
from .simulation.controls import checked_chunk, observe_view, requested_view, split_controls
from .state_pages import canonical
from .states import digest


@dataclass(frozen=True)
class TransitionOptions:
    """Extra capabilities are opt-in. No change to existing level-2 adapters."""

    segment_controls: int = 0
    terminal: bool = False
    images: bool = False
    share_views: bool = False

    def __post_init__(self):
        if type(self.segment_controls) is not int or self.segment_controls < 0:
            raise ValueError("segment_controls must be a nonnegative integer")
        if any(type(flag) is not bool for flag in (self.terminal, self.images, self.share_views)):
            raise ValueError("terminal, images and share_views must be booleans")
        if self.share_views and not self.images:
            raise ValueError("Sharing views requires image caching")

    @classmethod
    def parse(cls, options):
        if options is None:
            return cls()
        if not isinstance(options, dict) or set(options) - {"segment_controls", "terminal", "images", "share_views"}:
            raise ValueError("Expected transition_options with segment_controls, terminal, images or share_views")
        return cls(**options)


class TransitionCache:
    """Cache a simulator transition, never a tool call or an agent decision.

    Exact command hits use one restore, even when the miss path materializes
    intermediate control boundaries. All levels compete for the same byte
    budget. Terminal worlds can be restored only into an explicitly sealed
    endpoint that refuses further actions until reset or a live restore.
    """

    def __init__(self, budget, *, timeout=None, options=None):
        self.entries = PrefixCache(budget)
        self.timeout = timeout
        self.options = TransitionOptions.parse(options)

    def check(self, offer):
        if callable(offer):
            offer = offer()
        if isinstance(offer, dict):
            offer = CapabilityOffer.from_dict(offer)
        if (not isinstance(offer, CapabilityOffer) or not offer.replay_safe
                or offer.metadata.get("deterministic_transitions") is not True):
            raise CapabilityError("Transition reuse requires a deterministic isolated simulator")
        for enabled, feature in ((self.options.terminal, "terminal_restore"),
                                 (self.options.images, "deterministic_images"),
                                 (self.options.share_views, "state_projection_v1"),
                                 (self.options.segment_controls or self.options.images, "control_chunks_v1")):
            if enabled and offer.metadata.get(feature) is not True:
                raise CapabilityError(f"Simulator did not advertise {feature}")
        return offer

    def _add_images(self, adapter, observation, key, receipt):
        """A state-only producer paid for physics. Render once at the first visible decision."""
        def render():
            full = adapter.observe()
            if (not isinstance(full, dict) or not isinstance(full.get("images"), dict)
                    or digest({k: v for k, v in full.items() if k != "images"}) != digest(observation)):
                raise ValueError("Camera observation diverged from its state projection")
            return canonical(dict(images=full["images"], observation=digest(full)))

        payload, source = self.entries.get_sync(
            key, render, size=lambda value: len(value) + len(key), timeout=self.timeout)
        saved = json.loads(payload)
        result = dict(observation, images=saved["images"])
        if digest(result) != saved["observation"]:
            raise ValueError("Observation diverged during camera reuse")
        receipt.update(images_reused=source != "miss", camera_fills=int(source == "miss"),
                       payload_bytes=receipt["payload_bytes"] + len(payload))
        return result

    def _restore(self, adapter, payload, view, receipt):
        saved = json.loads(payload)
        state = saved["state"]
        expected = digest(state)
        install = adapter.restore_terminal if saved["terminal"] else adapter.restore
        installed = install(state)
        if (not isinstance(installed, dict) or installed.get("verified") is not True
                or digest(adapter.snapshot()) != expected):
            raise ValueError("Transition checkpoint was not restored exactly")
        if "images" in saved:
            # The images are immutable bytes from this exact state and action.
            # Re-read everything else locally. Default mode re-renders too.
            result = dict(observe_view(adapter, "state"), images=saved["images"])
        else:
            result = observe_view(adapter, saved["view"])
        if digest(result) != saved["observation"]:
            raise ValueError("Observation diverged after transition reuse")
        if saved["terminal"] or saved["view"] == view:
            if "images" in saved:
                receipt["images_reused"] = True
            return result
        if not self.options.share_views or {saved["view"], view} != {"state", "full"}:
            raise ValueError("Incompatible observation projection")
        receipt["cross_view_hits"] = 1
        if view == "state":
            return {k: v for k, v in result.items() if k != "images"}
        image_key = digest(dict(camera_for=receipt["key"], state=expected))
        return self._add_images(adapter, result, image_key, receipt)

    def step(self, adapter, action):
        started = perf_counter_ns()
        offer = self.check(getattr(adapter, "capabilities", None))
        contract = getattr(adapter, "contract", None)
        if callable(contract):
            contract = contract()
        if not contract:
            raise CapabilityError("Transition reuse needs a nonempty simulator contract")
        controls_v1 = offer.metadata.get("control_chunks_v1") is True
        stride = self.options.segment_controls
        if stride or self.options.share_views:
            action = checked_chunk(action, offer.metadata)
        parent = adapter.snapshot()
        segments = []

        def execute():
            if not stride or len(action["controls"]) <= stride:
                return adapter.step(deepcopy(action))
            before = parent
            for index, part in enumerate(split_controls(action, stride)):
                if index:
                    before = adapter.snapshot()
                obs, item = self._one(adapter, contract, before, part, controls_v1,
                                      lambda: adapter.step(deepcopy(part)))
                segments.append(item)
                if obs["terminated"]:
                    break
            return obs

        result, receipt = self._one(adapter, contract, parent, action, controls_v1, execute)
        if segments:
            receipt["segments"] = len(segments)
            receipt["reused_segments"] = sum(int(s["reused"]) for s in segments)
            receipt["reused_controls"] = sum(s["reused_controls"] for s in segments)
            receipt["shared_segments_inflight"] = sum(int(s["reused"] and s["source"] == "coalesced")
                                                       for s in segments)
            receipt["reused"] = receipt["reused_controls"] == receipt["controls"]
            receipt["images_reused"] = segments[-1].get("images_reused", False)
            for field in ("cross_view_hits", "camera_fills"):
                if field in segments[-1]:
                    receipt[field] = segments[-1][field]
        receipt["elapsed_ns"] = perf_counter_ns() - started
        return result, receipt

    def _one(self, adapter, contract, parent, action, controls_v1, execute):
        view = requested_view(action) if controls_v1 else "full"
        # A progress boundary skips forward dynamics and must stay distinct.
        if self.options.share_views and view in ("state", "full"):
            key = digest(dict(contract=contract, parent=parent, projected_controls=action["controls"]))
        else:
            key = digest(dict(contract=contract, parent=parent, action=action))
        result = None

        def advance():
            nonlocal result
            result = execute()
            if not isinstance(result, dict):
                raise ValueError("Transition reuse requires an observation dictionary")
            terminal = bool(result.get("terminated"))
            if terminal and not self.options.terminal:
                return b""
            saved = dict(state=adapter.snapshot(), observation=digest(result),
                         terminal=terminal, view="full" if terminal else view)
            if self.options.images and saved["view"] == "full":
                if not isinstance(result.get("images"), dict):
                    raise ValueError("Expected image dictionary at a full observation")
                saved["images"] = result["images"]
            return canonical(saved)

        payload, source = self.entries.get_sync(
            key, advance, size=lambda value: len(value) + len(key), timeout=self.timeout)
        reused = source != "miss" and bool(payload)
        receipt = dict(key=key, source=source, reused=reused, payload_bytes=len(payload))
        if controls_v1:
            receipt["images_reused"] = False
        if reused:
            result = self._restore(adapter, payload, view, receipt)
        elif source != "miss":
            # A marker from a simulator without terminal installation support.
            result = adapter.step(deepcopy(action))
            if not result.get("terminated"):
                raise ValueError("Deterministic terminal transition changed")
        receipt["terminal"] = bool(result.get("terminated"))
        if controls_v1:
            n = result["step"] - parent["physical"]["step"]
            if type(n) is not int or n <= 0:
                raise ValueError("Simulator did not advance the control clock")
            receipt.update(controls=n, reused_controls=n if reused else 0)
        return result, receipt
