"""Least estimated time to completion across identical immutable policy replicas."""

from collections import deque
from contextlib import contextmanager
import threading
import time


class StalePolicyError(ValueError):
    """The caller asked for a policy alias that has been retired."""


class ReplicaPool:
    def __init__(self, ports, *, probe_after_s=15.0):
        if probe_after_s is not None and probe_after_s <= 0:
            raise ValueError("Invalid idle interval")
        self.probe_after_s = probe_after_s
        self.last_completion = {}
        if not ports or len(ports) != len(set(ports)):
            raise ValueError("Expected distinct inference ports")
        self.lock = threading.Condition()
        self.disabled = set()
        self.bindings = {}
        # Full-weight in-place publication retires an alias while the single
        # resident model is rewritten. No lease may enter after retirement, and
        # the publisher waits for already-leased calls before the overwrite.
        self.retired = {}
        self.active_leases = {}
        self.cooldown = {}
        self.samples = {p: [] for p in ports}
        self.recent_views = {p: deque(maxlen=32) for p in ports}
        self.services = {port: dict(pending=0, calls=0, failures=0, latency=0.0) for port in ports}

    def admit(self, port, alias, digest):
        with self.lock:
            if port not in self.services or not alias or not digest:
                raise ValueError("Unknown endpoint or missing binding")
            if alias in self.retired:
                raise StalePolicyError(f"Policy alias {alias!r} is retired")
            previous = self.bindings.setdefault(alias, (digest, set()))
            if previous[0] != digest:
                raise ValueError("Policy alias collision")
            previous[1].add(port)

    def retire(self, alias, digest, *, timeout=30.0):
        """Invalidate an alias and wait for its already-leased requests to finish.

        This is a one-way fence: lease/admit calls fail immediately; the caller
        can overwrite the backend only after this method returns. Retirement is
        idempotent for the same digest.
        """
        with self.lock:
            if alias in self.retired:
                if self.retired[alias] != digest:
                    raise ValueError("Retiring the same alias with a different digest")
            else:
                entry = self.bindings.get(alias)
                if entry is None or entry[0] != digest:
                    raise ValueError("Unknown policy binding")
                self.retired[alias] = digest
            deadline = time.monotonic() + timeout
            while self.active_leases.get(alias, 0):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f"Policy lease barrier timed out for {alias}")
                self.lock.wait(remaining)
            self.bindings.pop(alias, None)
            self.lock.notify_all()

    def enable(self, port, enabled):
        with self.lock:
            if port not in self.services:
                raise KeyError(port)
            if enabled:
                self.disabled.discard(port)
            else:
                self.disabled.add(port)

    @contextmanager
    def lease(self, alias=None, digest=None, *, visual_key=None):
        with self.lock:
            if alias is not None and alias in self.retired:
                raise StalePolicyError(f"Policy alias {alias!r} has been retired")
            eligible = set(self.services) - self.disabled
            if self.bindings:
                entry = self.bindings.get(alias)
                if not entry or entry[0] != digest:
                    raise ValueError("Unknown policy binding")
                eligible.intersection_update(entry[1])
            if not eligible:
                raise RuntimeError("No active replica for this policy")
            now = time.monotonic()
            fresh = {p for p in eligible if self.cooldown.get(p, 0) <= now}
            # Avoid queuing behind a long-tail service while faster paths are available.
            known = [self.services[p]["latency"] for p in eligible if self.services[p]["calls"]]
            baseline = sum(known) / len(known) if known else 0.001

            def score(p):
                x = self.services[p]
                samples = self.samples[p]
                p90 = sorted(samples)[int(0.9 * len(samples))] if samples else baseline
                return ((x["pending"] + 1) * (0.6 * (x["latency"] or baseline) + 0.4 * p90), x["calls"], p)

            # A single slow startup can dominate a small latency sample forever.
            # Probe with one ordinary request under load. Do not duplicate generations.
            idle = [
                p
                for p in fresh
                if self.probe_after_s is not None
                and not self.services[p]["pending"]
                and p in self.last_completion
                and now - self.last_completion[p] >= self.probe_after_s
            ]
            probe = bool(idle) and any(self.services[p]["pending"] for p in fresh)
            port = min(idle, key=self.last_completion.get) if probe else min(fresh or eligible, key=score)
            # This is a placement hint only. The engine validates its own encoder cache keys.
            hint = (alias, digest, visual_key)
            if visual_key is not None and not probe and len(fresh) > 1:
                warm = [p for p in fresh if hint in self.recent_views[p]]
                if warm:
                    candidate = min(warm, key=score)
                    if score(candidate)[0] <= 1.1 * score(port)[0]:
                        port = candidate
                        service = self.services[port]
                        service["visual_routes"] = service.get("visual_routes", 0) + 1
            stats = self.services[port]
            stats["pending"] += 1
            if alias is not None:
                self.active_leases[alias] = self.active_leases.get(alias, 0) + 1
        start = time.monotonic()
        ok = False
        try:
            yield port
            ok = True
        finally:
            duration = time.monotonic() - start
            with self.lock:
                self.last_completion[port] = time.monotonic()
                if probe and ok:
                    self.samples[port] = []
                    stats["latency"] = 0.0
                    stats["probes"] = stats.get("probes", 0) + 1
                stats["pending"] -= 1
                stats["calls"] += 1
                stats["failures"] += int(not ok)
                if ok and visual_key is not None:
                    self.recent_views[port].append(hint)
                if not ok:
                    self.recent_views[port].clear()
                    self.cooldown[port] = time.monotonic() + 5
                self.samples[port] = (self.samples[port] + [duration])[-32:]
                stats["latency"] = 0.8 * stats["latency"] + 0.2 * duration if stats["latency"] else duration
                if alias is not None:
                    left = self.active_leases.get(alias, 1) - 1
                    if left:
                        self.active_leases[alias] = left
                    else:
                        self.active_leases.pop(alias, None)
                    self.lock.notify_all()
