"""Optional simulator work accounting, separate from policy-visible observations.

Durations can nest (e.g. MuJoCo's collision timer inside the step). They are
never added together to estimate wall time. Per-RPC samples are summarized
online in a bounded histogram. State, controls and pixels are never logged.
"""

import math
from collections import Counter, defaultdict
from contextlib import contextmanager
from time import perf_counter_ns


class StageMeter:
    """Single-owner, reset on every response, including on reused workers."""

    def __init__(self, enabled=False):
        self.enabled = enabled
        self.ns = Counter()
        self.counts = Counter()

    def count(self, key, n=1):
        if self.enabled:
            self.counts[key] += n

    def add(self, name, duration_ns, n=1):
        if self.enabled:
            self.ns[name] += duration_ns
            self.counts[name + "_calls"] += n

    def call(self, name, fn, /, *args, **kwargs):
        if not self.enabled:
            return fn(*args, **kwargs)
        start = perf_counter_ns()
        try:
            return fn(*args, **kwargs)
        finally:
            self.add(name, perf_counter_ns() - start)

    @contextmanager
    def span(self, name):
        if not self.enabled:
            yield
            return
        start = perf_counter_ns()
        try:
            yield
        finally:
            self.add(name, perf_counter_ns() - start)

    def drain(self):
        if not self.enabled or not (self.ns or self.counts):
            return None
        result = dict(ns=dict(self.ns), counts=dict(self.counts))
        self.ns.clear()
        self.counts.clear()
        return result


class Latency:
    """Keep exact totals/max and upper-bin quantiles (<= 6.25% bin width)."""

    def __init__(self):
        self.bins = Counter()
        self.total = self.n = self.peak = 0

    def record(self, ns):
        if type(ns) is not int or not 0 <= ns < 2**63:
            raise ValueError("Expected a nonnegative simulator duration in nanoseconds")
        width = 1 << max(0, ns.bit_length() - 5)
        upper = (ns + width - 1) // width * width
        self.bins[upper] += 1
        self.total += ns
        self.n += 1
        self.peak = max(self.peak, ns)

    def report(self):
        result = dict(n=self.n, total_ns=self.total, max_ns=self.peak)
        if self.n:
            result["mean_ns"] = self.total / self.n
            targets = {f"p{p}_ns": math.ceil(self.n * p / 100) for p in (50, 95, 99)}
            k = 0
            for ns, count in sorted(self.bins.items()):
                k += count
                for key, target in targets.items():
                    if k >= target:
                        result.setdefault(key, min(ns, self.peak))
        return result


class SimulationTotals:
    """Merge numeric receipts under the caller's lock. Quantiles are per RPC."""

    def __init__(self):
        self.timings = defaultdict(lambda: defaultdict(Latency))
        self.counts = defaultdict(Counter)

    def record(self, operation, payload):
        if not isinstance(payload, dict) or set(payload) != {"counts", "ns"}:
            raise ValueError("Bad simulator timing receipt")
        for key in ("counts", "ns"):
            fields = payload[key]
            if not isinstance(fields, dict) or len(fields) > 256:
                raise ValueError("Expected a bounded simulator timing receipt")
            table = self.counts if key == "counts" else self.timings
            if len(set(table.get(operation, ())) | fields.keys()) > 256:
                raise ValueError("Too many distinct simulator timing fields")
            for name, value in fields.items():
                if (
                    not isinstance(name, str)
                    or len(name) > 80
                    or not name.isascii()
                    or not name.replace("_", "").isalnum()
                    or type(value) is not int
                    or not 0 <= value < 2**63
                ):
                    raise ValueError("Invalid simulator timing field")
        for name, value in payload["ns"].items():
            self.timings[operation][name].record(value)
        self.counts[operation].update(payload["counts"])

    def report(self):
        return {
            op: dict(
                counts=dict(counts),
                stages={name: series.report() for name, series in self.timings[op].items()},
            )
            for op, counts in self.counts.items()
        }
