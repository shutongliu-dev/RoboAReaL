"""Per-rank wall and CPU timings with optional nonblocking CUDA stream markers."""

import time


class StepClock:
    """Consecutive phases relative to the local start of an actor update.

    CUDA events are queried after the normal parameter digest or synchronization.
    Reading a report never waits for a stream or calls a collective.
    """

    def __init__(self, device_event=None):
        self.device_event = device_event
        self.stamps = []
        self._mark(None)

    def _mark(self, name):
        event = None
        if self.device_event is not None:
            event = self.device_event(enable_timing=True)
            event.record()
        self.stamps.append((name, time.perf_counter_ns(), time.process_time_ns(), event))

    def finish(self, stage):
        self._mark(stage)

    def report(self):
        phases = []
        start = self.stamps[0][1]
        for previous, current in zip(self.stamps, self.stamps[1:]):
            _, t0, cpu0, a = previous
            stage, t1, cpu1, b = current
            row = dict(stage=stage, offset_ns=t0 - start, elapsed_ns=t1 - t0, cpu_ns=cpu1 - cpu0)
            if b is not None and b.query() and a.query():
                row["stream_ms"] = a.elapsed_time(b)
            phases.append(row)
        return phases
