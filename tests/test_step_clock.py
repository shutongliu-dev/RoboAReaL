"""A pending CUDA marker must never block a training rank."""

import unittest
from unittest.mock import patch

from roboareal.trainer.profiling import StepClock


class Event:
    def __init__(self, *, enable_timing):
        self.ready = False

    def record(self):
        pass

    def query(self):
        return self.ready

    def elapsed_time(self, other):
        if not self.ready or not other.ready:
            raise AssertionError("Pending stream read")
        return 2.5


class ProfileTests(unittest.TestCase):
    def test_nonblocking_and_consecutive_phases(self):
        with (
            patch("time.perf_counter_ns", side_effect=[10, 13, 22]),
            patch("time.process_time_ns", side_effect=[30, 36, 42]),
        ):
            clock = StepClock(Event)
            clock.finish("collate")
            clock.finish("score")
        first, second = clock.report()
        self.assertEqual(first, dict(stage="collate", offset_ns=0, elapsed_ns=3, cpu_ns=6))
        self.assertEqual(second["elapsed_ns"], 9)
        self.assertEqual(second["offset_ns"], 3)
        for stamp in clock.stamps[:2]:
            stamp[-1].ready = True
        self.assertEqual(clock.report()[0]["stream_ms"], 2.5)
        self.assertNotIn("stream_ms", clock.report()[1])

    def test_cpu_only(self):
        clock = StepClock()
        clock.finish("collate")
        self.assertNotIn("stream_ms", clock.report()[0])
