"""Gateway wall time needs unions of intervals, including prefetch and filtered groups."""

from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace as NS
import unittest

from roboareal.cli import main
from roboareal.rollout.trace_time import _durations, rollout_activity

SECOND = 10**9


class RolloutActivityTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.trial = NS(
            accounting=True,
            problems={},
            launches=[dict(deployment=dict(nodes=1))],
            updates=[
                NS(
                    revision=i,
                    batch_started_ns=a * SECOND,
                    batch_ready_ns=b * SECOND,
                    publish_started_ns=(b + 2) * SECOND,
                    published_ns=(b + 3) * SECOND,
                )
                for i, (a, b) in enumerate([(10, 15), (20, 24)], 1)
            ],
        )

    def trace(self, idx, events, *, finish=True, swapped=False):
        owner = f"{idx:032x}"
        folder = self.root / ("f" * 32) / owner / "gateway"
        folder.mkdir(parents=True)
        rows = [
            dict(kind="environment.open", session_id="env"),
            dict(kind="session.bind", session_id="foreign" if swapped else owner, environment_session="env"),
        ]
        for name, a, b in events:
            event = dict(
                kind=name,
                session_id=owner if name == "tool.call" else "env",
                started_ns=a * SECOND,
                ended_ns=b * SECOND,
            )
            if name == "environment.prefix":
                event.update(source="hit", actions=1, time_ns=b * SECOND, ms=(b - a) * 1000)
            elif name == "tool.call":
                event.update(ok=True, tool="run_program", arguments=["keep private"])
            elif name == "environment.step":
                event.update(transition={"reused": idx == 2})
            rows.append(event)
        if finish:
            rows.append(dict(kind="environment.close", session_id="env"))
        lines = [json.dumps(dict(r, seq=n)) for n, r in enumerate(rows, 1)]
        (folder / "resource-trace.jsonl").write_text("\n".join(lines) + "\n")

    def test_overlap_prefetch_cache_and_failed_episodes(self):
        # The controller only waits during [10, 15] and [20, 24].
        self.trace(1, [("environment.prefix", 8, 12), ("environment.step", 13, 21), ("tool.call", 12, 21)])
        self.trace(2, [("environment.step", 11, 14), ("environment.step", 22, 25)])
        self.trace(3, [("environment.step", 16, 18)])
        result = rollout_activity(self.root, self.trial)
        self.assertEqual(result["traces"], dict(read=3, missing=0, invalid_or_unfinished=0))
        self.assertEqual(result["rollout_wait_s"], 9)
        self.assertEqual(result["environment_s"], 8)
        self.assertEqual(result["environment_fraction_of_wait"], round(8 / 9, 6))
        self.assertEqual(result["prefix_s"], 2)
        self.assertEqual(result["step_s"], 7)
        self.assertEqual(result["reuse_s"], 5)
        self.assertEqual(result["tool_s"], 4)
        self.assertEqual([v["environment_s"] for v in result["by_update"]], [5, 3])
        self.assertNotIn("private", json.dumps(result))

    def test_missing_wrong_session_invalid_and_partial_traces(self):
        self.trace(1, [("environment.step", 10, 14)], swapped=True)
        self.trace(2, [("environment.step", 10, 14)], finish=False)
        self.trace(3, [("environment.step", 10, 14), ("environment.step", 11, 9)])
        (self.root / ("f" * 32) / ("a" * 32)).mkdir()
        result = rollout_activity(self.root, self.trial)
        self.assertIn("unavailable", result)
        self.assertEqual(result["traces"], dict(read=0, missing=1, invalid_or_unfinished=3))
        self.trace(4, [("environment.step", 11, 12)])
        self.assertEqual(rollout_activity(self.root, self.trial)["environment_s"], 1)

    def test_environment_overlap_unions_workers_and_clips_at_publication(self):
        self.trace(1, [("environment.step", 14, 16), ("environment.step", 24, 27)])
        self.trace(2, [("environment.step", 15, 16)])
        result = rollout_activity(self.root, self.trial)
        self.assertEqual(result["environment_during_train_s"], 3)
        self.assertEqual(result["train_with_environment_fraction"], 0.75)
        self.assertEqual(result["gpu"], {})

    def test_absent_or_ambiguous_clocks_suppress_timing(self):
        with redirect_stdout(StringIO()) as out:
            main(["cluster-report", str(self.root), "--rollout-timing"])
        self.assertIn("unavailable", json.loads(out.getvalue())["rollout_timing"])
        with redirect_stdout(StringIO()) as out:
            main(["cluster-report", str(self.root)])
        self.assertNotIn("rollout_timing", json.loads(out.getvalue()))
        self.trace(1, [("environment.step", 10, 15)])
        self.trial.launches[0]["deployment"]["nodes"] = 2
        self.assertIn("unavailable", rollout_activity(self.root, self.trial))
        self.trial.launches[0]["deployment"]["nodes"] = 1
        self.trial.updates[1].batch_started_ns = 14 * SECOND
        self.assertIn("unavailable", rollout_activity(self.root, self.trial))

    def test_confirmed_timeouts_count_even_without_a_trace_but_never_guess_from_exit_codes(self):
        def process(i, **extra):
            identity = f"{i:032x}"
            folder = self.root / ("f" * 32) / identity
            folder.mkdir(exist_ok=True, parents=True)
            receipt = dict(
                started_ns=9 * SECOND,
                ended_ns=22 * SECOND,
                timed_out=True,
                exit_code=143,
                session_id=identity,
                argv=["private argument"],
            )
            receipt.update(extra)
            (folder / "process.json").write_text(json.dumps(receipt))
            return folder

        process(1)
        result = rollout_activity(self.root, self.trial)
        self.assertIn("unavailable", result)
        self.assertEqual(result["unscored"]["timed_out"], 1)
        self.trace(2, [("tool.call", 11, 12), ("tool.call", 13, 14), ("environment.step", 13, 14)])
        process(2)
        process(3, timed_out=False)
        process(4, session_id="wrong")
        process(5, timed_out=1)
        process(6, ended_ns=SECOND)
        process(7).joinpath("episode.json").write_text("{}")
        self.trace(8, [("tool.call", 11, 12)])
        result = rollout_activity(self.root, self.trial)
        self.assertEqual(
            result["unscored"],
            dict(
                no_process_receipt=1,
                invalid_process_receipt=3,
                timed_out=2,
                other_finished=1,
                timeouts_with_trace=1,
                timeout_tool_calls=2,
                timeout_environment_steps=1,
                timeout_process_s=26,
                timeout_in_wait_s=7,
            ),
        )
        self.assertNotIn("private", json.dumps(result))

    def test_against_discrete_occupancy(self):
        rng = random.Random(812)
        waits = [(5, 9), (9, 9), (10, 19), (20, 25)]
        for _ in range(100):
            periods = [sorted((rng.randrange(30), rng.randrange(30))) for _ in range(rng.randrange(12))]
            occupied = {i for a, b in periods for i in range(a, b)}
            self.assertEqual(
                _durations(waits, periods), [len(occupied.intersection(range(a, b))) for a, b in waits]
            )
