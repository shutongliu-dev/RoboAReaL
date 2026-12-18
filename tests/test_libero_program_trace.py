"""Check reconstruction only from complete, unambiguous legacy gateway receipts."""

import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

from recipes.libero.replay import load_groups
from roboareal.simulation.controls import control_chunk


class ProgramTraceTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.group = self.root / "groups/0004"
        self.trace = self.group / "agent/gateway/resource-trace.jsonl"
        self.trace.parent.mkdir(parents=True)
        self.episode = dict(
            identity="agent",
            case=json.dumps(dict(agent="ura", seed=1, offset=14)),
            tool_calls=["run_program"] * 3,
            metrics=dict(actions=["lift", "transfer", "release"], success=True, physics_steps=54),
        )
        self.events = [
            dict(kind="session.bind", session_id="agent", environment_session="world"),
            self.motion(7, 1, 2),  # reset motion
            dict(kind="environment.prefix", session_id="world"),
            self.program(3, 4),  # invalid or no-op tool invocation
            self.motion(18, 6, 7),
            self.motion(28, 8, 9),
            self.program(5, 10),
            self.motion(10, 12, 13),
            self.program(11, 14),
        ]
        for i, event in enumerate(self.events, 1):
            event["seq"] = i

    @staticmethod
    def motion(length, start, end):
        return dict(
            kind="environment.step",
            session_id="world",
            action=[[0.0] * 7] * length,
            started_ns=start,
            ended_ns=end,
        )

    @staticmethod
    def program(start, end):
        return dict(
            kind="tool.call", session_id="agent", tool="run_program", ok=True, started_ns=start, ended_ns=end
        )

    def read(self, events):
        path = self.group / "rollouts.json"
        path.write_text(json.dumps(dict(group=4, episodes=[self.episode])))
        self.trace.write_text("".join(json.dumps(event) + "\n" for event in events))
        return load_groups(self.root, layout="recorded", limit=1)[0]["episodes"][0]

    def test_only_executed_calls_are_exported(self):
        # A later unselected group need not keep its original gateway log.
        other = self.root / "groups/0005"
        other.mkdir()
        (other / "rollouts.json").write_text(json.dumps(dict(group=5, episodes=[self.episode])))
        row = self.read(self.events)
        self.assertEqual(row["program_lengths"], [2, 1])
        self.assertEqual(
            set(row), {"agent", "seed", "offset", "actions", "steps", "success", "program_lengths"}
        )
        self.assertNotIn("program_lengths", load_groups(self.root, limit=1)[0]["episodes"][0])
        with self.assertRaisesRegex(ValueError, "Missing"):
            load_groups(self.root, layout="recorded")

    def test_empty_programs_only_and_explicit_lengths(self):
        self.episode["metrics"].update(actions=[], physics_steps=0)
        self.episode["tool_calls"] = ["run_program"]
        self.assertEqual(self.read(self.events[:4])["program_lengths"], [])
        self.episode["metrics"]["program_lengths"] = []
        self.assertEqual(self.read([])["program_lengths"], [])

    def test_a_projected_observation_does_not_change_the_command_count(self):
        self.events[4]["action"] = control_chunk(self.events[4]["action"], view="state")
        self.assertEqual(self.read(self.events)["program_lengths"], [2, 1])
        self.events[4]["action"]["view"] = "unknown"
        with self.assertRaisesRegex(ValueError, "view"):
            self.read(self.events)

    def test_ambiguous_or_mismatched_evidence_is_never_guessed(self):
        for index, changes in (
            (0, dict(environment_session="other")),
            (0, dict(seq=True)),
            (2, dict(kind="environment.open")),
            (3, dict(ok=False)),
            (4, dict(seq=7)),
            (4, dict(action=[[0] * 7] * 28)),
            (4, dict(session_id="wrong")),
            (4, dict(started_ns=4)),
            (5, dict(ended_ns=30)),
            (6, dict(started_ns=True)),
            (6, dict(session_id="wrong")),
            (8, dict(started_ns=9)),
            (8, dict(tool="finish_task")),
        ):
            with self.subTest(index=index, changed=list(changes)), self.assertRaises(ValueError):
                events = deepcopy(self.events)
                events[index].update(changes)
                self.read(events)

    def test_recovery_rejects_a_nonlocal_episode_directory(self):
        for identity in ("..", "../agent", "", "other/agent", None):
            self.episode["identity"] = identity
            with self.subTest(identity=identity), self.assertRaisesRegex(ValueError, "identity"):
                self.read(self.events)
