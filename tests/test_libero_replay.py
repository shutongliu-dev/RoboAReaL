"""Test replay input and worker ownership without LIBERO or a graphics context."""

import json
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from recipes.libero.demonstrations import read_demo
from recipes.libero.execution_bench import compare
from recipes.libero.replay import launch_workers, load_groups, programs


class ReplayTests(unittest.TestCase):
    def test_export_retains_boundaries_and_omits_unrelated_agent_data(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        folder = root / "groups/0001"
        folder.mkdir(parents=True)
        task = dict(agent="ura", seed=5, offset=14)
        actions = ["lift", "transfer", "release"]
        metrics = dict(actions=actions, program_lengths=[2, 1], success=True, physics_steps=56)
        episode = dict(case=json.dumps(task), metrics=metrics, messages=["irrelevant agent history"])
        (folder / "rollouts.json").write_text(json.dumps(dict(group=1, episodes=[episode])))
        groups = load_groups(root, layout="recorded")
        expected = dict(task, actions=actions, program_lengths=[2, 1], success=True, steps=56)
        self.assertEqual(groups, [dict(group=1, episodes=[expected])])
        export = root / "choices.json"
        export.write_text(json.dumps(groups))
        self.assertEqual(load_groups(export, layout="recorded"), groups)

    def test_invalid_replay_inputs_fail_before_worker_startup(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        export = root / "choices.json"
        task = dict(agent="ura", seed=2, offset=14, actions=["lift"], success=False, steps=18)
        group = dict(group=0, episodes=[task])
        for invalid in (
            None,
            [],
            [{}],
            [dict(episodes=[])],
            [dict(episodes=[{}])],
            [group, dict(episodes=[task, task])],
            [dict(episodes=[dict(task, actions=[{}])])],
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                export.write_text(json.dumps(invalid))
                load_groups(export)
        export.write_text(json.dumps([group, dict(episodes=[])]))
        self.assertEqual(load_groups(export, limit=1), [group])
        with self.assertRaisesRegex(ValueError, "program_lengths"):
            load_groups(export, limit=1, layout="recorded")

    def test_a_failed_launch_also_closes_workers_after_the_failed_slot(self):
        closed = []

        def launch(slot, device):
            if slot == 1:
                raise RuntimeError("launch failed")
            return SimpleNamespace(close=lambda: closed.append((slot, device)))

        with self.assertRaisesRegex(RuntimeError, "launch failed"), ExitStack() as stack:
            launch_workers(stack, SimpleNamespace(environment=launch), (5, 8), 4)
        self.assertCountEqual(closed, [(0, 5), (2, 5), (3, 8)])

    def test_grasp_cut_requires_a_nonempty_prefix(self):
        for gripper in ([-1, -1], [1, -1]):
            data = ([0], [[g] for g in gripper])
            with (
                patch("recipes.libero.demonstrations.load_demo", return_value=data),
                self.assertRaises(ValueError),
            ):
                read_demo(".", "example", 0)

    def test_tool_boundaries(self):
        task = dict(actions=["lift", "transfer", "release"], program_lengths=[1, 2])
        self.assertEqual(programs(task, "recorded"), ["lift()", "transfer()\nrelease()"])
        self.assertEqual(programs(task, "pairs"), ["lift()\ntransfer()", "release()"])
        with self.assertRaises(ValueError):
            programs(dict(task, program_lengths=[2]), "recorded")

    def test_comparison_checks_the_physical_state_and_workload(self):
        row = dict(physical="a", observations="b", controls=1, success=True, commands=1, decisions=2)
        a = dict(workload="h", contract={}, episodes=1, rows=[row], episodes_s=1)
        b = dict(a, rows=[dict(row, physical="c")], episodes_s=2)
        self.assertEqual(compare(b, a)["mismatches"]["physical"], [0])
        self.assertFalse(compare(b, a)["exact"])
        with self.assertRaises(ValueError):
            compare(b, dict(a, workload="other"))
