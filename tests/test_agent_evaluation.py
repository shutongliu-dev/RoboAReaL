import json
from pathlib import Path
import socket
import tempfile
from concurrent.futures import ThreadPoolExecutor
from threading import Event
import unittest
from unittest.mock import Mock, patch

from examples.blackbox_agent.manipulation import Cube
from roboareal.inference.launch import check_loopback_port
from roboareal.backends.publication import active_binding, read_binding
from roboareal.rollout.evaluate import case_record, panel, panel_registry, serving_fraction, summarize


class AgentEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.adapter = Cube(None, {"agents": ["ura", "qwen-code"]})
        self.tasks = self.adapter.evaluation_tasks([101])[:3]
        self.binding = {"alias": "v7", "weight_sha256": "a" * 64}

    def sample(self, task, binding, directory):
        return {
            "case": json.dumps(task),
            "policy_version": binding["weight_sha256"][:16],
            "metrics": {"success": False, "truncated": True},
            "agent": task["agent"],
            "identity": str(self.tasks.index(task)),
            "turns": [1, 2],
            "image_counts": [0, 2],
            "reward": 0,
            "tool_calls": ["run"],
            "wall_seconds": 0.25,
        }

    def test_fixed_balanced_held_out_panel(self):
        cases = self.adapter.evaluation_tasks([101, 102])
        self.assertEqual(len(cases), 16)
        self.assertEqual(len({json.dumps(t, sort_keys=True) for t in cases}), 16)
        for seeds in ([17], [101, 101], []):
            with self.assertRaises(ValueError):
                self.adapter.evaluation_tasks(seeds)

    def test_archived_full_model_has_an_independent_publication_fence(self):
        early = dict(self.binding, alias="v0", kind="full")
        late = dict(self.binding, kind="full", weight_sha256="b" * 64)
        with tempfile.TemporaryDirectory() as tmp:
            with panel_registry(tmp, [late]) as training, panel_registry(tmp, [early]) as replay:
                self.assertEqual(active_binding(replay), early)
                (training / "updating.json").touch()
                self.assertFalse((replay / "updating.json").exists())
                with self.assertRaises(FileNotFoundError):
                    read_binding(replay, late["alias"])
                self.assertEqual(active_binding(training), late)
            self.assertFalse(replay.exists())
            with self.assertRaises(ValueError), panel_registry(tmp, [early, late]):
                self.fail("two full-weight aliases cannot be active together")
            loras = [dict(x, kind="lora") for x in (early, late)]
            with panel_registry(tmp, loras) as shared:
                self.assertEqual(read_binding(shared, "v7"), loras[1])

    def test_serving_fraction_is_a_resumable_deployment_setting(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertEqual(serving_fraction(root, None), 0.38)
            (root / "startup-10.json").write_text("{}")
            (root / "startup-12.json").write_text('{"memory_fraction": 0.5}')
            self.assertEqual(serving_fraction(root, None), 0.5)
            self.assertEqual(serving_fraction(root, 0.45), 0.45)

    def test_equal_scores_and_truncated_outcomes_are_retained_on_resume(self):
        backend = Mock()
        backend.sample_task.side_effect = self.sample
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "panel"
            a = panel(backend, self.binding, self.tasks, path, 2)
            self.assertEqual((a["n"], a["hits"], a["truncated"], a["calls"]), (3, 0, 3, 6))
            self.assertEqual(a, panel(backend, self.binding, self.tasks, path, 2))
            self.assertEqual(backend.sample_task.call_count, 3)
            with self.assertRaises(ValueError):
                panel(backend, self.binding, self.tasks[::-1], path, 2)

    def test_transport_failure_keeps_all_other_outcomes(self):
        backend = Mock()

        def fail_one(task, binding, directory):
            if task == self.tasks[1]:
                raise OSError("unavailable")
            return self.sample(task, binding, directory)

        backend.sample_task.side_effect = fail_one
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "panel"
            with self.assertRaisesRegex(RuntimeError, "Incomplete"):
                panel(backend, self.binding, self.tasks, path, 2)
            backend.sample_task.side_effect = self.sample
            a = panel(backend, self.binding, self.tasks, path, 1)
            self.assertEqual(a["recovered_cases"], 1)
            self.assertEqual(backend.sample_task.call_count, 4)

    def test_interrupt_does_not_sample_the_rest_of_the_panel(self):
        backend, started = Mock(), []
        released = Event()

        class Pool(ThreadPoolExecutor):
            def shutdown(self, wait=True, *, cancel_futures=False):
                if wait:
                    released.set()
                super().shutdown(wait=wait, cancel_futures=cancel_futures)

        def slow(task, binding, directory):
            started.append(task)
            if len(started) > 1:
                self.assertTrue(released.wait(5))
            return self.sample(task, binding, directory)

        backend.sample_task.side_effect = slow
        tasks = self.adapter.evaluation_tasks([101, 102, 103])
        self.tasks = tasks
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "panel"
            with (
                patch("roboareal.rollout.evaluate.ThreadPoolExecutor", Pool),
                patch("builtins.print", side_effect=KeyboardInterrupt),
                self.assertRaises(KeyboardInterrupt),
            ):
                panel(backend, self.binding, tasks, path, 1)
            self.assertLessEqual(len(started), 2)
            self.assertEqual(len(list(path.glob("case-*.json"))), 1)
            self.assertEqual(panel(backend, self.binding, tasks, path, 4)["n"], len(tasks))

    def test_mixed_policies_are_rejected(self):
        with self.assertRaises(ValueError):
            case_record(
                self.tasks[0],
                self.binding,
                dict(self.sample(self.tasks[0], self.binding, None), policy_version="b" * 16),
            )
        with self.assertRaises(ValueError):
            summarize([{"digest": "a"}, {"digest": "b"}])

    def test_occupied_service_is_not_probed(self):
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            listener.listen()
            port = listener.getsockname()[1]
            with self.assertRaises(OSError):
                check_loopback_port(port)
        check_loopback_port(port)
