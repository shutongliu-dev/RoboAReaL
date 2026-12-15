import tempfile
import unittest
from pathlib import Path

from roboareal.rollout.workspace import agent_workspace


class WorkspaceTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.scope = self.root / "tasks"
        self.first, self.second = self.root / "a", self.root / "b"
        self.first.mkdir()
        self.second.mkdir()
        self.task = dict(seed=1, name="../demo")

    def test_reuse_only_path_and_never_contents(self):
        with agent_workspace(self.scope, self.first, self.task) as original:
            self.assertEqual(original.parent, self.scope)
            (original / "memory").write_text("secret")
            with self.assertRaisesRegex(FileExistsError, "Busy or stale"):
                with agent_workspace(self.scope, self.second, self.task):
                    self.fail("Concurrent identical case shared state")
        with agent_workspace(self.scope, self.second, dict(reversed(list(self.task.items())))) as current:
            self.assertEqual(original, current)
            self.assertEqual(list(current.iterdir()), [])
        self.assertEqual((self.first / "workspace/memory").read_text(), "secret")
        self.assertEqual(list(self.scope.iterdir()), [])

    def test_preserve_failed_attempt_and_avoid_overwrite(self):
        with self.assertRaisesRegex(RuntimeError, "failed"):
            with agent_workspace(self.scope, self.first, self.task) as work:
                (work / "failed").touch()
                raise RuntimeError("failed")
        self.assertTrue((self.first / "workspace/failed").exists())
        with self.assertRaises(FileExistsError):
            with agent_workspace(self.scope, self.first, self.task):
                self.fail("Would replace an existing archive")
        with agent_workspace(None, self.first, self.task) as work:
            self.assertEqual(work, self.first)

    def test_detect_replaced_workspace(self):
        with self.assertRaisesRegex(RuntimeError, "identity"):
            with agent_workspace(self.scope, self.first, self.task) as work:
                work.rename(work.with_name("elsewhere"))
                work.mkdir()
        self.assertTrue(work.exists())
        self.assertFalse((self.first / "workspace").exists())
