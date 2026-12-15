"""Optional integration regressions using a real LIBERO worker and public demonstrations."""

import os
from pathlib import Path
import tempfile
import unittest

from recipes.libero.env_adapter import LiberoAdapter
from recipes.libero.worker import SPATIAL
from roboareal.states import digest


@unittest.skipUnless(os.environ.get("ROBOAREAL_TEST_LIBERO"), "requires a LIBERO dataset and EGL rendering")
class LiberoTests(unittest.TestCase):
    def setUp(self):
        from recipes.libero.branch_bench import read_demo
        self.start, self.prefix, self.suffix = read_demo(Path(os.environ["ROBOAREAL_TEST_LIBERO"]), SPATIAL[0], 0)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name)

    def worker(self, i):
        w = LiberoAdapter(python=os.environ["LIBERO_PYTHON"], task=SPATIAL[0],
                          gpu=os.environ.get("LIBERO_GPU", "0"), log_path=self.directory / f"sim{i}.log")
        self.addCleanup(w.close)
        return w

    def test_contact_reset_restore_and_fresh_process(self):
        a, b = self.worker(0), self.worker(1)

        def initial():
            a.reset(0, {"initial": self.start})
            return a.step(self.prefix)

        start = initial()
        saved = a.snapshot()
        self.assertGreater(saved["physical"]["gripper_contacts"], 0)
        expected = a.step(self.suffix)
        after = a.snapshot()
        b.restore(saved)
        self.assertEqual(digest(b.observe()), digest(start))
        self.assertEqual(digest(b.step(self.suffix)), digest(expected))
        self.assertEqual(digest(b.snapshot()), digest(after))
        self.assertEqual(digest(initial()), digest(start))
        self.assertEqual(digest(a.snapshot()), digest(saved))

    def test_contract_mismatch_is_terminal_for_worker(self):
        a = self.worker(0)
        a.reset(1)
        state = a.snapshot()
        state["contract"]["model"] = "incompatible"
        with self.assertRaisesRegex(RuntimeError, "Incompatible"):
            a.restore(state)
        self.assertTrue(a.client.closed)
