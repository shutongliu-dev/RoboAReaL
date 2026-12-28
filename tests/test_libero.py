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

        self.start, self.prefix, self.suffix = read_demo(
            Path(os.environ["ROBOAREAL_TEST_LIBERO"]), SPATIAL[0], 0
        )
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name)

    def worker(self, i):
        w = LiberoAdapter(
            python=os.environ["LIBERO_PYTHON"],
            task=SPATIAL[0],
            gpu=os.environ.get("LIBERO_GPU", "0"),
            log_path=self.directory / f"sim{i}.log",
        )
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

    def test_lost_reply_after_real_contact_is_replayed_in_a_fresh_world(self):
        from roboareal.backends.continuation import Recovery, SimulatorContinuation

        seen = []

        def launch(generation):
            worker = self.worker(generation)
            seen.append(worker)
            return worker

        slot = SimulatorContinuation(launch, Recovery(interval=3))
        self.addCleanup(slot.close)
        # Demo 2 catches changes to the column-major Jacobian layout on reset.
        from recipes.libero.branch_bench import read_demo

        start, prefix, suffix = read_demo(Path(os.environ["ROBOAREAL_TEST_LIBERO"]), SPATIAL[0], 2)
        slot.reset(2, {"initial": start})
        contact = slot.step(prefix)
        self.assertGreater(slot.snapshot()["physical"]["gripper_contacts"], 0)
        completed = []

        def lose_reply(controls):
            w = seen[0]
            completed.append((w.step_original(controls), w.snapshot()))
            w.close()
            raise BrokenPipeError("dropped response after simulated release")

        seen[0].step_original = seen[0].step
        seen[0].step = lose_reply
        events = []
        with slot.events(events.append):
            self.assertEqual(slot.observe(), contact)
            result = slot.step(suffix)
            self.assertEqual(len(seen), 2)
            self.assertTrue(seen[0].client.closed)
            self.assertEqual(digest(result), digest(completed[0][0]))
            self.assertEqual(digest(slot.snapshot()), digest(completed[0][1]))
            self.assertEqual(events[-1]["replayed"], 1)
            self.assertTrue(result["success"])
