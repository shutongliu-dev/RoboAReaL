"""Optional real controls, contacts and EGL tests, also runnable on software EGL."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from recipes.libero.demonstrations import read_demo
from recipes.libero.env_adapter import LiberoAdapter
from recipes.libero.execution import Execution
from recipes.libero.rendering import RenderPool
from recipes.libero.worker import SPATIAL
from roboareal.backends.continuation import Recovery, SimulatorContinuation
from roboareal.backends.environment import WorkerMetrics
from roboareal.resource_plane import ResourceGateway
from roboareal.simulation.controls import RESET_VIEW, control_chunk
from roboareal.states import digest
from roboareal.transitions import TransitionCache

SPLIT = Execution(
    backend="lean",
    direct_controller=True,
    compact_kinematics=True,
    split_step=True,
    disable_energy=True,
    disable_sensors=True,
    lazy_render=True,
    cache_render=True,
    profile=True,
)


@unittest.skipUnless(os.environ.get("ROBOAREAL_TEST_NATIVE"), "requires a locally built extension")
class NativeExtensionTests(unittest.TestCase):
    def test_integrators_and_invalid_inputs_in_the_worker_interpreter(self):
        probe = subprocess.run(
            [os.environ.get("LIBERO_PYTHON", sys.executable), "-m", "recipes.libero.native.check"],
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(probe.returncode, 0, probe.stderr[-2000:])
        report = json.loads(probe.stdout)
        self.assertEqual(report["exact"], 9 if report["mujoco"] == "3.9.0" else 6)
        self.assertEqual(report["rejected"], 5)
        self.assertEqual(report["actuation"], {"ticks": 125, "invalid": 5})


@unittest.skipUnless(os.environ.get("ROBOAREAL_TEST_LIBERO"), "requires real LIBERO data and EGL")
class LiberoExecutionTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.python = os.environ["LIBERO_PYTHON"]
        self.device = int(os.environ.get("LIBERO_GPU", "0"))
        self.task = SPATIAL[0]
        initial, self.prefix, self.suffix = read_demo(Path(os.environ["ROBOAREAL_TEST_LIBERO"]), self.task, 2)
        self.options = {"initial": initial, RESET_VIEW: "state"}
        self.count = 0

    def worker(self, config, *, renderer=None):
        self.count += 1
        worker = LiberoAdapter(
            python=self.python,
            task=self.task,
            size=128,
            gpu=self.device,
            execution=config,
            renderer=renderer,
            log_path=self.root / f"world-{self.count}.log",
        )
        self.addCleanup(worker.close)
        return worker

    def check_equivalence(self, config):
        baseline = self.worker(Execution(profile=True))
        before = baseline.reset(2, self.options)
        contact = baseline.step(self.prefix)
        mid = baseline.snapshot()["physical"]
        final = baseline.step(self.suffix)
        after = baseline.snapshot()["physical"]
        self.assertTrue(final["success"])
        self.assertGreater(mid["gripper_contacts"], 0)
        self.assertGreater(
            baseline.metrics.simulation_profile()["step"]["counts"]["observable_update_calls"], 0
        )
        baseline.close()
        worker = self.worker(config)
        self.assertEqual(worker.reset(2, self.options), before)
        initial = worker.snapshot()
        cache = TransitionCache(16 << 20, options=dict(segment_controls=7, terminal=True, images=True))
        found, _ = cache.step(worker, self.prefix)
        self.assertEqual(digest(found), digest(contact))
        state = worker.snapshot()
        self.assertEqual(digest(mid), digest(state["physical"]))
        found, _ = cache.step(worker, self.suffix)
        self.assertEqual(digest(found), digest(final))
        self.assertEqual(digest(worker.snapshot()["physical"]), digest(after))
        worker.restore(state)
        result, receipt = cache.step(worker, self.suffix)
        self.assertTrue(receipt["reused"] and receipt["terminal"] and receipt["images_reused"])
        self.assertEqual(result, final)
        self.assertEqual(digest(worker.snapshot()["physical"]), digest(after))
        self.assert_physics_work(worker, config, final["step"])
        self.check_branch(worker, cache, initial)
        if config.bundle_reads:
            self.check_bundled_camera_reads(worker, initial, contact, mid)
        worker.restore(state)
        cache.step(worker, self.suffix)
        with self.assertRaisesRegex(RuntimeError, "live decision"):
            worker.step(self.prefix[:1])

    def assert_physics_work(self, worker, config, controls):
        counts = worker.metrics.simulation_profile()["step"]["counts"]
        self.assertEqual(counts["controls"], controls)
        self.assertEqual(counts["physics_substeps"], 25 * controls)
        self.assertNotIn("observable_update_calls", counts)
        self.assertEqual(counts["render_calls"], 4)
        if config.rigid_pipeline:
            self.assertEqual(counts["rigid_begin_calls"], counts["physics_substeps"])
            self.assertEqual(counts["rigid_end_calls"], counts["physics_substeps"])
        if config.native_actuation:
            self.assertEqual(counts["actuation_calls"], counts["physics_substeps"])

    def check_branch(self, worker, cache, initial):
        worker.restore(initial)
        other = control_chunk(self.prefix[:8], view="state")
        direct = worker.step(other)
        expected = worker.snapshot()
        worker.restore(initial)
        branched, partial = cache.step(worker, other)
        self.assertEqual(partial["reused_controls"], 7)
        self.assertEqual(digest(branched), digest(direct))
        self.assertEqual(digest(worker.snapshot()), digest(expected))

    def check_bundled_camera_reads(self, worker, initial, contact, mid):
        bundled = worker.metrics.bundled_reads()
        for op in ("snapshot", "progress", "state"):
            self.assertGreater(bundled[op], 0)
        # Both reads before the first motion use the ordinary reset state.
        self.assertEqual(worker.metrics.profile()["snapshot"]["calls"], 2)
        self.assertNotIn("observe_view", worker.metrics.profile())
        # The same command can end a program or precede a second tool call.
        shared = TransitionCache(1 << 20, options=dict(share_views=True, images=True))
        worker.restore(initial)
        hidden, _ = shared.step(worker, control_chunk(self.prefix, view="state"))
        self.assertEqual(hidden, {k: v for k, v in contact.items() if k != "images"})
        for expected_fills in (1, 0):
            worker.restore(initial)
            visible, receipt = shared.step(worker, self.prefix)
            self.assertEqual(visible, contact)
            self.assertEqual(receipt["camera_fills"], expected_fills)
            self.assertEqual(receipt["reused_controls"], len(self.prefix))
            self.assertEqual(digest(worker.snapshot()["physical"]), digest(mid))
        self.assertEqual(worker.metrics.simulation_profile()["observe"]["counts"]["render_calls"], 2)

    def test_split_matches_reference_at_contact_and_terminal(self):
        self.check_equivalence(SPLIT)

    @unittest.skipUnless(os.environ.get("ROBOAREAL_TEST_NATIVE"), "requires a locally built extension")
    def test_rigid_matches_reference_at_contact_and_terminal(self):
        self.check_equivalence(
            replace(SPLIT, backend="native", rigid_pipeline=True, native_actuation=True, bundle_reads=True)
        )

    @unittest.skipUnless(os.environ.get("ROBOAREAL_TEST_NATIVE"), "requires a locally built extension")
    def test_fused_osc_matches_on_restore_and_partial_hit(self):
        self.check_equivalence(
            replace(
                SPLIT,
                backend="native",
                rigid_pipeline=True,
                native_actuation=True,
                fused_osc=True,
                bundle_reads=True,
            )
        )

    def test_renderer_reconstructs_both_views_before_and_after_contact(self):
        local = self.worker(SPLIT)
        before = local.reset(2, {"initial": self.options["initial"]})
        contact = local.step(self.prefix)
        final = local.step(self.suffix)
        self.assertEqual(local.observe(), final)
        self.assertEqual(local.metrics.simulation_profile()["observe"]["counts"]["camera_cache_hits"], 2)
        local.close()
        gateway = ResourceGateway(self.root / "pool")
        self.addCleanup(gateway.close)
        gateway.attach_scheduler(dict(env=1, render=1))
        metrics = WorkerMetrics()
        headless_config = replace(SPLIT, strip_visual_assets=True)
        pool = RenderPool(
            gateway,
            {"window_ms": 0, "cache_bytes": 1 << 20},
            python=self.python,
            task=self.task,
            size=128,
            execution=headless_config,
            output=self.root,
            devices=[self.device],
            metrics=metrics,
        )
        headless = self.worker(headless_config, renderer=pool)
        stats = headless.metrics.simulation_profile()["open"]["counts"]
        self.assertEqual(stats["physics_texture_bytes"], 0)
        self.assertLess(
            stats["physics_model_bytes"],
            local.metrics.simulation_profile()["open"]["counts"]["local_model_bytes"],
        )
        self.assertEqual(digest(headless.reset(2, {"initial": self.options["initial"]})), digest(before))
        state = headless.snapshot()
        self.assertEqual(digest(headless.step(self.prefix)), digest(contact))
        self.assertEqual(digest(headless.step(self.suffix)), digest(final))
        headless.restore(state)
        self.assertEqual(digest(headless.observe()), digest(before))
        self.assertEqual(pool.cache.stats()["hits"], 1)
        self.assertEqual(metrics.simulation_profile()["render_batch"]["counts"]["render_calls"], 6)
        self.assertNotIn("render_calls", headless.metrics.simulation_profile()["step"]["counts"])

    def test_failure_after_internal_segment_uses_the_correct_view(self):
        slot = SimulatorContinuation(lambda _: self.worker(SPLIT), Recovery(interval=3))
        self.addCleanup(slot.close)
        slot.reset(2, self.options)
        partial = slot.step(control_chunk(self.prefix[:-3], view="progress"))
        self.assertNotIn("images", partial)
        self.assertNotIn("tcp", partial)
        old = slot.worker
        step = old.step
        expected = []

        def drop(action):
            expected.append((step(action), old.snapshot()))
            old.close()
            raise EOFError("injected lost reply")

        old.step = drop
        received = slot.step(self.prefix[-3:])
        self.assertEqual(digest(received), digest(expected[0][0]))
        self.assertEqual(digest(slot.snapshot()), digest(expected[0][1]))
        self.assertEqual(slot.restarts, 1)
        self.assertTrue(slot.step(self.suffix)["success"])


if __name__ == "__main__":
    unittest.main()
