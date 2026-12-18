"""Controller contracts and per-tick comparisons without a simulator installation."""

import struct
import unittest
from types import SimpleNamespace

from recipes.libero.dynamics_bench import settings_for, summarize
from recipes.libero.execution import Execution
from recipes.libero.execution_study import job_templates
from recipes.libero.torque_audit import compare_torques


class FeedbackTests(unittest.TestCase):
    def test_training_seed_is_opt_in_and_does_not_change_the_replay(self):
        original = job_templates()
        for name, job in job_templates(training_seed=0).items():
            self.assertEqual(job["training"].pop("seed"), 0)
            self.assertEqual(job, original[name])
        for invalid in (-1, True, 2**31):
            with self.assertRaisesRegex(ValueError, "training seed"):
                job_templates(training_seed=invalid)

    def test_engine_timers_apply_to_every_arm_including_stock_physics(self):
        for job in job_templates(engine_timers=True).values():
            config = Execution.parse(job["options"]["adapter_options"]["execution"])
            self.assertTrue(config.engine_timers and config.profile)
        for job in job_templates(profile=True).values():
            config = Execution.parse(job["options"]["adapter_options"]["execution"])
            self.assertTrue(config.profile and not config.engine_timers)

    def test_jobs_keep_the_legacy_wire_format_and_separate_physics(self):
        jobs = job_templates()
        for name, job in jobs.items():
            with self.subTest(name=name):
                adapter = job["options"]["adapter_options"]
                config = Execution.parse(adapter.get("execution"))
                self.assertEqual(Execution.parse(config.options()), config)
                fused = name in ("fused", "integrated")
                self.assertEqual("fused_osc" in config.options(), fused)
                self.assertEqual("fused_osc" in config.physics_contract(), fused)
        fused = jobs["fused"]
        self.assertTrue(fused["options"]["adapter_options"]["execution"].pop("fused_osc"))
        self.assertEqual(fused, jobs["actuation"])

    def test_ablations_match_instrumentation_and_reject_partial_callbacks(self):
        args = SimpleNamespace(
            suite="spatial", execution={"profile": True}, reference_execution=None, audit_torques=True
        )
        self.assertEqual(settings_for(args)["reference"], Execution(profile=True))
        args.reference_execution = {}
        with self.assertRaisesRegex(ValueError, "instrumentation"):
            settings_for(args)
        args.reference_execution = None
        args.execution = dict(backend="native_osc", direct_controller=True, allow_numerical_changes=True)
        with self.assertRaisesRegex(ValueError, "every torque"):
            settings_for(args)

    @staticmethod
    def trace(controls=2):
        return dict(controls=controls, torque_bytes=bytes(controls * 25 * 7 * 8), success=True)

    def test_torque_equality_preserves_counts_but_no_arrays_or_timing_claim(self):
        left, right = self.trace(), self.trace()
        difference = compare_torques(left, right)
        self.assertIsNone(difference)
        self.assertNotIn("torque_bytes", left)
        self.assertEqual(left, right)
        row = dict(reference=left, candidate=right, first_torque_difference=difference, differences=[])
        stats = summarize([row], audit=True)
        self.assertEqual(stats["torque_matches"], 1)
        self.assertEqual(stats["ticks"], 50)
        self.assertNotIn("throughput_ratio", stats)
        self.assertNotIn("controls_s", stats["reference"])

    def test_first_mismatch_is_bitwise_even_for_signed_zero(self):
        left, right = self.trace(), self.trace()
        samples = bytearray(right["torque_bytes"])
        struct.pack_into("<d", samples, ((25 + 8) * 7 + 3) * 8, -0.0)
        right["torque_bytes"] = bytes(samples)
        self.assertEqual(compare_torques(left, right), dict(control=1, substep=8, joint=3))
        self.assertNotEqual(left["torque_sha256"], right["torque_sha256"])
        self.assertNotIn("torque_bytes", right)

    def test_missing_samples_cannot_pass_and_early_termination_is_located(self):
        row = self.trace()
        row["torque_bytes"] = row["torque_bytes"][:-8]
        with self.assertRaisesRegex(ValueError, "complete feedback"):
            compare_torques(row, row.copy())
        self.assertEqual(compare_torques(self.trace(), self.trace(1)), dict(control=1, substep=0, joint=None))
