import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from roboareal.backends.journal import RunJournal
from roboareal.backends.publication import binding_path, make_binding, store_json
from roboareal.metrics import evidence, percentiles, utilization


class EvidenceTests(unittest.TestCase):
    def test_checkpoint_validation_and_transfer_can_overlap(self):
        from roboareal.metrics import stage_timings

        row = dict(
            checkpoint_written_ns=11,
            checkpoint_verified_ns=19,
            publication=dict(sync_started_ns=14, sync_finished_ns=21),
        )
        self.assertEqual(stage_timings(row)["verification_xccl_overlap"], (14, 19))
        row["checkpoint_verified_ns"] = 12
        self.assertEqual(stage_timings(row)["verification_xccl_overlap"], (14, 14))
        row["checkpoint_verified_ns"] = 10
        with self.assertRaisesRegex(ValueError, "Invalid timing"):
            stage_timings(row)

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        journal = RunJournal(self.root)
        initial = make_binding("v0", 0, "1" * 64, self.root)
        active = make_binding("v1", 1, "2" * 64, self.root)
        journal.initialize(initial, {"steps": 2, "max_lag": 0})
        store_json(binding_path(journal.registry, "v1"), active)
        store_json(journal.registry / "active.json", {"alias": "v1"})
        self.folder = journal.groups / "0000"
        self.folder.mkdir(parents=True)
        admission = {"group": 0, "admitted_ns": 1_000_000_000, "policy": initial}
        store_json(self.folder / "admission.json", admission)
        self.row = {
            "agent": "custom",
            "policy_version": "1" * 16,
            "turns": ["/private/path"],
            "metrics": {"physics_steps": 40, "success": True},
        }
        self.group = {**admission, "completed_ns": 2_000_000_000, "episodes": [self.row]}
        store_json(self.folder / "rollouts.json", self.group)
        publication = dict(
            previous=initial,
            active=active,
            routing_committed_ns=3_000_000_000,
            publish_started_ns=2_900_000_000,
        )
        checkpoint = journal.checkpoint(1)
        checkpoint.mkdir(parents=True)
        store_json(
            checkpoint / "native-update.json",
            dict(
                group=0,
                behavior_revision=0,
                source_revision=0,
                lag=0,
                logp_mae=0.01,
                behavior_sha256="1" * 64,
                parameter_sha256_after="2" * 64,
                training_started_ns=2_000_000_000,
                optimizer_finished_ns=2_800_000_000,
                masks={"turns": 1, "response_tokens": 10, "trained_tokens": 8, "context_tokens_in_loss": 0},
                publication=publication,
            ),
        )

    def test_includes_rejected_work_in_denominator_and_no_private_paths(self):
        other = self.folder.parent / "0001"
        other.mkdir()
        store_json(other / "admission.json", {"group": 1, "admitted_ns": 2_000_000_000})
        store_json(other / "discard.json", {"reason": "stale", "checked_ns": 5_000_000_000})
        result = evidence(self.root)
        self.assertEqual(result["rejections"], {"stale": 1})
        self.assertEqual(result["trained_tokens_s"], 2)
        self.assertEqual(result["physics_steps_s"], 10)
        self.assertEqual(result["calls"]["successes"], 1)
        self.assertNotIn("/private", json.dumps(result))

    def test_step_cache_reports_delivered_and_executed_chunks_separately(self):
        self.row["metrics"]["transitions"] = [
            dict(reused=True, source="coalesced", terminal=False, elapsed_ns=250000),
            dict(reused=False, source="miss", terminal=True, elapsed_ns=500000),
        ]
        store_json(self.folder / "rollouts.json", self.group)
        result = evidence(self.root)
        self.assertNotIn("physics_steps_s", result)
        self.assertEqual(result["logical_physics_steps_s"], 20)
        self.assertEqual(result["physical_transitions"]["shared_inflight"], 1)
        self.assertEqual(result["physical_transitions"]["logical_chunks"], 2)
        self.assertEqual(result["physical_transitions"]["executed_chunks"], 1)

    def test_validate_per_rank_clocks_and_absent_events(self):
        step = self.root / "checkpoints/v1/native-update.json"
        record = json.loads(step.read_text())
        phases = [
            dict(stage="collate", offset_ns=0, elapsed_ns=500000, cpu_ns=20000),
            dict(stage="score", offset_ns=500000, elapsed_ns=5000000, cpu_ns=300, stream_ms=4.2),
        ]
        record["ranks"] = [
            dict(rank=0, response_tokens=8, input_tokens=50, peak_mib=1234, microbatches=1, phases=phases)
        ]
        store_json(step, record)
        summary = evidence(self.root)["rank_phases"]["0"]
        self.assertNotIn("stream_ms", summary["collate"])
        self.assertEqual(summary["collate"]["wall_ms"]["p50"], 0.5)
        self.assertEqual(summary["score"]["stream_ms"]["p95"], 4.2)
        phases[-1]["offset_ns"] = 4
        store_json(step, record)
        with self.assertRaisesRegex(ValueError, "Noncontiguous"):
            evidence(self.root)

    def test_control_accounting_and_last_process_timing_are_separate(self):
        self.row["metrics"].update(
            reset=dict(images_reused=True),
            transitions=[
                dict(
                    reused=False,
                    source="miss",
                    terminal=False,
                    elapsed_ns=400,
                    controls=30,
                    reused_controls=20,
                    segments=3,
                    reused_segments=2,
                    cross_view_hits=1,
                    camera_fills=1,
                ),
                dict(
                    reused=True,
                    source="hit",
                    terminal=True,
                    elapsed_ns=200,
                    controls=10,
                    reused_controls=10,
                    images_reused=True,
                ),
            ],
        )
        store_json(self.folder / "rollouts.json", self.group)
        physical = dict(step=dict(counts=dict(controls=14, physics_substeps=350)))
        store_json(self.root / "resource-profile.json", dict(simulation=physical))
        result = evidence(self.root)
        stats = result["physical_transitions"]
        self.assertEqual(stats["executed_controls"], 10)
        self.assertEqual(stats["reused_controls"], 30)
        self.assertEqual(stats["logical_controls"], 40)
        self.assertEqual(stats["partial_chunks"], 1)
        self.assertEqual(stats["reused_terminal_chunks"], 1)
        self.assertEqual(stats["reused_camera_sets"], 1)
        self.assertEqual(stats["reused_segments"], 2)
        self.assertEqual(stats["control_reuse_fraction"], 0.75)
        self.assertEqual(stats["cross_view_hits"], 1)
        self.assertEqual(stats["camera_fills"], 1)
        self.assertEqual(result["calls"]["reused_reset_camera_sets"], 1)
        self.assertEqual(result["simulation_last_session"], physical)

    def test_wire_totals_without_per_tick_profiling(self):
        rpc = dict(
            step=dict(calls=3, failures=1, sent_bytes=17, received_bytes=32),
            snapshot=dict(calls=1, failures=0, sent_bytes=4, received_bytes=22),
        )
        store_json(
            self.root / "resource-profile.json",
            dict(simulator_rpc=rpc, bundled_simulator_reads=dict(snapshot=5, state=2)),
        )
        result = evidence(self.root)
        self.assertNotIn("simulation_last_session", result)
        self.assertEqual(
            result["simulator_transport_last_session"],
            dict(calls=4, failures=1, sent_bytes=21, received_bytes=54, read_calls=1, bundled_reads=7),
        )

    def test_simulator_redo_excluded_from_committed_step_counts(self):
        self.row["metrics"]["continuations"] = [
            dict(kind="checkpoint", elapsed_ns=750000),
            dict(kind="recovered", elapsed_ns=22500000, replayed=2),
        ]
        store_json(self.folder / "rollouts.json", self.group)
        result = evidence(self.root)
        self.assertEqual(result["calls"]["physics_steps"], 40)
        summary = result["simulator_continuations"]
        self.assertEqual(summary["checkpoint_ms"]["p50"], 0.75)
        self.assertEqual(summary["recovery_ms"]["p95"], 22.5)
        self.assertEqual(summary["replayed_chunks"], 2)

    def test_rejects_duplicate_and_cross_version_calls(self):
        self.group["episodes"].append(self.row)
        store_json(self.folder / "rollouts.json", self.group)
        with self.assertRaisesRegex(ValueError, "twice"):
            evidence(self.root)
        self.row["policy_version"] = "2" * 16
        store_json(self.folder / "rollouts.json", self.group)
        with self.assertRaisesRegex(ValueError, "different behavior"):
            evidence(self.root)

    def test_percentile_and_partial_device_logs(self):
        self.assertEqual(percentiles(range(1, 101)), {"p50": 50, "p95": 95, "p99": 99})
        self.assertIsNone(percentiles(())["p50"])
        self.assertEqual(percentiles([0.12345678], digits=None, points=(95,)), {"p95": 0.12345678})
        self.assertEqual(percentiles(iter([0.12345678]), digits=6, points=(95,)), {"p95": 0.123457})
        file = self.root / "gpu"
        file.write_text("2026/12/15 00:00:00.100, 1, 40, 90\ntruncated, 1, 2, 3\n")
        self.assertEqual(utilization(file, 0, 2e9)["1"]["mean_percent"], 40)
        file.write_text("2026/12/15 00:00:00.100, 1, 0, 92\n")
        self.assertEqual(utilization(file, 0, 2e9)["1"]["zero_utilization_readings"], 1)

    def test_checks_supervision_on_all_ranks(self):
        path = self.root / "run.json"
        config = json.loads(path.read_text())
        config["configuration"]["actor_world_size"] = 2
        store_json(path, config)
        step = self.root / "checkpoints/v1/native-update.json"
        record = json.loads(step.read_text())
        with self.assertRaisesRegex(ValueError, "rank receipt"):
            evidence(self.root)
        record["ranks"] = [
            dict(rank=i, response_tokens=4, input_tokens=134, microbatches=1, peak_mib=1000) for i in range(2)
        ]
        store_json(step, record)
        self.assertEqual(evidence(self.root)["ranks"]["1"]["responses"], 4)
        record["ranks"][0]["response_tokens"] = 5
        store_json(step, record)
        with self.assertRaisesRegex(ValueError, "token count"):
            evidence(self.root)
