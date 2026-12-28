"""No framework dependency or access to tensor files is required for a new run."""

from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from roboareal import RoboAReaL
from roboareal.backends.publication import store_json
from roboareal.cli import main
from roboareal.timeline import coverage, overlap, timeline
from roboareal.viewer import render


class ReportTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.run = self.root / "run"
        self.sid = "a" * 32
        self.folder = self.run / "groups" / "0007"
        self.session = self.folder / self.sid
        self.gateway = self.session / "gateway"
        self.gateway.mkdir(parents=True)
        store_json(
            self.run / "result.json",
            {
                "updates": [
                    dict(
                        group=7,
                        lag=0,
                        training_started_ns=5000000,
                        optimizer_finished_ns=8000000,
                        masks={"response_tokens": 2},
                        publication=dict(
                            publish_started_ns=9000000, routing_committed_ns=10000000, active={"revision": 1}
                        ),
                    )
                ]
            },
        )
        self.row = dict(
            identity=self.sid,
            agent="ura",
            slot=3,
            turns=["private-trace.pt"],
            case="private-task",
            model_calls=[dict(started_ns=3000000, ended_ns=5500000, inputs=13, outputs=2, images=1)],
            process_started_ns=2000000,
            process_ended_ns=7000000,
            setup_started_ns=1100000,
            leased_ns=1300000,
            ready_ns=1600000,
        )
        self.group = dict(
            episodes=[self.row], admitted_ns=1000000, completed_ns=7100000, group=7, policy={"revision": 0}
        )
        store_json(self.folder / "rollouts.json", self.group)
        store_json(
            self.session / "process.json",
            dict(session_id=self.sid, started_ns=2000000, ended_ns=7000000, argv=["private-command"]),
        )
        traces = [
            dict(kind="environment.prefix", time_ns=1500000, ms=0.1, source="hit", actions=2),
            dict(
                kind="tool.call",
                tool="grasp",
                started_ns=5600000,
                ended_ns=6800000,
                ok=False,
                error="private-error",
            ),
            dict(
                kind="environment.step",
                started_ns=5800000,
                ended_ns=6300000,
                action="private-control",
                transition={"reused": True, "key": "private-state"},
            ),
            dict(
                kind="environment.continuation",
                time_ns=6000000,
                event={"kind": "recovered", "elapsed_ns": 100000, "replayed": 2},
            ),
        ]
        (self.gateway / "resource-trace.jsonl").write_text(
            "".join(json.dumps(d) + "\n" for d in traces), encoding="utf-8"
        )

    def test_export_with_metrics_and_no_raw_arguments(self):
        output = self.root / "report"
        with redirect_stdout(StringIO()):
            main(["report", str(self.run), "--output", str(output)])
        data = json.loads((output / "timeline.json").read_text())
        summary = json.loads((output / "coverage.json").read_text())
        self.assertEqual(summary["overlap_with_train_s"]["agent"], 0.002)
        self.assertEqual(summary["overlap_with_train_s"]["model"], 0.0005)
        self.assertEqual(summary["stages"]["reuse"]["count"], 1)
        self.assertEqual(summary["stages"]["recover"]["latency_ms"]["p95"], 0.1)
        self.assertEqual(
            summary["environment_activity"],
            dict(
                occupied_s=0.0006,
                during_train_s=0.0005,
                outside_train_s=0.0001,
                outside_train_and_recorded_model_s=0.0001,
            ),
        )
        self.assertEqual(summary["elapsed_s"], 0.009)
        self.assertEqual(data["otherData"], summary)
        job = RoboAReaL({"output": str(self.run)})
        self.assertEqual(job.report(self.root / "sdk"), summary)
        html = (output / "timeline.html").read_text(encoding="utf-8")
        self.assertNotIn("__TRACE__", html)
        self.assertNotIn("private-", json.dumps(data) + html)
        self.assertIn("grasp", html)
        self.assertIn("Execution timeline", html)

    def test_old_receipts_do_not_require_torch_or_invent_missing_model_time(self):
        for key in ("model_calls", "process_started_ns", "process_ended_ns"):
            self.row.pop(key)
        store_json(self.folder / "rollouts.json", self.group)
        stages = timeline(self.run)["otherData"]["stages"]
        self.assertEqual(stages["agent"]["occupied_s"], 0.005)
        self.assertNotIn("model", stages)
        store_json(self.session / "process.json", dict(session_id="stale"))
        with self.assertRaisesRegex(ValueError, "another session"):
            timeline(self.run)

    def test_offline_replay_phases_have_no_invented_publication(self):
        update = json.loads((self.run / "result.json").read_text())["updates"][0]
        update.pop("publication")
        update["ranks"] = [
            dict(
                rank=1,
                input_tokens=7,
                phases=[dict(stage="score", offset_ns=100000, elapsed_ns=500000, cpu_ns=20000)],
            )
        ]
        store_json(self.run / "result.json", {"updates": [update]})
        events = timeline(self.run)["traceEvents"]
        (phase,) = [e for e in events if e["name"] == "score"]
        self.assertEqual((phase["tid"], phase["ts"], phase["dur"]), (1, 5100, 500))
        self.assertNotIn("publish", [e["name"] for e in events])

    def test_reject_mixed_or_negative_times(self):
        self.row["model_calls"][0]["ended_ns"] = 8000000
        store_json(self.folder / "rollouts.json", self.group)
        with self.assertRaisesRegex(ValueError, "outside"):
            timeline(self.run)
        self.row["model_calls"].clear()
        store_json(self.folder / "rollouts.json", self.group)
        with self.assertRaisesRegex(ValueError, "retained"):
            timeline(self.run)
        with self.assertRaisesRegex(ValueError, "Negative"):
            overlap([(5, 4)], [])

    def test_concurrent_environment_requests_and_missing_timings(self):
        def span(name, start, end):
            return dict(ph="X", name=name, ts=start * 1_000_000, dur=(end - start) * 1_000_000)

        events = [
            span("physics", 1, 6),
            span("prefix", 0, 4),
            span("reuse", 5, 7),
            span("snapshot", 2, 3),
            span("recover", 9, 11),
            span("tool", 0, 15),
        ]
        self.assertEqual(coverage(events)["environment_activity"], {"occupied_s": 9})
        events.extend([span("train", 3, 5), span("train", 4, 10)])
        activity = dict(occupied_s=9, during_train_s=5, outside_train_s=4)
        self.assertEqual(coverage(events)["environment_activity"], activity)
        events.extend([span("model", 1, 4), span("model", 2, 3), span("model", 12, 15)])
        self.assertEqual(
            coverage(events)["environment_activity"], dict(activity, outside_train_and_recorded_model_s=2)
        )
        self.assertNotIn("environment_activity", coverage([span("train", 1, 2)]))

    def test_empty_and_inline_escaping_and_overlapping_intervals(self):
        self.assertEqual(coverage([])["elapsed_s"], 0)
        text = render({"traceEvents": [], "value": "</script><script>alert(0)</script>"})
        self.assertEqual(text.count("</script>"), 1)
        self.assertEqual(overlap([(3, 7), (5, 9), (20, 30)], [(0, 4), (8, 24), (9, 15)]), 6)
