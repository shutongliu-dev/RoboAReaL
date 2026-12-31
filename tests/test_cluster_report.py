"""Synthetic receipts for the native worker report. No simulator or trainer."""

import json
import tempfile
import unittest
from pathlib import Path

from roboareal.rollout.cluster_report import cluster_report

BASE = 10**18
A, B = "a" * 32, "b" * 32


def timing(start, end, terminal):
    return {
        f"{key}_ns": BASE + value * 10**9
        for key, value in (("start", start), ("end", end), ("terminal", terminal))
    }


def receipt(**fields):
    return dict(
        dict(
            task={"prompt": "private-task"},
            group_index=0,
            agent="planner",
            reward=1.0,
            metrics={},
            slot=0,
            worker_reused=False,
            tool_calls=["private-tool"],
        ),
        **fields,
    )


class ClusterReportTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def write(self, worker, episode, content):
        folder = self.root / worker / f"{episode:032x}"
        folder.mkdir(parents=True)
        if content is not None:
            text = content if isinstance(content, str) else json.dumps(content)
            (folder / "episode.json").write_text(text)

    def report(self):
        result = cluster_report(self.root)
        json.dumps(result, allow_nan=False)
        return result

    def test_overlapping_workers(self):
        policy = dict(revision=3, weight_sha256="c" * 64, alias="private-alias")
        self.write(
            A,
            1,
            receipt(
                policy=policy,
                timing=timing(0, 10, 8),
                metrics=dict(
                    success=True,
                    ura_stop="environment_terminal",
                    ura_transport_closed=True,
                    ura_rejected_tool_calls=2,
                ),
            ),
        )
        # The runtime stamps terminal after exit when the agent never ended the episode.
        self.write(
            A,
            2,
            receipt(
                policy=policy,
                timing=timing(5, 15, 16),
                worker_reused=True,
                reward=0.0,
                metrics={"success": False},
            ),
        )
        self.write(B, 3, receipt(policy=dict(policy, revision=4), timing=timing(10, 14, 14), agent="critic"))
        report = self.report()
        overall = report["overall"]
        self.assertEqual((overall["wall_s"], overall["sampled_episodes_per_s"]), (15.0, 0.2))
        self.assertEqual(overall["mean_concurrency"], 1.6)
        self.assertEqual(overall["duration_s"], {"p50": 10.0, "p95": 10.0})
        self.assertEqual(overall["tool_calls"]["total"], 3)
        self.assertEqual(
            overall["terminal_tail"], {"episodes": 3, "total_s": 2.0, "duration_fraction": 0.083333}
        )
        self.assertEqual(overall["policy_revisions"], {"3": 2, "4": 1})
        self.assertEqual(overall["ura_stops"], {"environment_terminal": 1})
        self.assertEqual(overall["ura_transport_closed"], 1)
        self.assertEqual(
            overall["ura_rejected_tool_calls"], {"reported_episodes": 1, "affected_episodes": 1, "calls": 2}
        )
        self.assertEqual(overall["slot_reuse"], {"reported": 3, "reused": 1, "rate": 0.333333})
        self.assertEqual(report["workers"]["worker-1"]["wall_s"], 4.0)
        self.assertEqual(
            report["by_agent"]["planner"]["terminal_tail"],
            {"episodes": 2, "total_s": 2.0, "duration_fraction": 0.1},
        )
        self.assertEqual(report["by_agent"]["critic"]["terminal_tail"]["total_s"], 0.0)
        self.assertEqual(
            report["by_agent"]["planner"]["simulator_success"], {"reported": 2, "successes": 1, "rate": 0.5}
        )
        self.assertIsNone(report["by_agent"]["critic"]["simulator_success"]["rate"])
        self.assertEqual(report["imbalance"]["worker_episodes"], {"n": 2, "max_over_mean": 1.333333})
        self.assertEqual(report["imbalance"]["worker_busy_s"], {"n": 2, "max_over_mean": 1.666667})
        self.assertEqual(
            (report["scope"], report["accepted_groups"], report["updates"]), ("sampled_episodes", None, None)
        )

    def test_invalid_programs_and_zero_physics_steps_are_independent_of_reward(self):
        for i, (errors, steps) in enumerate(
            [(192, 0), (4, 0), (3, 17), (0, 0), (0, 5), (True, 0), (-1, 0), (3, None), (None, 3), (2, False)]
        ):
            self.write(
                A,
                i,
                receipt(
                    metrics=dict(invalid=errors, physics_steps=steps),
                    timing=None if i == 1 else timing(0, 3, 3),
                ),
            )
        self.write(B, 1, receipt(agent="older", metrics=dict(invalid=1)))
        report = self.report()
        expected = dict(
            reported_episodes=5,
            physics_steps=22,
            invalid_programs=199,
            episodes_with_invalid=3,
            max_invalid_per_episode=192,
            zero_step_episodes=3,
            invalid_without_steps=dict(episodes=2, invalid_programs=196, timed_episodes=1, total_s=3.0),
        )
        self.assertEqual(report["overall"]["program_activity"], expected)
        self.assertEqual(report["by_agent"]["planner"]["program_activity"], expected)
        self.assertNotIn("program_activity", report["by_agent"]["older"])
        self.assertEqual(report["overall"]["mean_reward"], 1)

    def test_tool_tails_exclude_missing_measurements_but_count_empty_episodes(self):
        for index, calls in enumerate([0, 1, 1, 1, 54]):
            self.write(A, index, receipt(tool_calls=["private-tool"] * calls))
        self.write(B, 5, receipt(agent="other", tool_calls=None))
        self.write(B, 6, receipt(agent="other", tool_calls="unknown"))
        report = self.report()
        self.assertEqual(
            report["overall"]["tool_calls"],
            dict(reported_episodes=5, total=57, maximum=54, p50=1, p95=54, p99=54),
        )
        self.assertEqual(
            report["by_agent"]["other"]["tool_calls"],
            dict(reported_episodes=0, total=0, maximum=None, p50=None, p95=None, p99=None),
        )
        self.assertNotIn("private-tool", json.dumps(report))

    def test_capped_process_can_still_succeed_and_unknown_scores_stay_unknown(self):
        for index, success in enumerate([True, False, None, "false"]):
            self.write(A, index, receipt(metrics=dict(success=success, truncated=True)))
        self.write(B, 5, receipt(agent="other", metrics=dict(success=True, truncated=False)))
        report = self.report()
        expected = dict(success=1, unsuccessful=1, unknown=2)
        self.assertEqual(report["overall"]["truncated"], sum(expected.values()))
        self.assertEqual(report["overall"]["truncated_outcomes"], expected)
        self.assertEqual(report["by_agent"]["planner"]["truncated_outcomes"], expected)
        self.assertEqual(
            report["by_agent"]["other"]["truncated_outcomes"], dict(success=0, unsuccessful=0, unknown=0)
        )
        self.assertEqual(report["overall"]["simulator_success"]["successes"], 2)

    def test_ura_turn_limits_are_recorded_separately_from_voluntary_stops(self):
        for i, reason in enumerate(["max_turns", "agent_finished", "private"]):
            self.write(A, i, receipt(metrics=dict(ura_stop=reason, truncated=reason == "max_turns")))
        report = self.report()
        self.assertEqual(report["overall"]["ura_stops"], dict(max_turns=1, agent_finished=1))
        self.assertEqual(report["by_agent"]["planner"]["truncated"], 1)
        self.assertEqual(
            report["by_agent"]["planner"]["terminal_tail"],
            dict(episodes=0, total_s=None, duration_fraction=None),
        )

    def test_partial_and_malformed_run(self):
        bad = ["{", "[]", "{}", '{"reward": NaN}', '{"reward": true}']
        for index, content in enumerate([None, receipt(), receipt(timing=timing(9, 1, 5)), *bad]):
            self.write(A, index, content)
        (self.root / A / "traces").mkdir()
        (self.root / B).mkdir()
        (self.root / "checkpoints" / "step").mkdir(parents=True)
        report = self.report()
        overall = report["overall"]
        self.assertEqual(
            [
                overall[k]
                for k in ("sampled_episodes", "unfinished_episodes", "malformed_receipts", "timed_episodes")
            ],
            [2, 1, 5, 0],
        )
        self.assertIsNone(overall["wall_s"])
        self.assertIsNone(overall["sampled_episodes_per_s"])
        self.assertIsNone(overall["cache"])
        self.assertEqual(overall["policy_revisions"], {"unrecorded": 2})
        self.assertEqual(list(report["workers"]), ["worker-0", "worker-1"])

    def test_cache_counts(self):
        transitions = [
            dict(reused=True, controls=8, reused_controls=8),
            dict(reused=False, controls=8, reused_controls=2),
            dict(reused=False),
            "bad",
        ]
        self.write(A, 1, receipt(metrics=dict(reset={"images_reused": True}, transitions=transitions)))
        self.assertEqual(
            self.report()["overall"]["cache"],
            dict(
                resets=1,
                reset_camera_sets_reused=1,
                transition_chunks=3,
                transition_chunks_reused=1,
                controls=16,
                controls_reused=10,
            ),
        )

    def test_dispatch_coverage_uses_policy_digest_and_unique_indices(self):
        for i, (token, index, digest) in enumerate(
            [
                ("a", 1, "a"),
                ("a", 0, "a"),
                ("b", 0, "a"),
                ("c", 0, "a"),
                ("c", 1, "b"),
                ("d", 0, "a"),
                ("d", 0, "a"),
            ]
        ):
            self.write(
                A,
                i,
                receipt(
                    dispatch=dict(id=token * 32, sample=index, size=2),
                    policy=dict(revision=1, weight_sha256=digest * 64),
                ),
            )
        self.write(B, 0, receipt(dispatch=dict(id="a" * 32, sample=2, size=2)))
        report = self.report()
        self.assertEqual(report["overall"]["malformed_receipts"], 1)
        self.assertEqual(
            report["sampled_groups"],
            dict(complete=1, equal_reward=1, incomplete=1, inconsistent=2, ungrouped_episodes=0),
        )

    def test_group_tail_excludes_staggered_starts_and_incomplete_groups(self):
        for i, (start, end) in enumerate([(0, 8), (0, 12), (14, 20), (0, 30), (2, 30), (3, 21), (0, 1)]):
            self.write(
                A,
                i,
                receipt(
                    policy=dict(revision=1, weight_sha256="a" * 64),
                    timing=timing(start, end, end),
                    dispatch=dict(id=f"{i // 3:032x}", sample=i % 3, size=3),
                ),
            )
        tail = self.report()["group_tail"]
        self.assertEqual(tail["measured"], 2)
        self.assertEqual(tail["last_member_s"], dict(p50=0, p95=6, p99=6))
        self.assertEqual(tail["last_member_fraction"], 6 / 50)
        self.assertEqual(tail["start_spread_s"]["p95"], 14)

    def test_exclude_groups_without_a_common_clock_or_all_times(self):
        for i, (worker, stamp) in enumerate([(A, True), (B, True), (A, True), (A, False)]):
            self.write(
                worker,
                i,
                receipt(
                    policy=dict(revision=1, weight_sha256="b" * 64),
                    timing=timing(1, 4, 3) if stamp else {},
                    dispatch=dict(id=f"{i // 2:032x}", sample=i % 2, size=2),
                ),
            )
        tail = self.report()["group_tail"]
        self.assertEqual((tail["measured"], tail["excluded"]), (0, 2))
        self.assertIsNone(tail["last_member_fraction"])

    def test_no_private_values(self):
        self.write(
            A,
            1,
            receipt(
                agent="/private/agent key",
                policy=dict(revision="private-revision"),
                metrics=dict(success="private-text", error="private-error"),
            ),
        )
        report = self.report()
        text = json.dumps(report)
        for value in ("private", A, f"{1:032x}", str(self.root)):
            self.assertNotIn(value, text)
        self.assertEqual(list(report["by_agent"]), ["other"])

    def test_missing_root(self):
        report = cluster_report(self.root / "missing")
        self.assertEqual((report["overall"]["sampled_episodes"], report["workers"]), (0, {}))


if __name__ == "__main__":
    unittest.main()
