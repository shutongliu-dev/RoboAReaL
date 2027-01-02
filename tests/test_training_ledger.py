"""Group accounting from dispatch to publication, with crashes and recovery. No AReaL."""

import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from roboareal.cli import main
from roboareal.rollout.cluster_report import cluster_report
from roboareal.rollout.consumption import ReadyGroups
from roboareal.rollout.ledger import WORKER_FILE, GroupTally, Ledger, launch_name, read_ledger, role_path
from roboareal.rollout.training_report import load_trial, training_report

SECOND = 10**9


def token(index):
    return f"{index:031x}d"


def group(index, revision):
    return dict(robot_dispatch=[dict(id=token(index), revision=revision)] * 2, index=index)


class SimulatedTrial:
    """Drive the real writers with a manual clock, one method per controller event."""

    def __init__(self, root, *, batch=2, samples=3, max_lag=1, gpus=6):
        self.root, self.batch, self.samples, self.max_lag, self.gpus = (
            Path(root),
            batch,
            samples,
            max_lag,
            gpus,
        )
        self.now, self.worker, self.next = 10**18, None, 0
        self.weights = {0: "0" * 64}

    def write(self, ledger, kind, after=1, **fields):
        self.now += int(after * SECOND)
        with patch("roboareal.rollout.ledger.time.time_ns", return_value=self.now):
            ledger.append(kind, **fields)

    def close(self):
        if self.worker is not None:
            for writer in (self.worker, self.controller, self.learner):
                writer.close()

    def launch(self, recovered=None):
        self.close()
        self.name = f"{self.now:020d}-{'0' * 8}"
        header = dict(
            accounting=True,
            allocated_gpus=self.gpus,
            groups_per_batch=self.batch,
            samples_per_group=self.samples,
            max_lag=self.max_lag,
        )
        with patch("roboareal.rollout.ledger.time.time_ns", return_value=self.now):
            self.controller = Ledger(
                role_path(self.root, "controller", self.name), "controller", durable=True, **header
            )
            self.learner = Ledger(role_path(self.root, "learner", self.name), "learner", durable=True)
            self.worker = Ledger(self.root / os.urandom(16).hex() / WORKER_FILE, "worker", durable=False)
        self.write(self.controller, "initial", 0, revision=0, weight_sha256="0" * 64)
        if recovered is not None:
            self.write(self.controller, "recovered", 0, revision=recovered, superseded=[])

    def settle(self, revision, *, outcome="scored", rewards=(0, 1, 1), error=None):
        self.next += 1
        tally = GroupTally(token(self.next), self.samples)
        for sample, reward in enumerate(rewards):
            last = sample == self.samples - 1
            done = tally.finish(
                sample, outcome if last else "scored", reward=reward, error=error if last else None
            )
        assert done
        policy = dict(revision=revision, weight_sha256=self.weights[revision])
        self.write(self.worker, "group", **tally.record(policy, revision))
        return self.next, revision

    def take(self, version, groups, expired=(), **fields):
        started = self.now
        self.write(
            self.controller,
            "batch",
            4,
            version=version,
            started_ns=started,
            held=0,
            groups=[(token(i), r) for i, r in groups],
            expired=[(token(i), r) for i, r in expired],
            **fields,
        )

    def step(self, version, groups, applied=True):
        self.write(
            self.learner,
            "step",
            3,
            version=version,
            revision=version + 1,
            applied=applied,
            groups=[dict(dispatch=token(i), revision=r, episodes=self.samples, tokens=10) for i, r in groups],
        )

    def publish(self, revision, salt=0, *, queue=None, **fields):
        started = self.now
        self.weights[revision] = f"{revision + salt:064x}"
        self.write(
            self.controller,
            "published",
            1,
            revision=revision,
            started_ns=started,
            weight_sha256=f"{revision + salt:064x}",
            queue=queue or dict(accepted=2, rejected=0, running=1),
            **fields,
        )

    def update(self, version, lag=0, salt=0):
        groups = [self.settle(version - lag) for _ in range(self.batch)]
        self.take(version, groups)
        self.step(version, groups)
        self.publish(version + 1, salt)

    def finish(self, status="completed", **fields):
        self.write(self.controller, "finished", 0, status=status, **fields)


class LedgerTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def ledger(self, **options):
        ledger = Ledger(self.root / "events.jsonl", "worker", **dict(dict(durable=False), **options))
        self.addCleanup(ledger.close)
        return ledger

    def test_partial_tail_and_damaged_line(self):
        ledger = self.ledger()
        for value in range(3):
            ledger.append("x", value=value)
        data = ledger.path.read_bytes()
        ledger.path.write_bytes(data[:-5])
        events, damage = read_ledger(ledger.path)
        self.assertEqual([e.get("value") for e in events], [None, 0, 1])
        self.assertEqual(damage, dict(torn_tail=True, corrupt_lines=0, lost_records=0))
        lines = data.split(b"\n")
        ledger.path.write_bytes(b"\n".join([lines[0], lines[1][:9], *lines[2:]]))
        events, damage = read_ledger(ledger.path)
        self.assertEqual([e["seq"] for e in events], [0, 2, 3])
        self.assertEqual(damage, dict(torn_tail=False, corrupt_lines=1, lost_records=1))

    def test_failed_write_leaves_a_visible_gap(self):
        ledger, write = self.ledger(), os.write

        def full(fd, data):
            if len(data) > 4:
                return write(fd, data[:4])
            raise OSError(28, "No space left on device")

        with patch("roboareal.rollout.ledger.os.write", side_effect=full):
            ledger.append("lost")
        ledger.append("kept")
        events, damage = read_ledger(ledger.path)
        self.assertEqual([e["kind"] for e in events], ["open", "kept"])
        self.assertEqual((damage["corrupt_lines"], damage["lost_records"]), (1, 1))

    def test_durable_failure_is_not_swallowed(self):
        ledger = self.ledger(durable=True)
        with patch("roboareal.rollout.ledger.os.write", return_value=0), self.assertRaises(OSError):
            ledger.append("step")
        with patch("roboareal.rollout.ledger.os.fsync", side_effect=OSError), self.assertRaises(OSError):
            ledger.append("step")

    def test_restart_cannot_extend_an_old_file(self):
        self.ledger()
        with self.assertRaises(FileExistsError):
            self.ledger()
        self.assertLess(launch_name(), launch_name())

    def test_group_settles_once_with_its_worst_sample(self):
        tally = GroupTally(token(1), 3)
        self.assertFalse(tally.finish(0, "scored", reward=1.0))
        self.assertFalse(tally.finish(2, "failed", error=TimeoutError("private detail")))
        self.assertFalse(tally.finish(2, "failed", error=TimeoutError("retry")))
        self.assertTrue(tally.finish(1, "stale", reward=0.0))
        self.assertFalse(tally.finish(1, "scored", reward=0.0))
        record = tally.record(None, 4)
        self.assertEqual((record["reason"], record["errors"]), ("failed", {"TimeoutError": 2}))
        self.assertNotIn("private", json.dumps(record))


class ReadyGroupTests(unittest.TestCase):
    def test_expired_group_is_released_before_the_refill(self):
        # Capacity is what AReaL 2.1.1 allows: (lag + version + 1) * batch.
        ready, log = ReadyGroups(size=2, max_lag=1), []
        batches = [[group(1, 0), group(2, 1)], [group(3, 2), group(4, 2)]]

        def fetch():
            log.append("fetch")
            return batches.pop(0)

        batch = ready.take(2, fetch, lambda items: log.append([i["index"] for i in items]))
        self.assertEqual([g["index"] for g in batch], [2, 3])
        self.assertEqual(log, ["fetch", [1], "fetch"])
        self.assertEqual([g["index"] for g in ready.held], [4])
        # The held group expires in turn if the policy advances too far.
        batches.append([group(5, 4), group(6, 4)])
        self.assertEqual([g["index"] for g in ready.take(4, fetch, log.append)], [5, 6])
        self.assertEqual(log[-1], "fetch")
        self.assertEqual([g["index"] for g in log[-2]], [4])

    def test_held_groups_avoid_an_unneeded_fetch(self):
        ready = ReadyGroups(size=1, max_lag=1)
        self.assertEqual(ready.take(0, lambda: [group(1, 0), group(2, 0)], self.fail)[0]["index"], 1)
        self.assertEqual(ready.take(1, self.fail, self.fail)[0]["index"], 2)

    def test_invalid_deliveries_are_rejected(self):
        for items, message in [
            ([group(1, 5)], "future"),
            ([group(1, 0), group(1, 0)], "twice"),
            ([], "empty"),
            ([dict(robot_dispatch=[])], "identity"),
            (
                [dict(robot_dispatch=group(1, 0)["robot_dispatch"] + group(2, 0)["robot_dispatch"])],
                "identity",
            ),
        ]:
            with self.assertRaisesRegex((RuntimeError, ValueError), message):
                ReadyGroups(size=1, max_lag=1).take(0, lambda items=items: items, self.fail)


class TrainingReportTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.trial = SimulatedTrial(self.root)
        self.addCleanup(self.trial.close)

    def report(self):
        report = training_report(self.root)
        json.dumps(report, allow_nan=False)
        return report

    def test_rollout_progress_uses_only_controller_counters(self):
        t = self.trial
        t.launch()
        t.update(0)
        self.assertNotIn("rollout_completions", self.report())
        for version, start, mid, end in [(1, 4, 7, 8), (2, 9, 9, 11)]:
            groups = [t.settle(version) for _ in range(t.batch)]
            t.take(version, groups, completed_groups=start)
            t.step(version, groups)
            t.publish(
                version + 1,
                completed_before_publish=mid,
                queue=dict(accepted=end - 2, rejected=2, running=4),
            )
        t.finish()
        report = self.report()
        self.assertTrue(report["verified"])
        self.assertEqual(
            report["rollout_completions"],
            dict(
                measured_updates=2, updates_with_completions_during_train=1, during_train=3, during_publish=3
            ),
        )

    def test_counting_rejects_a_reset_in_the_middle_of_an_update(self):
        t = self.trial
        t.launch()
        groups = [t.settle(0) for _ in range(t.batch)]
        t.take(0, groups, completed_groups=3)
        t.step(0, groups)
        t.publish(1, completed_before_publish=2)
        t.finish()
        report = self.report()
        self.assertEqual(report["problems"], {"rollout_counter_regressed": 1})
        self.assertNotIn("rollout_completions", report)

    def test_mixed_policies_rejections_and_expiry(self):
        t = self.trial
        t.launch()
        t.update(0)
        t.settle(1, rewards=(1, 1, 1))
        t.settle(1, outcome="stale")
        t.settle(1, outcome="failed", error=OSError("/private/path"))
        late, *groups = t.settle(0), t.settle(0), t.settle(1)
        t.take(1, groups, expired=[late])
        t.step(1, groups)
        t.publish(2)
        t.finish()
        report = self.report()
        self.assertTrue(report["verified"], report["problems"])
        self.assertEqual(
            (report["updates"], report["trained_groups"], report["trained_episodes"]), (2, 4, 12)
        )
        self.assertEqual(
            report["settled_groups"],
            dict(total=8, informative=5, equal_reward=1, stale=1, failed=1, cancelled=0),
        )
        self.assertEqual((report["expired_in_queue"], report["informative_untrained"]), (1, 0))
        self.assertEqual(report["policy_lag"], {"0": 3, "1": 1})
        self.assertEqual(report["failure_types"], {"OSError": 1})
        self.assertNotIn("private", json.dumps(report))
        self.assertEqual(
            [report["phases"][k]["total"] for k in ("rollout_wait_s", "train_s", "publish_s")], [8, 6, 2]
        )
        self.assertEqual(report["loop_share"], dict(rollout_wait=0.5, train=0.375, publish=0.125))
        # Eight settled groups at one second each plus two eight-second updates.
        self.assertAlmostEqual(report["allocated_gpu_hours"], 6 * 24 / 3600, places=5)
        self.assertEqual(report["updates_per_hour"], 300)
        groups = cluster_report(self.root)["sampling_by_policy"]
        self.assertEqual(groups["unattributed_groups"], 0)
        first, second = groups["policies"]
        # The late group expires. One of the other groups from policy 0
        # trains in update 2, which also consumes one group from policy 1.
        self.assertEqual(
            (first["revision"], first["settled"], first["informative"], first["trained"]), (0, 4, 4, 3)
        )
        self.assertEqual(
            second,
            dict(
                revision=1,
                settled=4,
                informative=1,
                informative_fraction=0.25,
                trained=1,
                failed=1,
                stale=1,
                cancelled=0,
                equal_reward=1,
                all_zero=0,
                all_one=0,
                other_reward=0,
                unverified=1,
            ),
        )

    def test_equal_rewards_require_intact_receipts_for_the_exact_policy(self):
        t = self.trial
        t.launch()
        for reward, receipts, digest in (
            (0, [0] * 3, "0"),
            (1, [1] * 3, "0"),
            (0.5, [0.5] * 3, "0"),
            (0, [0, 0], "0"),
            (1, [1, 1, 0], "0"),
            (1, [1] * 3, "a"),
        ):
            index, _ = t.settle(0, rewards=[reward] * 3)
            for sample, score in enumerate(receipts):
                folder = t.worker.path.parent / token(index * 3 + sample)
                folder.mkdir()
                (folder / "episode.json").write_text(
                    json.dumps(
                        dict(
                            agent="ura-codex",
                            reward=score,
                            policy=dict(revision=0, weight_sha256=digest * 64),
                            dispatch=dict(id=token(index), sample=sample, size=3),
                        )
                    )
                )
        t.settle(0, outcome="cancelled")
        t.finish()
        (policy,) = cluster_report(self.root)["sampling_by_policy"]["policies"]
        self.assertEqual(
            policy,
            dict(
                revision=0,
                settled=7,
                informative=0,
                informative_fraction=0.0,
                trained=0,
                failed=0,
                stale=0,
                cancelled=1,
                equal_reward=6,
                all_zero=1,
                all_one=1,
                other_reward=1,
                unverified=3,
            ),
        )

    def test_rank_and_agent_workload_counts_only_published_groups(self):
        t = self.trial
        t.launch()
        for version in range(2):
            groups = [t.settle(version), t.settle(version)]
            t.take(version, groups)
            receipt = []
            for j, (index, rev) in enumerate(groups):
                agent = ("qwen-code", "ura-codex")[j]
                receipt.append(
                    dict(
                        dispatch=token(index),
                        revision=rev,
                        rank=j ^ version,
                        episodes=3,
                        calls=(4, 12)[j],
                        input_tokens=(100, 300)[j],
                        tokens=(10, 15)[j],
                    )
                )
                for i in range(3):
                    folder = t.worker.path.parent / token(index * 3 + i)
                    folder.mkdir()
                    (folder / "episode.json").write_text(
                        json.dumps(
                            dict(
                                agent=agent,
                                reward=int(i > 0),
                                dispatch=dict(id=token(index), sample=i, size=3),
                                policy=dict(revision=rev, weight_sha256=t.weights[rev]),
                            )
                        )
                    )
            t.write(
                t.learner,
                "step",
                3,
                version=version,
                revision=version + 1,
                applied=True,
                groups=receipt,
                rank_tokens=[10, 15] if version == 0 else [15, 10],
            )
            t.publish(version + 1)
        t.finish()
        report = cluster_report(self.root)
        self.assertTrue(report["training"]["verified"])
        self.assertEqual(
            report["training"]["workload"],
            dict(
                calls=32,
                input_tokens=800,
                response_tokens=50,
                rank_peak_over_mean=dict(calls=1.5, input_tokens=1.5, response_tokens=1.2),
            ),
        )
        self.assertEqual(
            report["training_mix"]["by_agent"]["ura-codex"],
            dict(groups=2, episodes=6, calls=24, input_tokens=600, response_tokens=30),
        )
        self.assertNotIn(token(1), json.dumps(report["training"]["workload"]))
        # Rank owners swapped in the second step. A global rank total would hide the imbalance.
        t.launch(recovered=1)
        t.finish()
        self.assertEqual(self.report()["workload"]["calls"], 16)

    def test_prefix_sharing_tracks_logical_calls_and_physical_rows(self):
        t = self.trial
        t.launch()
        groups = [t.settle(0), t.settle(0)]
        t.take(0, groups)
        receipt = [
            dict(
                dispatch=token(index),
                revision=rev,
                rank=j,
                episodes=3,
                tokens=14,
                calls=6,
                input_tokens=100,
                learner_rows=(3, 6)[j],
                unpacked_input_tokens=(160, 100)[j],
            )
            for j, (index, rev) in enumerate(groups)
        ]
        t.write(
            t.learner, "step", 3, version=0, revision=1, applied=True, groups=receipt, rank_tokens=[14, 14]
        )
        t.publish(1)
        t.finish()
        work = self.report()["workload"]
        self.assertEqual((work["calls"], work["learner_rows"]), (12, 9))
        self.assertEqual((work["unpacked_input_tokens"], work["input_tokens"]), (260, 200))
        self.assertEqual(work["rank_peak_over_mean"]["learner_rows"], 1.333333)
        from roboareal.rollout.training_report import _group_work

        for rows, inputs in ((2, 160), (7, 160), (6, 160), (3, 99), (3, None), (True, 160), (3, 100)):
            first = dict(receipt[0], learner_rows=rows, unpacked_input_tokens=inputs)
            with self.subTest(rows=rows, inputs=inputs), self.assertRaisesRegex(ValueError, "prefix"):
                _group_work(dict(groups=[first], rank_tokens=[14]))

    def test_logp_extrema_exclude_stale_groups_and_rolled_back_steps(self):
        t = self.trial
        t.launch()
        for version, values in enumerate(((0.01, 0.16), (0.05, 0.10), (0.07, 0.35))):
            groups = [t.settle(version), t.settle(max(version - 1, 0))]
            t.take(version, groups)
            t.write(
                t.learner,
                "step",
                3,
                version=version,
                revision=version + 1,
                applied=True,
                logp_error=values,
                groups=[dict(dispatch=token(i), revision=r, tokens=10, episodes=3) for i, r in groups],
            )
            t.publish(version + 1)
        t.finish()
        report = self.report()
        self.assertTrue(report["verified"])
        self.assertEqual(
            report["logp_error"], dict(current_groups=4, max_group_mean=0.07, max_group_p95=0.35)
        )
        t.launch(recovered=2)
        t.update(2, lag=1)
        self.assertEqual(
            self.report()["logp_error"], dict(current_groups=3, max_group_mean=0.05, max_group_p95=0.16)
        )
        t.update(3)
        t.finish()
        self.assertNotIn("logp_error", self.report())

    def test_invalid_logp_extrema_are_not_reported(self):
        t = self.trial
        t.launch()
        errors = [[0, True], [0.151, 0.4], [0.1, 0.51], [-1.0, 0], None, [0]]
        for version, error in enumerate(errors):
            groups = [t.settle(version), t.settle(version)]
            t.take(version, groups)
            t.write(
                t.learner,
                "step",
                3,
                version=version,
                revision=version + 1,
                applied=True,
                logp_error=error,
                groups=[dict(dispatch=token(i), revision=r, tokens=10, episodes=3) for i, r in groups],
            )
            t.publish(version + 1)
        t.finish()
        report = self.report()
        self.assertNotIn("logp_error", report)
        self.assertEqual(report["problems"], {"invalid_logp_error": len(errors)})

    def test_resume_from_legacy_ledger_does_not_extrapolate_workload(self):
        t = self.trial
        t.launch()
        t.update(0)
        t.finish()
        self.assertNotIn("workload", self.report())
        t.launch(recovered=1)
        groups = [t.settle(1), t.settle(1)]
        t.take(1, groups)
        t.write(
            t.learner,
            "step",
            3,
            version=1,
            revision=2,
            applied=True,
            rank_tokens=[20],
            groups=[
                dict(dispatch=token(i), revision=r, rank=0, calls=4, input_tokens=100, tokens=10, episodes=3)
                for i, r in groups
            ],
        )
        t.publish(2)
        t.finish()
        report = self.report()
        self.assertTrue(report["verified"])
        self.assertEqual(report["trained_tokens"], 40)
        self.assertNotIn("workload", report)

    def test_workload_requires_matching_rank_totals(self):
        t = self.trial
        t.launch()
        t.update(0)
        groups = [t.settle(1), t.settle(1)]
        t.take(1, groups)
        t.write(
            t.learner,
            "step",
            3,
            version=1,
            revision=2,
            applied=True,
            rank_tokens=[19],
            groups=[
                dict(dispatch=token(i), revision=r, rank=0, calls=4, input_tokens=100, tokens=10, episodes=3)
                for i, r in groups
            ],
        )
        t.publish(2)
        t.finish()
        report = self.report()
        self.assertFalse(report["verified"])
        self.assertEqual(report["problems"], {"invalid_learner_workload": 1})
        self.assertNotIn("workload", report)

    def test_worker_weights_must_match_the_published_policy(self):
        t = self.trial
        t.launch()
        t.update(0)
        t.weights[1] = "a" * 64
        t.update(1)
        t.finish()
        report = self.report()
        self.assertFalse(report["verified"])
        self.assertEqual(report["problems"], {"behavior_policy_mismatch": 2})
        self.assertIsNone(cluster_report(self.root)["sampling_by_policy"])

    def test_learner_and_controller_must_agree_on_behavior_revision(self):
        t = self.trial
        t.launch()
        t.update(0)
        groups = [t.settle(1), t.settle(1)]
        t.take(1, [(i, 0) for i, _ in groups])
        t.step(1, groups)
        t.publish(2)
        t.finish()
        report = self.report()
        self.assertEqual(report["updates"], 1)
        self.assertEqual(report["problems"], {"batch_and_step_disagree": 1})

    def test_step_without_publication_is_not_an_update(self):
        t = self.trial
        t.launch()
        t.update(0)
        groups = [t.settle(1), t.settle(1)]
        t.take(1, groups)
        t.step(1, groups)
        report = self.report()
        self.assertEqual((report["updates"], report["unpublished_steps"]), (1, 1))
        self.assertEqual(report["launches"][0]["status"], "running_or_killed")
        self.assertEqual(report["informative_untrained"], 2)
        self.assertTrue(report["verified"])

    def test_recovery_replaces_updates_after_its_checkpoint(self):
        t = self.trial
        t.launch()
        for version in range(3):
            t.update(version)
        t.launch(recovered=1)
        report = self.report()
        self.assertEqual((report["revision"], report["superseded_updates"]), (1, 2))
        t.publish(1)  # AReaL reloads the checkpoint without a training step.
        t.update(1, salt=100)
        t.finish("failed", error="RuntimeError")
        report = self.report()
        self.assertTrue(report["verified"], report["problems"])
        self.assertEqual((report["updates"], report["revision"], report["superseded_updates"]), (2, 2, 2))
        groups = cluster_report(self.root)["sampling_by_policy"]
        self.assertEqual(groups["unattributed_groups"], 2)  # Old revision 2 has different weights.
        self.assertEqual(
            [(r["revision"], r["settled"], r["trained"]) for r in groups["policies"]], [(0, 2, 2), (1, 4, 2)]
        )
        self.assertEqual(report["final_sha256"], f"{102:064x}")
        self.assertEqual(report["trained_groups"], 4)
        self.assertEqual([e["status"] for e in report["launches"]], ["running_or_killed", "failed"])

    def test_torn_publication_is_not_verified(self):
        t = self.trial
        t.launch()
        t.update(0)
        path = role_path(self.root, "controller", t.name)
        path.write_bytes(path.read_bytes()[:-6])
        report = self.report()
        self.assertFalse(report["verified"])
        self.assertEqual(report["problems"], {"controller_torn_tail": 1})
        self.assertEqual(report["updates"], 0)

    def test_missing_records_are_reported(self):
        t = self.trial
        t.launch()
        for version in range(2):
            t.update(version)
        t.finish()
        path = role_path(self.root, "learner", t.name)
        lines = path.read_bytes().splitlines(keepends=True)
        path.write_bytes(lines[0] + lines[2])
        report = self.report()
        self.assertFalse(report["verified"])
        self.assertEqual(
            report["problems"], dict(learner_lost_records=1, publication_without_step=1, revision_gap=1)
        )
        path.write_bytes(b"".join(lines))
        self.trial.close()
        next(self.root.glob(f"*/{WORKER_FILE}")).unlink()
        self.assertEqual(self.report()["problems"], {"untraced_groups": 4})

    def test_duplicate_lag_and_batch_violations(self):
        t = self.trial
        t.launch()
        t.update(0)
        groups = [(1, 0), t.settle(0), t.settle(0)]
        t.take(2, groups)
        t.step(2, groups)
        t.publish(3)
        problems = self.report()["problems"]
        self.assertEqual(
            problems, dict(revision_gap=1, group_used_twice=1, lag_out_of_bounds=1, unexpected_batch_size=1)
        )

    def test_skipped_optimizer_step_is_not_an_update(self):
        t = self.trial
        t.launch()
        groups = [t.settle(0), t.settle(0)]
        t.take(0, groups)
        t.step(0, groups, applied=False)
        t.publish(1)
        report = self.report()
        self.assertEqual((report["updates"], report["problems"]), (0, {"batch_and_step_disagree": 1}))

    def test_runs_without_ledgers_or_accounting_claim_no_updates(self):
        self.assertIsNone(load_trial(self.root))
        self.assertIsNone(cluster_report(self.root)["updates"])
        Ledger(
            role_path(self.root, "controller", launch_name()),
            "controller",
            durable=False,
            accounting=False,
            allocated_gpus=2,
            groups_per_batch=2,
            samples_per_group=3,
            max_lag=1,
        ).close()
        report = cluster_report(self.root)
        self.assertIsNone(report["updates"])
        self.assertIsNone(report["training_mix"])
        self.assertIsNone(report["sampling_by_policy"])
        self.assertFalse(report["training"]["verified"])

    def test_training_mix_links_published_groups_to_matching_receipts(self):
        t = self.trial
        t.launch()
        t.update(0)
        t.settle(1, rewards=(1, 1, 1))  # sampled, never trained
        t.finish()

        def write(group_id, sample, agent, revision=0, digest="0", metrics=None):
            path = t.worker.path.parent / token(group_id * 3 + sample)
            path.mkdir(exist_ok=True)
            (path / "episode.json").write_text(
                json.dumps(
                    dict(
                        agent=agent,
                        reward=int(group_id == 3 or sample > 0),
                        metrics=metrics,
                        dispatch=dict(id=token(group_id), sample=sample, size=3),
                        policy=dict(revision=revision, weight_sha256=digest * 64),
                    )
                )
            )

        for i in range(3):
            write(1, i, "qwen-code")
            write(3, i, "ura-codex", revision=1, digest="1")
        # Missing, ambiguous and stale receipts leave the trained group unassigned.
        for i in range(2):
            write(2, i, "qwen-code")
        for change in (None, dict(agent="ura-codex"), dict(agent="qwen-code", digest="a")):
            if change:
                write(2, 2, **change)
            report = cluster_report(self.root)
            self.assertEqual(report["accepted_groups"], 2)
            self.assertEqual(
                report["training_mix"],
                dict(
                    unattributed_groups=1,
                    by_agent={
                        "qwen-code": dict(groups=1, episodes=3),
                        "ura-codex": dict(groups=0, episodes=0),
                    },
                ),
            )

        write(2, 2, "qwen-code")
        mix = cluster_report(self.root)["training_mix"]
        self.assertEqual(mix["unattributed_groups"], 0)
        self.assertEqual(mix["by_agent"]["qwen-code"], dict(groups=2, episodes=6))
        self.assertNotIn(token(1), json.dumps(mix))

        # One invalid program loop belongs to a published group. The longer
        # loop is in an equal-reward group and appears only in sampled totals.
        write(1, 0, "qwen-code", metrics=dict(invalid=7, physics_steps=0))
        write(3, 0, "ura-codex", revision=1, digest="1", metrics=dict(invalid=11, physics_steps=0))
        report = cluster_report(self.root)
        self.assertEqual(report["overall"]["program_activity"]["invalid_programs"], 18)
        trained = report["training_mix"]["by_agent"]
        self.assertNotIn("program_activity", trained["ura-codex"])
        self.assertEqual(
            trained["qwen-code"]["program_activity"]["invalid_without_steps"],
            dict(episodes=1, invalid_programs=7, timed_episodes=0, total_s=None),
        )

    def test_cluster_report_command(self):
        self.trial.launch()
        self.trial.update(0)
        with redirect_stdout(StringIO()) as output:
            main(["cluster-report", str(self.root)])
        report = json.loads(output.getvalue())
        self.assertEqual(
            (report["updates"], report["accepted_groups"], report["overall"]["sampled_episodes"]), (1, 2, 0)
        )
        self.assertNotIn(token(1), output.getvalue())


if __name__ == "__main__":
    unittest.main()
