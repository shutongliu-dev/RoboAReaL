import subprocess
import importlib.util
import sys
import tempfile
import time
import unittest
from pathlib import Path

from roboareal.backends.journal import RunJournal
from roboareal.backends.publication import binding_path, make_binding, store_json
from roboareal.backends.run_report import prune_candidates
from roboareal.backends.worker import worker_command


class JournalTests(unittest.TestCase):
    def setUp(self):
        # A version-like parent name must not identify the checkpoint.
        self.temporary = tempfile.TemporaryDirectory(prefix="journal-v6-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        self.journal = RunJournal(self.root)
        self.config = {"max_lag": 1}
        self.initial = make_binding("roboareal-v5", 5, "a" * 64, self.root)
        self.journal.initialize(self.initial, self.config)

    def stage(self, revision, previous, group):
        weights = self.journal.registry / "weights" / f"weight_update_v{revision}"
        weights.mkdir(parents=True)
        entry = make_binding(f"roboareal-v{revision}", revision, f"{revision:x}" * 64, weights)
        store_json(binding_path(self.journal.registry, entry["alias"]), entry, immutable=True)
        directory = self.journal.checkpoint(revision)
        (directory / "adapter").mkdir(parents=True)
        store_json(
            directory / "native-update.json",
            {
                "group": group,
                "parameter_sha256_after": entry["weight_sha256"],
                "publication": {"previous": previous, "active": entry},
            },
        )
        return entry

    def commit(self, entry):
        store_json(self.journal.registry / "active.json", {"alias": entry["alias"]})

    def test_readonly_verification_checks_each_recovery_artifact(self):
        import hashlib
        from unittest.mock import patch
        from roboareal.weights import optimizer_fingerprints

        with self.assertRaisesRegex(ValueError, "No committed"):
            self.journal.verify()
        dirs = []
        identities = {}
        version = self.initial
        for rev in (6, 7):
            previous = version
            version = self.stage(rev, previous, rev)
            directory = self.journal.checkpoint(rev)
            files = directory / "adapter"
            dirs.append(files)
            identities[files] = identities[Path(version["adapter"])] = version["weight_sha256"]
            for name in ("lr_scheduler.pt", "optim_world_size_1_rank_0.pt", "rng-rank-0.pt"):
                (files / name).write_bytes(b"weights")
            store_json(
                directory / "native-update.json",
                dict(
                    group=rev,
                    parameter_sha256_after=version["weight_sha256"],
                    publication=dict(previous=previous, active=version),
                    rng_sha256=hashlib.sha256(b"weights").hexdigest(),
                    exported_optimizer_sha256=optimizer_fingerprints(files),
                ),
            )
            self.commit(version)

        with patch("roboareal.backends.publication.adapter_digest", side_effect=identities.__getitem__):
            self.assertEqual(self.journal.verify(all_versions=True)["verified"], [6, 7])
            (dirs[0] / "lr_scheduler.pt").write_bytes(b"changed")
            self.assertEqual(self.journal.verify()["verified"], [7])
            with self.assertRaisesRegex(ValueError, "scheduler"):
                self.journal.verify(all_versions=True)
            (dirs[1] / "rng-rank-0.pt").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "RNG state mismatch"):
                self.journal.verify()
        with patch("roboareal.backends.publication.adapter_digest", return_value="f" * 64):
            with self.assertRaisesRegex(ValueError, "Weight mismatch"):
                self.journal.verify()

    def admit(self, group, binding, *, ready=False):
        directory = self.journal.groups / f"{group:04d}"
        directory.mkdir(parents=True)
        store_json(directory / "admission.json", {"group": group, "policy": binding})
        if ready:
            store_json(directory / "rollouts.json", {"group": group})

    def test_resume_skips_committed_work_and_archives_uncommitted_publication(self):
        self.admit(0, self.initial, ready=True)
        self.admit(1, self.initial, ready=True)
        staged = self.stage(6, self.initial, 0)
        initial, active, history = self.journal.recover(self.config)
        self.assertEqual((initial, active, history), (self.initial, self.initial, []))
        self.assertFalse(Path(staged["adapter"]).exists())
        self.assertEqual(len(list((self.root / "interrupted").glob("*/v6/native-update.json"))), 1)
        self.assertEqual(self.journal.backlog(set(), 5, 1), ([0, 1], 2))

        published = self.stage(6, self.initial, 0)
        self.commit(published)
        self.admit(2, published)
        _, active, history = self.journal.recover(self.config)
        self.assertEqual(active, published)
        self.assertEqual(self.journal.backlog({row["group"] for row in history}, 6, 1), ([1, 2], 3))
        bad = self.stage(7, published, 0)
        self.commit(bad)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.journal.recover(self.config)

    def test_pruning_protects_current_and_admissible_old_weights(self):
        v6 = self.stage(6, self.initial, 0)
        v7 = self.stage(7, v6, 1)
        v8 = self.stage(8, v7, 2)
        self.commit(v8)
        self.assertEqual(
            set(prune_candidates(self.journal, 1)),
            {self.journal.checkpoint(6) / "adapter", Path(v6["adapter"])},
        )
        self.assertFalse(prune_candidates(self.journal, 3))

    def test_recovery_skips_rejected_and_discarded_groups(self):
        for group in range(4):
            self.admit(group, self.initial, ready=True)
        for group, file in enumerate(("completion", "consumption", "discard")):
            store_json(self.journal.groups / f"{group:04d}" / f"{file}.json", {"accepted": False})
        self.assertEqual(self.journal.backlog(set(), 5, 1), ([3], 4))

    def test_retired_model_can_only_supply_finished_groups(self):
        self.admit(0, self.initial)
        self.admit(1, self.initial, ready=True)
        v6 = self.stage(6, self.initial, 2)
        self.commit(v6)
        self.admit(3, v6)
        marker = self.journal.registry / "updating.json"
        store_json(marker, {"target_revision": 7})
        self.journal.recover(self.config)
        self.assertFalse(marker.exists())
        self.assertEqual(self.journal.backlog(set(), 6, 1, resident_only=True), ([1, 3], 4))
        self.assertTrue((self.journal.groups / "0000/discard.json").exists())

    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires PyTorch")
    def test_training_rng_restores_all_streams_and_detects_corruption(self):
        import random
        import torch
        import numpy as np
        from roboareal.trainer.randomness import save_rng, restore_rng

        def sample():
            values = [random.random(), np.random.normal(), torch.rand(1).item()]
            if torch.cuda.is_initialized():
                values.append(torch.rand(1, device="cuda").item())
            return values

        sample()
        digest = save_rng(self.root)
        expected = sample()
        sample()
        restore_rng(self.root, digest)
        self.assertEqual(sample(), expected)
        (self.root / "rng-rank-0.pt").write_bytes(b"tampered")
        with self.assertRaisesRegex(ValueError, "digest"):
            restore_rng(self.root, digest)

    def test_ssh_command_uses_worker_host_paths(self):
        command = worker_command(
            "/env/bin/python",
            "/srv/RoboAReaL Work",
            "recipes.maniskill.worker",
            gpu=3,
            host="worker",
            arguments=("--seed", 17),
        )
        self.assertEqual(command[-2], "worker")
        self.assertIn("'PYTHONPATH=/srv/RoboAReaL Work'", command[-1])

    @unittest.skipUnless(sys.platform.startswith("linux"), "requires Linux process groups")
    def test_proxy_shutdown_reaps_the_running_agent_without_scoring_it(self):
        from concurrent.futures import ThreadPoolExecutor
        from threading import Event
        from unittest.mock import patch

        from roboareal.blackbox import AgentLaunchSpec, run_external_agent

        ready = self.root / "agent-pid"
        script = (
            "import os,sys,time;from pathlib import Path;"
            "Path(sys.argv[1]).write_text(str(os.getpid()));time.sleep(25)"
        )
        spec = AgentLaunchSpec("waiting", [sys.executable, "-c", script, str(ready)], timeout_s=30)
        stop = Event()
        options = dict(
            gateway_url="http://127.0.0.1",
            model_url="http://127.0.0.1/v1",
            model_name="test",
            session_id="test",
            output_dir=self.root / "agent",
            cancel=stop,
        )
        with ThreadPoolExecutor(max_workers=1) as executor:
            result = executor.submit(run_external_agent, spec, **options)
            deadline = time.monotonic() + 8
            while not ready.exists() and time.monotonic() < deadline and not result.done():
                time.sleep(0.02)
            stop.set()
            with self.assertRaises(InterruptedError):
                result.result(timeout=12)
        self.assertFalse((Path("/proc") / ready.read_text()).exists())
        with patch("roboareal.blackbox.subprocess.Popen") as spawn, self.assertRaises(InterruptedError):
            run_external_agent(spec, **options)
        spawn.assert_not_called()

    @unittest.skipUnless(sys.platform.startswith("linux"), "requires Linux child subreaper")
    def test_orphaned_engine_stops_even_if_server_exits_first(self):
        from roboareal.backends.child_guard import guarded_command

        pidfile = self.root / "worker"
        engine = """
import os, sys, time
from pathlib import Path
Path(sys.argv[1]).write_text(str(os.getpid()))
time.sleep(30)
"""
        server = """
import subprocess, sys, time
from pathlib import Path
subprocess.Popen([sys.executable, '-c', *sys.argv[1:]], start_new_session=True)
while not Path(sys.argv[2]).is_file():
    time.sleep(.01)
sys.exit(7)
"""
        result = subprocess.run(
            guarded_command([sys.executable, "-c", server, engine, str(pidfile)]),
            start_new_session=True,
            timeout=15,
        )
        self.assertEqual(result.returncode, 7)
        self.assertFalse((Path("/proc") / pidfile.read_text()).exists())

    @unittest.skipUnless(sys.platform.startswith("linux"), "requires Linux parent-death signaling")
    def test_guard_itself_can_be_killed_without_leaking_its_direct_child(self):
        from roboareal.backends.child_guard import guarded_command

        ready, stopped = self.root / "ready", self.root / "stopped"
        worker = """
from pathlib import Path
import signal, sys, time
def terminate(*_):
    Path(sys.argv[2]).touch()
    sys.exit(0)
signal.signal(signal.SIGTERM, terminate)
Path(sys.argv[1]).touch()
time.sleep(12)
"""
        guard = subprocess.Popen(
            guarded_command([sys.executable, "-c", worker, str(ready), str(stopped)]), start_new_session=True
        )
        try:
            end = time.monotonic() + 5
            while not ready.exists() and time.monotonic() < end:
                time.sleep(0.02)
            self.assertTrue(ready.exists())
        finally:
            guard.kill()
            guard.wait(timeout=3)
        end = time.monotonic() + 5
        while not stopped.exists() and time.monotonic() < end:
            time.sleep(0.02)
        self.assertTrue(stopped.exists())

    @unittest.skipUnless(sys.platform.startswith("linux"), "requires Linux parent-death signaling")
    def test_owned_worker_stops_when_launcher_is_killed(self):
        ready, stopped = self.root / "ready", self.root / "stopped"
        worker = """
import signal, sys, time
from pathlib import Path
def stop(*args):
    Path(sys.argv[2]).touch()
    sys.exit(0)
signal.signal(signal.SIGTERM, stop)
Path(sys.argv[1]).touch()
time.sleep(10)
"""
        launcher = """
import subprocess, sys
from roboareal.backends.child_guard import guarded_command
subprocess.Popen(guarded_command([sys.executable, '-c', *sys.argv[1:]]), start_new_session=True).wait()
"""
        process = subprocess.Popen([sys.executable, "-c", launcher, worker, str(ready), str(stopped)])
        try:
            deadline = time.monotonic() + 4
            while not ready.exists() and time.monotonic() < deadline:
                time.sleep(0.05)
            self.assertTrue(ready.exists())
            process.kill()
            process.wait(timeout=3)
            deadline = time.monotonic() + 4
            while not stopped.exists() and time.monotonic() < deadline:
                time.sleep(0.05)
            self.assertTrue(stopped.exists())
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
