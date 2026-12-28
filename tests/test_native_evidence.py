"""Exercise the public offline evidence checks, including plausible accounting mistakes."""

import importlib.util
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "docs/evidence"
SCRIPT = ROOT / "native/verify.py"
RESTART = ROOT / "native/verify_restart.py"


def load_checks(path):
    spec = importlib.util.spec_from_file_location("native_evidence", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


evidence = load_checks(SCRIPT)
restart = load_checks(RESTART)


class NativeEvidenceTests(unittest.TestCase):
    def test_archived_results_without_site_packages(self):
        run = subprocess.run([sys.executable, "-IS", str(SCRIPT)], capture_output=True, text=True)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertIn("4.77 updates/h", run.stdout)
        self.assertIn("72.6%", run.stdout)

    def test_case_index_is_not_demonstration_number(self):
        panel = evidence.read("held-out-smoke.json")
        case = next(c for c in panel["cases"] if c["index"] == 46)
        case["seed"] = 46
        with self.assertRaisesRegex(ValueError, "misindexed case"):
            evidence.check_diagnostic(evidence.read("native-smoke.json"), panel)

    def test_reject_sampled_count_as_trained_count(self):
        data = evidence.read("native-eight-groups.json")
        data["trial"]["training"]["trained_episodes"] = data["trial"]["sampling"]["sampled_episodes"]
        with self.assertRaisesRegex(ValueError, "trained episodes"):
            evidence.check_full_batch(data)

    def test_reject_omitted_failure_time(self):
        data = evidence.read("native-publication.json")
        data["controller"]["controller_s"] = data["before"]["elapsed_s"] + data["resumed"]["seconds_to_publication"]
        with self.assertRaisesRegex(ValueError, "controller time"):
            evidence.check_publication(data)

    def test_reject_unpublished_tokens(self):
        data = evidence.read("native-publication.json")
        data["controller"]["trained_response_tokens"] += data["interruption"]["unpublished_tokens"]
        with self.assertRaisesRegex(ValueError, "retained tokens"):
            evidence.check_publication(data)


class RestartTests(unittest.TestCase):
    def setUp(self):
        self.data = restart.read(RESTART.with_name("native-restart.json"))
        self.prior = evidence.read("native-publication.json")

    def test_controller_time_includes_idle_tail(self):
        run = subprocess.run([sys.executable, "-IS", str(RESTART)], capture_output=True, text=True)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertIn("18.69 controller hours", run.stdout)
        self.assertIn("11.16 hours after last recorded agent exit", run.stdout)
        self.assertIn("v0 unloaded", run.stdout)

    def test_reject_omitting_unpublished_wait(self):
        saved = self.data["restart"]
        saved["launch_durations_s"][1] = self.data["second_launch_updates"][-1]["publication_from_launch_s"]
        saved["combined_controller_s"] = saved["through_publication_s"]
        with self.assertRaisesRegex(ValueError, "lost time after v20"):
            restart.check_restart(self.data, self.prior)

    def test_controller_timeout_does_not_prove_agent_timeout(self):
        tail = self.data["restart"]["since_publication"]
        tail["agent_timeouts"] = len(tail["timeout_events_s"])
        with self.assertRaisesRegex(ValueError, "controller versus process"):
            restart.check_restart(self.data, self.prior)

    def test_boundary_admission_requires_every_requested_token(self):
        self.data["serving_test"]["checked"]["admitted"]["generated"] -= 1
        with self.assertRaisesRegex(ValueError, "clipped generation"):
            restart.check_serving(self.data, evidence.read("native-eight-groups.json")["trial"])

    def test_reject_adapter_from_another_trial(self):
        self.data["serving_test"]["adapters_sha256"][1] = self.prior["published_adapter_sha256"][1]
        with self.assertRaisesRegex(ValueError, "serving adapters"):
            restart.check_serving(self.data, evidence.read("native-eight-groups.json")["trial"])
