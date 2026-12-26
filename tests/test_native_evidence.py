"""Exercise the public offline evidence checks, including plausible accounting mistakes."""

import importlib.util
import subprocess
import sys
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "docs/evidence/2026-12-26/verify.py"
spec = importlib.util.spec_from_file_location("native_evidence", SCRIPT)
evidence = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evidence)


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
