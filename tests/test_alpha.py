"""Acceptance checks for the client-only research preview."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import tomllib
import unittest
from unittest.mock import patch

from roboareal import demo

ROOT = Path(__file__).resolve().parents[1]


class PreviewTests(unittest.TestCase):
    def test_offline_cli_without_site_packages(self):
        command = [sys.executable, "-S", "-m", "roboareal.cli", "demo"]
        output = subprocess.check_output(command, cwd=ROOT)
        self.assertEqual(output, subprocess.check_output(command, cwd=ROOT))
        report = json.loads(output)
        self.assertEqual(report["replay_matches"], 3)
        self.assertEqual((report["fresh_actions"], report["branched_actions"]), (12, 8))
        self.assertEqual([x["reward"] for x in report["branches"]], [1, 0, 0])
        self.assertAlmostEqual(sum(x["advantage"] for x in report["branches"]), 0, places=5)

    def test_detect_broken_restore(self):
        with patch.object(demo.StateStore, "load", return_value={"physical": {}}):
            with self.assertRaisesRegex(RuntimeError, "saved decision"):
                demo.run()

    def test_installer_does_not_touch_existing_directory(self):
        with tempfile.TemporaryDirectory() as path:
            marker = Path(path) / "existing"
            marker.write_bytes(b"unchanged")
            run = subprocess.run([sys.executable, "-I", ROOT / "scripts/install_alpha.py", "--venv", path],
                                 capture_output=True, text=True)
            self.assertEqual(run.returncode, 2)
            self.assertIn("exists", run.stderr)
            self.assertEqual(list(Path(path).iterdir()), [marker])
            self.assertEqual(marker.read_bytes(), b"unchanged")

    def test_client_lock_matches_build_and_metadata(self):
        config = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        project = config["project"]
        self.assertEqual(project["version"], "0.1.0a1")
        self.assertEqual(project["license"], "Apache-2.0")
        self.assertEqual(project["dependencies"], [])
        lines = (ROOT / "requirements-alpha.txt").read_text().splitlines()
        pins = {line.split()[0] for line in lines if line and line[0].isalpha()}
        self.assertTrue(set(config["build-system"]["requires"]) <= pins)
        self.assertEqual({p.split("==")[0] for p in pins}, {"setuptools", "wheel", "PyYAML", "msgpack"})

    def test_gpu_constraints_match_preflight_record(self):
        record = json.loads((ROOT / "docs/evidence/2026-12-26/native-eight-groups.json").read_bytes())
        for stage, role in (("train", "training"), ("eval", "evaluation")):
            with self.subTest(stage=stage):
                path = ROOT / f"recipes/libero/constraints-{stage}-cu129.txt"
                entries = {s for s in path.read_text().splitlines() if s and not s.startswith("#")}
                packages = record["training"]["packages"][role]
                self.assertEqual(entries, {f"{k.replace('_', '-')}=={v}" for k, v in packages.items()
                                           if k not in {"areal", "python"}})
