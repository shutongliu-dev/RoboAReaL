"""Acceptance checks for the client-only research preview."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import tomllib
import unittest
from unittest.mock import patch

from roboareal import __version__, demo

ROOT = Path(__file__).resolve().parents[1]


class PreviewTests(unittest.TestCase):
    def test_offline_cli_without_site_packages(self):
        python = [sys.executable, "-S", "-m"]
        output = subprocess.check_output([*python, "roboareal", "demo"], cwd=ROOT)
        self.assertEqual(output, subprocess.check_output([*python, "roboareal.cli", "demo"], cwd=ROOT))
        report = json.loads(output)
        self.assertEqual(report["replay_matches"], 3)
        self.assertEqual((report["fresh_actions"], report["branched_actions"]), (12, 8))
        self.assertEqual([x["reward"] for x in report["branches"]], [1, 0, 0])
        self.assertAlmostEqual(sum(x["advantage"] for x in report["branches"]), 0, places=5)

    def test_external_agent_over_local_http(self):
        with tempfile.TemporaryDirectory() as tmp:
            for limit, expected in [(1, 0), (0, 1)]:
                out = Path(tmp) / str(limit)
                result = subprocess.check_output(
                    [
                        sys.executable,
                        "-S",
                        "-m",
                        "examples.blackbox_agent.run_qwen_code_mcp",
                        "--env",
                        "goal2d",
                        "--agent",
                        "minimal",
                        "--output",
                        out,
                        "--move-limit",
                        str(limit),
                    ],
                    cwd=ROOT,
                    timeout=30,
                )
                self.assertEqual(json.loads(result)["reward"], expected)
                record = json.loads((out / "result.json").read_bytes())
                self.assertEqual(record["agent"]["exit_code"], 0)
                self.assertEqual(record["success"], bool(expected))

    def test_detect_broken_restore(self):
        with patch.object(demo.StateStore, "load", return_value={"physical": {}}):
            with self.assertRaisesRegex(RuntimeError, "saved decision"):
                demo.run()

    def test_client_errors_point_to_the_missing_resource(self):
        with tempfile.TemporaryDirectory() as tmp:
            for args, hint in [
                (["status", tmp], "run.json"),
                (
                    [
                        "evaluate",
                        tmp,
                        "--output",
                        str(Path(tmp) / "missing"),
                        "--resume",
                        "--policy-gpu",
                        "0",
                        "--render-gpus",
                        "0",
                        "--seeds",
                        "1",
                    ],
                    "evaluation-plan.json",
                ),
                (["cluster", "--config", "configs/cluster/libero.yaml", "--dry-run"], "AReaL 2.1.1"),
            ]:
                with self.subTest(args=args):
                    result = subprocess.run(
                        [sys.executable, "-ES", "-m", "roboareal", *args],
                        cwd=ROOT,
                        capture_output=True,
                        text=True,
                    )
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(hint, result.stderr)
                    self.assertNotIn("Traceback", result.stderr)

    def test_installer_does_not_touch_existing_directory(self):
        with tempfile.TemporaryDirectory() as path:
            marker = Path(path) / "existing"
            marker.write_bytes(b"unchanged")
            run = subprocess.run(
                [sys.executable, "-I", ROOT / "scripts/install_alpha.py", "--venv", path],
                capture_output=True,
                text=True,
            )
            self.assertEqual(run.returncode, 2)
            self.assertIn("exists", run.stderr)
            self.assertEqual(list(Path(path).iterdir()), [marker])
            self.assertEqual(marker.read_bytes(), b"unchanged")

    def test_client_lock_matches_build_and_metadata(self):
        config = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        project = config["project"]
        self.assertEqual(project["version"], __version__)
        self.assertEqual(project["license"], "Apache-2.0")
        self.assertEqual(project["dependencies"], [])
        lines = (ROOT / "requirements" / "alpha.txt").read_text().splitlines()
        pins = {line.split()[0] for line in lines if line and line[0].isalpha()}
        self.assertTrue(set(config["build-system"]["requires"]) <= pins)
        self.assertEqual({p.split("==")[0] for p in pins}, {"pdm-backend", "PyYAML", "msgpack"})
