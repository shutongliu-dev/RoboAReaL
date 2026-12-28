"""Exercise the external probes with independent, GPU-free client environments."""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

from examples.blackbox_agent.libero_transfer import TASK
from recipes.libero.native_inputs import fingerprint_inputs


class InputTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.demo = self.root / (TASK + "_demo.hdf5")
        self.demo.parent.mkdir()
        self.demo.write_bytes(b"demo1")
        self.chunk = self.root / "chunks/nested/module.js"
        self.chunk.parent.mkdir(parents=True)
        self.chunk.write_text("private JS input")
        cli = self.root / "cli.js"
        cli.write_text("")
        (self.root / "package.json").write_text("{}")
        self.env = dict(
            os.environ,
            LIBERO_DATA=str(self.root),
            QWEN_CLI=str(cli),
            NODE_BIN=sys.executable,
            URA_PYTHON=sys.executable,
            URA_ROOT=str(self.root / "agent"),
            LIBERO_PYTHON=sys.executable,
            PYTHONPATH=str(self.root / "simulation"),
            CUDA_VISIBLE_DEVICES="5",
        )
        for parent, names in [
            ("agent", ["uni_robot_agent", "openai_codex", "codex_cli_bin"]),
            ("simulation", ["libero", "robosuite", "mujoco"]),
        ]:
            for name in names:
                path = self.root / parent / name
                path.mkdir(parents=True)
                (path / "__init__.py").write_text("raise RuntimeError('must not import')")
        (self.root / "agent/codex_cli_bin/__init__.py").write_text(
            "import os\nassert os.environ['CUDA_VISIBLE_DEVICES'] == ''\n"
            "def bundled_codex_path(): return __file__\n"
        )

    def read(self):
        assets, errors = fingerprint_inputs(self.env)
        self.assertEqual(errors, [])
        text = json.dumps(assets)
        for private in (self.root.name, "private JS input", "demo1"):
            self.assertNotIn(private, text)
        return assets

    def test_sources_and_demonstrations_identify_content_in_place(self):
        first = self.read()
        self.assertEqual(self.env["CUDA_VISIBLE_DEVICES"], "5")
        self.assertEqual(first["qwen"]["sources"]["count"], 3)
        self.demo.write_bytes(b"demo2")
        self.chunk.write_text("private JS input changed")
        (self.root / "agent/uni_robot_agent/worker.py").write_text("new = True")
        (self.root / "simulation/libero/task.py").write_text("new = True")
        second = self.read()
        self.assertNotEqual(first["demonstrations"], second["demonstrations"])
        self.assertEqual(first["qwen"]["entry_sha256"], second["qwen"]["entry_sha256"])
        self.assertNotEqual(first["qwen"]["sources"], second["qwen"]["sources"])
        self.assertNotEqual(first["ura"]["uni_robot_agent"], second["ura"]["uni_robot_agent"])
        self.assertEqual(first["ura"]["openai_codex"], second["ura"]["openai_codex"])
        self.assertNotEqual(first["simulator"]["libero"], second["simulator"]["libero"])

    def test_missing_inputs_block_without_leaking_paths(self):
        self.demo.unlink()
        self.env["URA_PYTHON"] = str(self.root / "missing")
        assets, errors = fingerprint_inputs(self.env)
        self.assertEqual(set(assets), {"qwen", "simulator"})
        self.assertEqual(len(errors), 2)
        self.assertNotIn(self.root.name, str(errors))
