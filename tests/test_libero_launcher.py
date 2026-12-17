"""Exercise the isolated LIBERO launcher's exact argv and worker environment."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from recipes.libero.env_adapter import worker_python
from recipes.libero.prepare_worker import prepare
from roboareal.backends.worker import worker_command


@unittest.skipUnless(sys.platform.startswith("linux"), "Linux worker launcher")
class WorkerLauncherTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.source = self.root / "suite's $dir"
        package = self.source / "libero/libero"
        for name in ("bddl_files", "assets", "init_files"):
            (package / name).mkdir(parents=True)
        (package / "__init__.py").touch()
        self.runtime = self.root / "worker's caches"

    def test_spawned_worker_keeps_both_import_roots_and_exact_arguments(self):
        launcher = prepare(self.source, self.runtime, data=self.root, software_egl=True)
        (self.root / "probe.py").write_text(
            "import json, os, sys\n"
            "from libero import libero\n"
            "print(json.dumps([sys.argv[1:], libero.__file__, os.getenv('LIBERO_PYTHON'),\n"
            "     os.getenv('LIBERO_CONFIG_PATH'), os.getenv('CUDA_VISIBLE_DEVICES'),\n"
            "     os.getenv('LIBGL_ALWAYS_SOFTWARE'), os.getenv('LIBERO_DATA'), sys.stdin.read()]))\n"
        )
        args = ["two words", "$HOME", "first\nsecond"]
        command = worker_command(launcher, self.root, "probe", gpu=4, arguments=args)
        probe = subprocess.run(command, check=True, text=True, capture_output=True, input="wire", timeout=15)
        self.assertEqual(
            json.loads(probe.stdout),
            [
                args,
                str(self.source / "libero/libero/__init__.py"),
                str(launcher),
                str(self.runtime),
                "4",
                "1",
                str(self.root),
                "wire",
            ],
        )
        config = json.loads((self.runtime / "config.yaml").read_bytes())
        self.assertEqual(config["assets"], str(self.source / "libero/libero/assets"))
        with self.assertRaises(FileExistsError):
            prepare(self.source, self.runtime)
        with patch.dict(os.environ, LIBERO_PYTHON=str(launcher)):
            self.assertEqual(worker_python(), str(launcher))

    def test_remote_worker_needs_only_assets_and_preserves_hardware_rendering(self):
        launcher = prepare(self.source, self.runtime)
        self.assertNotIn("LIBGL_ALWAYS_SOFTWARE", launcher.read_text())
        self.assertTrue((self.runtime / "datasets").is_dir())

    def test_invalid_input_does_not_publish_a_launcher(self):
        with self.assertRaisesRegex(ValueError, "LIBERO checkout"):
            prepare(self.root, self.runtime)
        with self.assertRaisesRegex(ValueError, "dataset"):
            prepare(self.source, self.runtime, data=__file__)
        self.assertFalse(self.runtime.exists())
