"""A completed journal with full, adapter and interrupted reclamation cases."""

from contextlib import ExitStack
import hashlib
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from roboareal.backends.journal import RunJournal
from roboareal.backends.publication import binding_path, make_binding, store_json
from roboareal.backends.retention import archive_access, maintain
from roboareal.weights import optimizer_fingerprints


@unittest.skipUnless(os.name == "posix", "Linux archive locking")
class RetentionTests(unittest.TestCase):
    def setUp(self):
        stack = self.enterContext(ExitStack())
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory())).resolve()
        self.journal = RunJournal(self.root)

        def digest(path):
            filename = "model.safetensors" if path.name == "model" else "adapter_model.safetensors"
            return hashlib.sha256((path / filename).read_bytes()).hexdigest()

        stack.enter_context(patch("roboareal.backends.publication.adapter_digest", side_effect=digest))
        stack.enter_context(patch("roboareal.weights.full_model_digest", side_effect=digest))

    def build(self, full=False):
        kind = "full" if full else "lora"
        previous = make_binding("v5", 5, "0" * 64, self.root, kind=kind)
        self.journal.initialize(previous, {"max_lag": 1})
        self.folders = {}
        for revision in range(6, 11):
            data = str(revision).encode()
            sha = hashlib.sha256(data).hexdigest()
            step = self.journal.checkpoint(revision)
            trained = self.folders[revision] = step / ("model" if full else "adapter")
            served = trained if full else self.journal.registry / "weights" / f"weight_update_v{revision}"
            for folder in {trained, served}:
                folder.mkdir(parents=True)
                (folder / ("model.safetensors" if full else "adapter_model.safetensors")).write_bytes(data)
            for name in ("rng-rank-0.pt", "optim_world_size_1_rank_0.pt", "lr_scheduler.pt", "notes.txt"):
                (trained / name).write_bytes(data)
            current = make_binding(f"v{revision}", revision, sha, served, kind=kind)
            store_json(binding_path(self.journal.registry, current["alias"]), current)
            store_json(
                step / "native-update.json",
                dict(
                    group=revision,
                    parameter_sha256_after=sha,
                    rng_sha256=sha,
                    exported_optimizer_sha256=optimizer_fingerprints(trained),
                    publication=dict(previous=previous, active=current),
                ),
            )
            store_json(self.journal.registry / "active.json", dict(alias=current["alias"]))
            previous = current

    def test_full_pins_preserve_active_and_lag_window(self):
        self.build(full=True)
        preview = maintain(self.journal, 1, pins=[7])
        self.assertEqual((preview["revisions"], preview["bytes"]), ([6, 8], 4))
        self.assertFalse(preview["applied"])
        self.assertTrue((self.folders[6] / "model.safetensors").is_file())
        report = maintain(self.journal, 1, pins=[7], apply=True)
        self.assertEqual(report, dict(preview, applied=True))
        for step in (6, 8):
            self.assertFalse((self.folders[step] / "model.safetensors").exists())
            for filename in ["notes.txt", "rng-rank-0.pt", "lr_scheduler.pt"]:
                self.assertTrue((self.folders[step] / filename).is_file())
        result = self.journal.verify(all_versions=True)
        self.assertEqual(result["verified"], [7, 9, 10])
        self.assertEqual(result["retired"], [6, 8])
        self.assertEqual(maintain(self.journal, 1, pins=[7], apply=True)["bytes"], 0)
        with self.assertRaisesRegex(ValueError, "already been retired"):
            maintain(self.journal, 1, pins=[6])
        with self.assertRaisesRegex(ValueError, "outside"):
            maintain(self.journal, 1, pins=[16])

    def test_evaluator_or_controller_excludes_maintenance(self):
        self.build()
        with (
            archive_access(self.root),
            archive_access(self.root),
            self.assertRaisesRegex(RuntimeError, "archive"),
        ):
            maintain(self.journal, 1, apply=True)
        with self.journal.lock(), self.assertRaisesRegex(RuntimeError, "trainer"):
            maintain(self.journal, 1, apply=True)
        with archive_access(self.root, exclusive=True), self.assertRaisesRegex(RuntimeError, "archive"):
            with archive_access(self.root):
                self.fail("Acquired an already fenced archive")

    def test_preflight_rejects_corrupt_newest_and_path_escapes(self):
        self.build()
        (self.folders[10] / "adapter_model.safetensors").write_bytes(b"bad")
        with self.assertRaisesRegex(ValueError, "Weight mismatch"):
            maintain(self.journal, 1, apply=True)
        self.assertFalse((self.journal.checkpoint(6) / "retired.json").exists())
        old = self.folders[6] / "adapter_model.safetensors"
        alias = self.root / "external"
        old.rename(alias)
        old.symlink_to(alias)
        with self.assertRaisesRegex(ValueError, "regular"):
            maintain(self.journal, 1)
        self.assertTrue(alias.exists())

    def test_interrupted_retirement_is_idempotent_and_detects_replacements(self):
        self.build()
        old = self.folders[6] / "optim_world_size_1_rank_0.pt"
        unlink = Path.unlink

        def interrupted(path, **kwargs):
            if path == old:
                raise OSError("interruption")
            return unlink(path, **kwargs)

        with patch.object(Path, "unlink", interrupted), self.assertRaisesRegex(OSError, "interruption"):
            maintain(self.journal, 4, apply=True)
        self.assertEqual(maintain(self.journal, 4)["weights"], [str(old.relative_to(self.root))])
        original = old.with_name("original")
        old.rename(original)
        old.write_bytes(b"other")
        with self.assertRaisesRegex(ValueError, "replaced"):
            maintain(self.journal, 4, apply=True)
        self.assertEqual(old.read_bytes(), b"other")
        original.replace(old)
        self.assertEqual(maintain(self.journal, 4, apply=True)["bytes"], 1)
        self.assertFalse(old.exists())
        self.assertEqual(self.journal.verify(all_versions=True)["retired"], [6])
