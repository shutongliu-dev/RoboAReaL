"""Trial receipts, collisions, restart checks and the LIBERO host check. No AReaL."""

import os
import sys
import tempfile
import unittest
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from recipes.libero import preflight
from roboareal.rollout.trial import (
    check_trial,
    claim_trial,
    differences,
    read_trial,
    supersede_adapters,
    trial_record,
)

PLAN = dict(
    scheduler="local", nodes=1, gpus_per_node=6, allocated_gpus=6, actor="fsdp:d2", rollout="sglang:d4"
)


@dataclass
class Actor:
    path: str
    backend: str = "fsdp:d2"
    lr: float = 1e-4
    scheduling_spec: list = field(default_factory=lambda: [dict(env_vars={"TOKEN": "private"})])


@dataclass
class Rollout:
    max_concurrent_rollouts: int = 8
    admin_api_key: str = "private"


@dataclass
class Config:
    actor: Actor
    rollout: Rollout = field(default_factory=Rollout)
    seed: int = 1
    trial_name: str = "a"


class TrialIdentityTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.model = Path(temp.name) / "model"
        self.model.mkdir()
        (self.model / "config.json").write_text("{}")
        self.root = Path(temp.name) / "trial"

    def record(self, *, options=None, **config):
        robot = dict(
            groups_per_epoch=8,
            turn_limit=4,
            episode_timeout=10,
            options=dict(
                adapter="lab:Task",
                adapter_options=dict(token="private-lab-value", level=1, **(options or {})),
            ),
        )
        return trial_record(Config(Actor(str(self.model)), **config), robot, PLAN)

    def test_private_values_are_never_stored(self):
        record = self.record()
        self.assertNotIn("private", str(record))
        self.assertEqual(
            differences(record["experiment"], self.record(options={"extra": 1})["experiment"]),
            ["task.adapter_options.extra"],
        )

    def test_libero_resume_requires_the_same_robot_tools(self):
        robot = dict(
            libero_arm="reference",
            groups_per_epoch=8,
            turn_limit=4,
            episode_timeout=10,
            options=dict(adapter="lab:Task", adapter_options={}),
        )
        record = trial_record(Config(Actor(str(self.model))), robot, PLAN)
        self.assertEqual(record["experiment"]["task"]["ura_tool_scope"], "episode_robot_mcp_v1")
        self.assertNotIn("ura_tool_scope", self.record()["experiment"]["task"])
        self.root.mkdir()
        claim_trial(self.root, record, resume=False)
        del record["experiment"]["task"]["ura_tool_scope"]
        with self.assertRaisesRegex(ValueError, "ura_tool_scope"):
            check_trial(self.root, record, resume=True)

    def test_collision_restart_and_tampering(self):
        record = self.record()
        self.assertFalse(check_trial(self.root, record, resume=True))
        self.assertFalse(self.root.exists())
        self.root.mkdir()
        self.assertFalse(claim_trial(self.root, record, resume=False))
        with self.assertRaisesRegex(ValueError, "new trial_name"):
            claim_trial(self.root, record, resume=False)
        self.assertTrue(claim_trial(self.root, self.record(trial_name="renamed"), resume=True))
        with self.assertRaisesRegex(ValueError, "learning.seed"):
            claim_trial(self.root, self.record(seed=2), resume=True)
        self.assertEqual(read_trial(self.root), record)
        receipt = self.root / "run.json"
        receipt.write_text(receipt.read_text().replace('"seed": 1', '"seed": 2'))
        with self.assertRaisesRegex(ValueError, "modified"):
            read_trial(self.root)

    def test_directory_without_receipt_is_not_adopted(self):
        (self.root / ("a" * 32)).mkdir(parents=True)
        for resume in (False, True):
            with self.assertRaisesRegex(ValueError, "without a receipt"):
                check_trial(self.root, self.record(), resume=resume)

    def test_model_change_is_an_experiment_change(self):
        before = self.record()
        (self.model / "model.safetensors").write_bytes(b"1234")
        self.assertEqual(differences(before["experiment"], self.record()["experiment"]), ["model"])
        for name in ("model.safetensors", "tokenizer.json"):
            path = self.model / name
            path.write_bytes(b"1234")
            original = self.record()
            replacement = self.model / "replacement"
            replacement.write_bytes(b"4321")
            replacement.replace(path)
            self.assertNotEqual(original["experiment_sha256"], self.record()["experiment_sha256"])
        (self.model / "config.json").unlink()
        with self.assertRaisesRegex(ValueError, "config.json"):
            self.record()

    def test_only_abandoned_adapter_digests_are_set_aside(self):
        self.root.mkdir()
        for name in (
            "weight_update_v2.robot.json",
            "weight_update_v3.robot.json",
            "weight_update_v10.robot.json",
            "weight_update_v4",
            "other.json",
        ):
            (self.root / name).write_text(name)
        self.assertEqual(supersede_adapters(self.root, 2), [3, 10])
        self.assertEqual(
            sorted(p.name for p in self.root.iterdir() if p.is_file()),
            ["other.json", "weight_update_v2.robot.json", "weight_update_v4"],
        )
        (archived,) = self.root.glob("superseded-*")
        self.assertEqual(
            (archived / "weight_update_v3.robot.json").read_text(), "weight_update_v3.robot.json"
        )
        self.assertEqual(supersede_adapters(self.root, 2), [])


class PreflightTests(unittest.TestCase):
    def test_ura_root_accepts_multiple_import_directories(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, URA_PYTHON=sys.executable):
            sdk = Path(tmp) / "sdk"
            os.environ["URA_ROOT"] = os.pathsep.join([tmp, str(sdk)])
            self.assertIn("URA_ROOT", " ".join(preflight._agent_problems(["ura"])))
            sdk.mkdir()
            self.assertEqual(list(preflight._agent_problems(["ura"])), [])

    def test_each_missing_input_is_named(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(
                os.environ,
                URA_PYTHON=f"{tmp}/python",
                URA_ROOT=f"{tmp}/ura",
                QWEN_CLI=f"{tmp}/cli.js",
                NODE_BIN=f"{tmp}/node",
            ),
            patch.object(preflight, "find_spec", return_value=None),
            patch.object(preflight, "NATIVE", Path(tmp)),
        ):
            options = dict(data=tmp, python=f"{tmp}/python", execution=dict(backend="native"))
            text = "\n".join(preflight.inspect_host(options))
            for name in (
                "LIBERO_DATA",
                "h5py",
                "msgpack",
                "LIBERO_PYTHON",
                "native.build",
                "URA_PYTHON",
                "URA_ROOT",
                "QWEN_CLI",
                "NODE_BIN",
            ):
                self.assertIn(name, text)
            # A remote simulator host owns its interpreter and extension.
            remote = "\n".join(preflight.inspect_host(dict(options, host="lab-gpu")))
            self.assertNotIn("LIBERO_PYTHON", remote)
            self.assertNotIn("native.build", remote)

    def test_ready_host_has_no_problems(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(
                os.environ,
                URA_PYTHON=sys.executable,
                URA_ROOT=tmp,
                QWEN_CLI=__file__,
                NODE_BIN=sys.executable,
            ),
            patch.object(preflight, "find_spec", return_value=SimpleNamespace()),
            patch.object(preflight, "NATIVE", Path(tmp)),
        ):
            demo = Path(tmp) / (preflight.SPATIAL[0] + "_demo.hdf5")
            demo.parent.mkdir(parents=True, exist_ok=True)
            demo.touch()
            (Path(tmp) / "_chunk.cpython.so").touch()
            self.assertEqual(
                preflight.inspect_host(
                    dict(data=tmp, python=sys.executable, execution=dict(backend="native"))
                ),
                [],
            )


if __name__ == "__main__":
    unittest.main()
