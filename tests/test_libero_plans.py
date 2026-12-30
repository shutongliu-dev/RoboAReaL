"""LIBERO configuration, supported assets and offline replay contracts."""

import json
import shlex
import unittest
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
from xml.etree import ElementTree as ET

from examples.blackbox_agent.libero_transfer import BowlTransfer
from recipes.libero.assets import physics_xml
from recipes.libero.dynamics_bench import probe_data, run_case
from recipes.libero.env_adapter import worker_target
from recipes.libero.execution import Execution
from recipes.libero.execution_study import job_templates, main, summarize
from roboareal.backends.worker import worker_command
from roboareal.rollout.external import validate_cache_options
from roboareal.transitions import TransitionOptions


class ExecutionTests(unittest.TestCase):
    def test_only_replay_requires_a_source(self):
        with TemporaryDirectory() as tmp:
            output = Path(tmp) / "study"
            argv = ["study", str(output), "--arms", "reference"]
            with patch("sys.argv", [*argv, "--data", tmp, "--gpus", "0"]), redirect_stderr(StringIO()) as err:
                with self.assertRaises(SystemExit):
                    main()
                self.assertIn("Replay needs --source", err.getvalue())
                self.assertFalse(output.exists())
            with patch("sys.argv", [*argv, "--plans-only"]):
                main()
            self.assertTrue((output / "jobs/reference.json").is_file())

    def test_remote_paths_use_the_existing_ssh_worker_protocol(self):
        for host, root in (
            ("gpu", None),
            ("gpu", "relative"),
            ("-F", "/srv/repo"),
            ("two hosts", "/srv/repo"),
        ):
            with self.assertRaises(ValueError):
                worker_target("python", host=host, root=root)
        opts = dict(
            python="/srv/sim env/bin/python", host="lab-gpu", worker_root="/srv/Robo AReaL", data="data"
        )
        workload = BowlTransfer(SimpleNamespace(output=Path("runs")), opts)
        target = workload.target
        args = worker_command(
            target.python, target.root, "roboareal.backends.environment", gpu=3, host=target.host
        )
        self.assertIn("BatchMode=yes", args)
        self.assertEqual(args[-2], "lab-gpu")
        self.assertIn(opts["python"], shlex.split(args[-1]))
        self.assertIn("PYTHONPATH=/srv/Robo AReaL", shlex.split(args[-1]))
        with patch("examples.blackbox_agent.libero_transfer.LiberoAdapter") as launch:
            workload.environment(2, 3)
            self.assertEqual(launch.call_args.kwargs["host"], opts["host"])
            self.assertEqual(launch.call_args.kwargs["root"], opts["worker_root"])

    def test_visual_compilation_keeps_inertial_and_referenced_geometry(self):
        xml = """<mujoco>
          <compiler inertiagrouprange="0 0"/>
          <asset><texture name="t"/><material name="m" texture="t"/>
            <mesh name="shared"/><mesh name="unused"/><mesh name="pinned"/></asset>
          <worldbody>
            <geom name="visual" mesh="unused" group="1" type="mesh" contype="0" conaffinity="0"/>
            <geom name="also_visual" mesh="shared" group="1" type="mesh" contype="0" conaffinity="0"/>
            <geom name="inertia" mesh="shared" group="0" type="mesh" contype="0" conaffinity="0"/>
            <geom name="explicit" mesh="pinned" group="1" type="mesh" contype="0" conaffinity="0"/>
            <geom name="active" mesh="pinned" group="1" type="mesh" contype="1" conaffinity="0"/>
          </worldbody>
          <contact><pair geom1="explicit" geom2="active"/></contact>
        </mujoco>"""
        light = ET.fromstring(physics_xml(xml))
        self.assertEqual([e.get("name") for e in light.iter("mesh")], ["shared", "pinned"])
        self.assertEqual(
            [e.get("type") for e in light.iter("geom")], ["sphere", "sphere", "mesh", "mesh", "mesh"]
        )
        self.assertIsNone(light.find("asset/texture"))
        self.assertIsNone(light.find("asset/material").get("texture"))
        for bad in (xml.replace("0 0", "0 5"), xml.replace("<worldbody>", "<default/><worldbody>")):
            with self.assertRaises(ValueError):
                physics_xml(bad)

    def test_training_defers_frames_but_replay_keeps_an_eager_reference(self):
        path = Path(__file__).resolve().parents[1] / "configs/libero-transfer.json"
        training = json.loads(path.read_bytes())["options"]
        self.assertTrue(training["reset_cache_images"])
        options = training["adapter_options"]
        self.assertEqual(
            BowlTransfer(None, options).execution, Execution(lazy_render=True, cache_render=True)
        )
        reference_job = job_templates()["reference"]["options"]
        self.assertFalse(reference_job.get("reset_cache_images", False))
        reference = reference_job["adapter_options"]
        self.assertEqual(BowlTransfer(None, reference).execution, Execution())

    def test_ablation_jobs_hold_policy_and_training_budget_fixed(self):
        jobs = job_templates(profile=True)
        for name, job in jobs.items():
            with self.subTest(name=name):
                self.assertEqual(
                    {k: v for k, v in job.items() if k != "options"},
                    {k: v for k, v in jobs["reference"].items() if k != "options"},
                )
                options = job["options"]
                self.assertTrue(Execution.parse(options["adapter_options"]["execution"]).profile)
                self.assertEqual(
                    Execution.parse(options["adapter_options"]["execution"]).bundle_reads,
                    name in ("bundled", "integrated"),
                )
                self.assertEqual(
                    Execution.parse(options["adapter_options"]["execution"]).native_actuation,
                    name in ("actuation", "fused", "integrated"),
                )
                execution = options["adapter_options"]["execution"]
                self.assertEqual(execution.get("fused_osc", False), name in ("fused", "integrated"))
                validate_cache_options(options)
                if "transition_cache_bytes" in options:
                    self.assertEqual(options["transition_cache_bytes"], 16 << 20)
                self.assertEqual(
                    options.get("transition_options", {}).get("share_views", False),
                    name in ("projected", "integrated"),
                )
        self.assertNotIn("transition_cache_bytes", jobs["physics"]["options"])
        self.assertNotIn("execution", job_templates()["reference"]["options"]["adapter_options"])
        sample = dict(seconds=3, episodes=3, group_seconds=[3], totals={"executed_controls": 4})
        report = summarize({"reference": [sample], "physics": [dict(sample, seconds=1), sample]})
        self.assertEqual(report["physics"]["throughput_ratio"], 1.5)
        sample["transport"] = dict(calls=2, bundled_reads=3)
        report = summarize({"reference": [sample, sample]})
        self.assertEqual(report["reference"]["transport"], dict(calls=4, bundled_reads=6))

    def test_bad_combinations_fail_closed(self):
        for options in (
            dict(reset_cache_images=True),
            dict(reset_cache_bytes=False),
            dict(transition_options={"images": True}),
            dict(transition_cache_bytes=-1),
            dict(transition_cache_bytes=1, transition_options={"images": 1}),
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                validate_cache_options(options)
        for opts in (
            {"backend": "wrong"},
            {"unknown": False},
            {"profile": 1},
            {"engine_timers": True},
            {"direct_controller": True},
            {"backend": "lean", "disable_sensors": True},
            {"backend": "native", "native_actuation": True},
            {"backend": "lean", "native_actuation": True, "direct_controller": True},
            {"backend": "reference", "fused_osc": True},
            {"backend": "lean", "fused_osc": True, "direct_controller": True},
            {"backend": "native", "fused_osc": True, "compact_kinematics": True},
            {
                "backend": "native_osc",
                "fused_osc": True,
                "direct_controller": True,
                "compact_kinematics": True,
                "allow_numerical_changes": True,
            },
            {"backend": "lean", "direct_controller": True, "coalesce_forward": True},
            {"backend": "native_osc", "direct_controller": True},
            {"backend": "native", "split_step": True},
            {"backend": "native", "rigid_pipeline": True},
        ):
            with self.subTest(opts=opts), self.assertRaises(ValueError):
                Execution.parse(opts)
        for opts in (
            dict(terminal=1),
            dict(images="no"),
            dict(segment_controls=True),
            dict(segment_controls=-1),
            dict(share_views=True),
            dict(share_views=1, images=True),
            dict(extra=2),
        ):
            with self.assertRaises(ValueError):
                TransitionOptions.parse(opts)
        self.assertEqual(Execution(profile=True, lazy_render=True).physics_contract(), {})
        self.assertNotEqual(Execution(backend="lean").physics_contract(), {})


class ReplayTests(unittest.TestCase):
    def test_midpoint_probe_does_not_require_a_grasp_or_skip_early_termination(self):
        class Probe:
            def reset(self, seed, options):
                self.position = seed
                self.steps = 0
                return {"terminated": False}

            def step(self, controls):
                for (delta,) in controls:
                    self.position += delta
                    self.steps += 1
                    if self.position >= 10:
                        break
                done = self.position >= 10
                return {"step": self.steps, "success": done, "terminated": done}

            def snapshot(self):
                return {"physical": {"gripper_contacts": 0, "position": self.position}}

        with patch("recipes.libero.dynamics_bench.load_demo", return_value=([0], [[1], [1], [8], [3]])):
            data = probe_data(".", "libero_goal/test", 0)
        self.assertEqual(len(data[1]), 2)
        row = run_case(Probe(), 0, data, 2, grasp=False)
        self.assertIn("midpoint", row)
        self.assertNotIn("grasp", row)
        self.assertEqual(row["controls"], 3)
        self.assertTrue(row["success"])
        with self.assertRaisesRegex(ValueError, "gripper contact"):
            run_case(Probe(), 0, data, 2, grasp=True)
        with self.assertRaisesRegex(ValueError, "before its comparison"):
            run_case(Probe(), 9, data, 2, grasp=False)
