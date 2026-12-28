"""Exercise the public API without booting a model server."""

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
from types import SimpleNamespace
import sys
import tempfile
import unittest
from unittest.mock import patch

from roboareal import RoboAReaL
from roboareal.blackbox import AgentLaunchSpec
from roboareal.cli import job_args, job_plan, load_job
from roboareal.resource_plane import ResourceGateway
from roboareal.rollout.command import CommandAgent
from roboareal.rollout.external import Endpoints, Episode, ExternalRollouts


def grade(episode, result):
    answer = json.loads(Path(result.stdout_path).read_text())
    return float(answer["task"] == episode.task and answer["sid"] == episode.session_id)


def held_out(seeds):
    return [{"seed": i} for i in seeds]


def simulator(index, gpu):
    return index, gpu


class ClientTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.config = {
            "model": str(self.root),
            "output": str(self.root / "future run"),
            "actor_gpus": [2],
            "inference_gpus": [3],
            "render_gpus": [3],
        }
        self.command = [
            sys.executable,
            "-c",
            """
import json, os
from pathlib import Path
assert 'RANK' not in os.environ and 'MASTER_ADDR' not in os.environ
ctx = json.loads(Path(os.environ["ROBOAREAL_AGENT_CONTEXT"]).read_text())
assert ctx["model_name"] == os.environ["ROBOAREAL_MODEL_NAME"] == "p-v2"
assert os.environ["OPENAI_API_KEY"] == "test-" + ctx["session_id"]
assert os.environ["OPENAI_BASE_URL"] == ctx["model_url"]
Path("same-name").write_text(str(ctx["task"]["seed"]))
print(json.dumps(dict(task=ctx["task"], sid=ctx["session_id"])))
""",
        ]
        self.options = dict(command=self.command, tasks=[{"seed": 0}], reward=f"{__name__}:grade")

    def test_invalid_options_explain_which_setting_to_fix(self):
        for training, hint in (
            ({"steps": 3, "max_groups": 2}, "max_groups"),
            ({"group_size": 1}, "group_size"),
            ({"port": 0}, "ports"),
            ({"max_model_len": "bad"}, "max-model-len"),
            ({"unknown": 1}, "unknown"),
        ):
            with self.subTest(training=training), self.assertRaisesRegex(ValueError, hint):
                RoboAReaL(dict(self.config, agent=self.options, training=training)).plan()

    def test_sdk_cli_same_plan_and_immutable_launch(self):
        tasks = [{"seed": 0}]
        sdk = RoboAReaL(self.config, agent=self.command, tasks=tasks, reward=grade)
        tasks[0]["seed"] = 91
        plan, _ = job_plan(dict(self.config, agent=self.options))
        self.assertEqual(plan, sdk.plan())
        self.assertFalse(sdk.output.exists())
        seen = []

        def launch(argv, *, check):
            self.assertTrue(check)
            self.assertIn("--resume", argv)
            raw = Path(argv[argv.index("--config") + 1])
            self.assertEqual(job_plan(load_job(raw))[0], plan)
            seen.append(raw)

        with patch("subprocess.run", side_effect=launch):
            self.assertEqual(sdk.train(resume=True, max_restarts=1), sdk.output)
        self.assertFalse(seen[0].exists())

    def test_independent_sessions_and_process_environment(self):
        adapter = CommandAgent(SimpleNamespace(episode_timeout=15), self.options)
        runner = SimpleNamespace(adapter=adapter, args=SimpleNamespace(episode_timeout=15))

        def one(index):
            path = self.root / str(index)
            path.mkdir()
            gateway = ResourceGateway(path / "gateway")
            try:
                sid = f"session-{index}"
                ep = Episode(path, sid, {"seed": index}, gateway)
                endpoints = Endpoints(
                    "http://127.0.0.1:1/v1", "p-v2", "http://127.0.0.1:2", "test-" + sid, "unused"
                )
                result, level = ExternalRollouts._run(runner, ep, endpoints)
                self.assertEqual(level, 0)
                self.assertNotIn(endpoints.client_key, Path(result.context_path).read_text())
                self.assertEqual((path / "same-name").read_text(), str(index))
                return adapter.reward(ep, result)
            finally:
                gateway.close()

        with patch.dict(os.environ, RANK="1", MASTER_ADDR="localhost"), ThreadPoolExecutor(2) as pool:
            self.assertEqual(list(pool.map(one, range(2))), [1.0, 1.0])

    def test_configuration_rejects_ambiguous_projects(self):
        for bad in (
            dict(command="echo test"),
            dict(command=["test", ""]),
            dict(tasks=[]),
            dict(reward="__main__:fn"),
            dict(missing=True),
            dict(environment="x:fn", tasks=[{}]),
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                job_args(dict(self.config, agent={**self.options, **bad}))
        with self.assertRaises(ValueError):
            job_args(dict(self.config, agent=self.options, rollout="x:y"))
        with self.assertRaises(ValueError):
            RoboAReaL(self.config, agent=self.command, tasks=[{}], reward=lambda: 1)
        with self.assertRaises(ValueError):
            AgentLaunchSpec("a", ["x"], timeout_s=float("nan")).validate()

    def test_evaluation_and_project_environment_hooks(self):
        options = dict(
            self.options, environment=f"{__name__}:simulator", evaluation_tasks=f"{__name__}:held_out"
        )
        adapter = CommandAgent(SimpleNamespace(episode_timeout=15), options)
        self.assertEqual(adapter.environment(3, 1), (3, 1))
        self.assertEqual(adapter.evaluation_tasks([1]), [{"seed": 1}])
        with self.assertRaisesRegex(ValueError, "training task"):
            adapter.evaluation_tasks([0])
        adapter.task(0)["seed"] = -1
        self.assertEqual(adapter.task(0), {"seed": 0})
