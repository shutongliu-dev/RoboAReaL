"""Exercise the command-agent tools without installing either simulator SDK."""

from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from roboareal.resource_plane import ResourceGateway
from roboareal.rollout.external import Episode
from roboareal.simulation import robot
from roboareal.simulation.isaaclab import IsaacLab
from roboareal.simulation.robotwin import RoboTwin


class RobotWorkers(unittest.TestCase):
    def connect(self, env, **task):
        gw = ResourceGateway()
        self.addCleanup(gw.close)
        gw.open_agent_session("agent", session_id="job")
        gw.environments.register("env", lambda: env)
        sid, obs = gw.open_environment("env", "agent", seed=7, options=task, parent_agent="job")
        self.episode = Episode(Path("."), "job", task, gw, sid, obs)
        robot.setup(self.episode)
        return obs

    def call(self, name, **args):
        return self.episode.gateway.call_tool(name, args, session_id="job")

    def test_isaac_time_limit_excludes_autoreset_and_stops_chunk(self):
        lab = IsaacLab(0, 2)
        lab.spec = ("Test-v0", False)
        lab.env = env = Mock(device="cpu")
        env.single_action_space.shape = (1,)
        env.reset.return_value = (dict(policy="start", critic="private"), {})

        def transition(value, timeout, policy):
            return (dict(policy=policy), *(Mock(item=lambda x=x: x) for x in (value, False, timeout)), {})

        env.step.side_effect = [transition(-1.5, False, "next"), transition(2.0, True, "new episode")]
        torch = Mock(tensor=lambda rows, **kw: [Mock() for _ in rows])
        with (
            patch.dict("sys.modules", torch=torch),
            patch(
                "roboareal.simulation.isaaclab.policy_observation", side_effect=lambda obs: dict(policy=obs)
            ),
        ):
            obs = self.connect(lab, task="Test-v0")
            env.reset.assert_called_once_with(seed=7)
            self.assertNotIn("critic", obs)
            self.assertEqual(self.call("step_robot", actions=[[0]])["policy"], "next")
            end = self.call("step_robot", actions=[[1], [2]])
            self.assertNotIn("policy", end)
            self.assertTrue(end["truncated"])
            self.assertFalse(end["terminated"])
            self.assertEqual(end["steps"], 2)
            self.assertEqual(robot.reward(self.episode, None), 0.5)
            self.assertIsNotNone(self.episode.terminal_ns)
            events = self.episode.gateway.trajectory("job")["events"]
            self.assertEqual(
                [e["terminal"] for e in events if e["kind"] == "environment.step"], [False, True]
            )

    def twin(self, cameras, success=False):
        env = RoboTwin(0, 0)
        task = Mock(eval_success=False, take_action_cnt=0, step_lim=2)
        task.robot.get_left_arm_jointState.return_value = [0]
        task.robot.get_right_arm_jointState.return_value = [1]
        task.get_obs.return_value = dict(
            joint_action=dict(vector=Mock(tolist=lambda: [0, 1])),
            observation=dict(head_camera=dict(rgb="pixels")),
        )

        def act(row, action_type):
            self.assertEqual(action_type, "qpos")
            task.take_action_cnt += 1
            task.eval_success = success

        task.take_action.side_effect = act
        module = SimpleNamespace(pick=lambda: task)
        numpy = Mock(asarray=lambda row, dtype: row)
        self.enterContext(patch.dict("sys.modules", numpy=numpy))
        self.enterContext(patch("roboareal.simulation.robotwin.jpeg", return_value="jpeg"))
        with (
            patch("roboareal.simulation.robotwin.import_module", return_value=module),
            patch("roboareal.simulation.robotwin.task_config", return_value={"camera": {}}),
        ):
            self.connect(env, task="pick", cameras=cameras)
        self.assertEqual(task.setup_demo.call_args.kwargs["seed"], 7)
        return task

    def test_twin_success_stops_at_first_action_and_caches_image(self):
        task = self.twin(["head_camera"], success=True)
        for _ in range(2):
            self.assertEqual(self.call("observe_robot")["images"], {"head_camera": "jpeg"})
        task.get_obs.assert_called_once()
        end = self.call("step_robot", actions=[[0, 1]] * 3)
        self.assertTrue(end["terminated"])
        self.assertFalse(end["truncated"])
        self.assertEqual(robot.reward(self.episode, None), 1)
        with self.assertRaises(ValueError):
            self.call("step_robot", actions=[[1, 0]])
        task.take_action.assert_called_once()
        self.assertEqual(task.get_obs.call_count, 2)

    def test_twin_timeout_without_cameras(self):
        task = self.twin([])
        end = self.call("step_robot", actions=[[0, 1]] * 3)
        self.assertTrue(end["truncated"])
        self.assertFalse(end["success"])
        self.assertEqual(end["steps"], 2)
        self.assertEqual(end["episode_return"], 0)
        task.get_obs.assert_not_called()

    def test_reject_whole_chunk_before_moving(self):
        task = self.twin([])
        for rows in ([], [[1, 2], [1]], [[0, float("nan")]], [[0, 1]] * 33):
            with self.assertRaises(ValueError):
                self.call("step_robot", actions=rows)
        task.take_action.assert_not_called()
