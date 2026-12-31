"""RoboTwin 2.0 evaluation tasks. Run in a dedicated worker process."""

from importlib import import_module
from pathlib import Path

from .robot import Robot, jpeg


def task_config(profile):
    import yaml

    def read(path):
        return yaml.safe_load(Path(path).read_text(encoding="utf-8"))

    config = read(f"task_config/{profile}.yml")
    robots = read("task_config/_embodiment_config.yml")
    arms = config["embodiment"]
    if len(arms) == 1:
        left = right = arms[0]
    else:
        left, right, config["embodiment_dis"] = arms
    for side, arm in (("left", left), ("right", right)):
        folder = robots[arm]["file_path"]
        config[f"{side}_robot_file"] = folder
        config[f"{side}_embodiment_config"] = read(Path(folder) / "config.yml")
    config.update(
        dual_arm_embodied=len(arms) == 1,
        task_config=profile,
        eval_mode=True,
        render_freq=0,
        eval_video_log=False,
        save_data=False,
        collect_data=False,
    )
    config["data_type"].update(rgb=True, qpos=True)
    return config


class RoboTwin(Robot):
    def __init__(self, slot, gpu):
        self.task = None

    def reset(self, seed, options):
        self.close()
        name = options["task"]
        profile = options.get("profile", "demo_clean")
        if not name.isidentifier() or name.startswith("_") or not profile.isidentifier():
            raise ValueError("Expected a RoboTwin task and profile name")
        config = task_config(profile)
        self.cameras = options.get("cameras", ["head_camera"])
        if not isinstance(self.cameras, list) or set(self.cameras) - {
            "head_camera",
            "left_camera",
            "right_camera",
        }:
            raise ValueError("Expected a list of RoboTwin camera names")
        config["camera"].update(
            collect_head_camera="head_camera" in self.cameras,
            collect_wrist_camera=any(c in self.cameras for c in ("left_camera", "right_camera")),
        )
        self.task = getattr(import_module(f"envs.{name}"), name)()
        self.task.setup_demo(now_ep_num=0, seed=seed, is_test=True, task_name=name, **config)
        obs = self._observation()
        return self.start(len(obs["qpos"]), **obs)

    def _observation(self):
        if self.cameras:
            obs = self.task.get_obs()
            qpos = obs["joint_action"]["vector"].tolist()
            images = {name: jpeg(obs["observation"][name]["rgb"]) for name in self.cameras}
        else:
            robot = self.task.robot
            qpos = [float(v) for v in (*robot.get_left_arm_jointState(), *robot.get_right_arm_jointState())]
            images = {}
        return dict(qpos=qpos, images=images, success=bool(self.task.eval_success))

    def step(self, action):
        import numpy as np

        for row in self.actions(action):
            self.task.take_action(np.asarray(row, dtype=np.float32), action_type="qpos")
            self.steps = self.task.take_action_cnt
            success = bool(self.task.eval_success)
            timeout = self.steps >= self.task.step_lim and not success
            if success or timeout:
                break
        return self.record(float(success), success, timeout, **self._observation())

    def close(self):
        if self.task is not None:
            self.task.close_env()
            self.task = None
