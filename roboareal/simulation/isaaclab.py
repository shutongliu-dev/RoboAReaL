"""Single-world Isaac Lab worker for continuous Gymnasium tasks."""

from importlib import import_module
import os

from .robot import Robot, jpeg


def policy_observation(policy):
    # Never expose the critic's privileged state or put pixel arrays in tool text.
    values = policy if isinstance(policy, dict) else {"policy": policy}
    state, images = {}, {}
    for name, batch in values.items():
        value = batch[0].detach().cpu().numpy()
        if value.ndim == 3:
            if value.shape[-1] not in (3, 4) or value.dtype.name != "uint8":
                raise ValueError("Expose camera observations as HWC uint8 RGB or RGBA")
            images[name] = jpeg(value[:, :, :3])
        else:
            state[name] = value.tolist()
    return dict(policy=state if isinstance(policy, dict) else state.get("policy"), images=images)


class IsaacLab(Robot):
    def __init__(self, slot, gpu):
        self.launcher = self.env = None

    def _open(self, task, cameras, seed):
        # Kit must start before importing Gym tasks or any Omniverse modules.
        from isaaclab.app import AppLauncher

        self.launcher = AppLauncher(
            headless=True,
            device="cuda:0",
            enable_cameras=cameras,
            experience=os.environ.get("ISAACLAB_EXPERIENCE", ""),
        )
        import gymnasium as gym
        import isaaclab_tasks  # noqa: F401
        from isaaclab_tasks.utils import parse_env_cfg

        module, _, name = task.rpartition(":")
        if module:
            import_module(module)
        cfg = parse_env_cfg(name, device="cuda:0", num_envs=1)
        cfg.seed = seed
        self.env = gym.make(name, cfg=cfg).unwrapped
        space = self.env.single_action_space
        if not isinstance(space, gym.spaces.Box) or len(space.shape) != 1:
            raise ValueError("Isaac Lab requires a flat continuous action space")
        self.spec = task, cameras

    def reset(self, seed, options):
        spec = options["task"], options.get("enable_cameras", False)
        if self.env is None:
            self._open(*spec, seed)
        elif spec != self.spec:
            raise ValueError("Use one Isaac Lab task and camera configuration per worker")
        obs, _ = self.env.reset(seed=seed)
        return self.start(self.env.single_action_space.shape[0], **policy_observation(obs["policy"]))

    def step(self, action):
        import torch

        rows = self.actions(action)
        actions = torch.tensor(rows, device=self.env.device, dtype=torch.float32)
        reward = 0.0
        for row in actions:
            obs, value, terminated, truncated, _ = self.env.step(row.unsqueeze(0))
            self.steps += 1
            reward += value.item()
            if terminated.item() or truncated.item():
                # Isaac Lab already reset the scene. Its observation is from the next episode.
                return self.record(reward, terminated.item(), truncated.item())
        return self.record(reward, False, False, **policy_observation(obs["policy"]))

    def close(self):
        try:
            if self.env is not None:
                self.env.close()
        finally:
            if self.launcher is not None:
                self.launcher.app.close()
