"""ManiSkill simulator worker. The trainer and CUDA model stay in another process."""

import argparse
import base64
import io
import json
import os
import socket
import sys


ACTIONS = {
    "forward": (1, 0, 0, -1),
    "backward": (-1, 0, 0, -1),
    "left": (0, 1, 0, -1),
    "right": (0, -1, 0, -1),
    "up": (0, 0, 1, -1),
    "down": (0, 0, -1, -1),
    "hold": (0, 0, 0, -1),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    wire = os.fdopen(os.dup(sys.stdout.fileno()), "w", buffering=1)
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())

    import gymnasium as gym
    import mani_skill.envs  # noqa: F401 – registers the simulator tasks.
    import numpy as np
    from PIL import Image

    env = gym.make(
        "PushCube-v1",
        obs_mode="rgb",
        control_mode="pd_ee_delta_pos",
        sim_backend="cpu",
        sensor_configs={"width": 256, "height": 256},
    )

    def observation(obs):
        image = obs["sensor_data"]["base_camera"]["rgb"][0].cpu().numpy()
        buffer = io.BytesIO()
        Image.fromarray(image).save(buffer, format="JPEG", quality=90)
        return {"image": base64.b64encode(buffer.getvalue()).decode(), "host": socket.gethostname()}

    try:
        obs, info = env.reset(seed=args.seed)
        terminal, success, reward = False, False, 0.0
        for line in sys.stdin:
            request = json.loads(line)
            if request["action"] == "observe":
                wire.write(
                    json.dumps({**observation(obs), "success": success, "terminated": terminal}) + "\n"
                )
                continue
            action = ACTIONS[request["action"]]
            if terminal:
                raise RuntimeError("The episode is finished")
            for _ in range(2):
                obs, score, terminated, truncated, info = env.step(np.asarray(action, dtype=np.float32))
                success = bool(info["success"].item())
                terminal = success or bool(terminated.item()) or bool(truncated.item())
                reward += float(score.item())
                if terminal:
                    break
            wire.write(
                json.dumps({**observation(obs), "reward": reward, "terminated": terminal, "success": success})
                + "\n"
            )
    finally:
        env.close()
        wire.close()


if __name__ == "__main__":
    main()
