"""Continuous-control tools shared by isolated simulator workers."""

import base64
from io import BytesIO
from threading import Lock

from roboareal.simulation.controls import checked_chunk, requested_view


MAX_CONTROLS = 32


def jpeg(rgb):
    from PIL import Image

    buffer = BytesIO()
    Image.fromarray(rgb).save(buffer, format="JPEG", quality=95)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def controls(action, width):
    if requested_view(action) != "full":
        raise ValueError("Only full observations are supported")
    # Both simulators consume float32 vectors, not necessarily normalized actions.
    limits = dict(max_controls=MAX_CONTROLS, control_width=width, control_bound=3.4028234e38)
    return checked_chunk(action, limits)["controls"]


class Robot:
    def start(self, width, **fields):
        self.width = width
        self.steps = 0
        self.total = 0.0
        return self.record(0.0, False, False, **fields)

    def record(self, reward, terminated, truncated, **fields):
        self.total += reward
        self.result = dict(
            action_dim=self.width,
            steps=self.steps,
            reward=reward,
            episode_return=self.total,
            terminated=terminated,
            truncated=truncated,
            **fields,
        )
        return self.result

    def observe(self):
        return self.result

    def actions(self, action):
        if self.result["terminated"] or self.result["truncated"]:
            raise ValueError("Reset the finished episode before stepping")
        return controls(action, self.width)


def setup(episode):
    lock = Lock()
    width = episode.observation["action_dim"]

    def observe(args, *, context):
        with lock:
            return episode.observation

    def step(args, *, context):
        with lock:
            rows = controls(args["actions"], width)
            result = episode.step(rows)
            if result["terminated"] or result["truncated"]:
                episode.finish()
            return result

    register = episode.gateway.tools.register_local
    register(
        "observe_robot",
        observe,
        kind="environment",
        resources={"env": 1},
        description="Read the latest robot observation without advancing time.",
    )
    vector = dict(type="array", items={"type": "number"}, minItems=width, maxItems=width)
    register(
        "step_robot",
        step,
        kind="environment",
        resources={"env": 1},
        description=f"Apply a sequence of {width}-component actions, stopping at episode end.",
        input_schema=dict(
            type="object",
            required=["actions"],
            properties=dict(actions=dict(type="array", items=vector, minItems=1, maxItems=MAX_CONTROLS)),
        ),
    )


def reward(episode, process):
    return episode.observation["episode_return"]
