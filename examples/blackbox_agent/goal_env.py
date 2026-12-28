"""A tiny deterministic 2-D goal-reaching resource used only for transport tests.

It lets an external agent loop be tested over HTTP/MCP without needing a GPU
simulator; it is not a robot simulator and is not used by core runtime code.
"""

import math
import random

from roboareal.capabilities import CapabilityOffer


class Goal2DAdapter:
    capabilities = CapabilityOffer(
        level=2,
        features=frozenset(
            {"snapshot", "restore", "fork", "migrate", "tool_state", "controller_state", "rng", "pending_ops"}
        ),
    )
    contract = {"env": "goal2d", "version": 1}

    def __init__(self, *, seed=17, goal=(0.35, 0.25), tolerance=0.025):
        self.rng = random.Random(seed)
        self.goal = tuple(goal)
        self.tolerance = tolerance
        self.position = (0.0, 0.0)
        self.steps = 0
        self.terminal = False
        self.success = False
        self.reward = 0.0

    def reset(self, seed, options=None):
        self.goal = tuple((options or {}).get("goal", self.goal))
        self.position = (0.0, 0.0)
        self.steps = 0
        self.terminal = False
        self.success = False
        self.reward = 0.0
        return self.observe()

    def _distance(self):
        return math.dist(self.position, self.goal)

    def observe(self):
        return {
            "tcp": [self.position[0], self.position[1], 0.0],
            "fixture": [self.goal[0], self.goal[1], 0.0],
            "goal": list(self.goal),
            "distance": self._distance(),
            "step": self.steps,
            "success": self.success,
            "terminated": self.terminal,
        }

    def step(self, action):
        if self.terminal:
            raise RuntimeError("No action after termination")
        target = action.get("target") or self.goal
        if len(target) < 2 or any(not isinstance(x, (int, float)) for x in target[:2]):
            raise ValueError("target must be [x,y,z]")
        # Bounded per-command motion, mirroring a robot's velocity/step budget.
        dx, dy = target[0] - self.position[0], target[1] - self.position[1]
        limit = 0.12
        norm = math.hypot(dx, dy)
        if norm > limit:
            dx, dy = dx * limit / norm, dy * limit / norm
        self.position = (self.position[0] + dx, self.position[1] + dy)
        self.steps += int(action.get("steps", 1))
        self.reward = 1.0 if self._distance() <= self.tolerance else 0.0
        self.success = self.reward > 0
        self.terminal = self.success
        result = self.observe()
        result["reward"] = self.reward
        result["last_reward"] = self.reward
        return result

    def snapshot(self):
        return {
            "physical": {
                "position": list(self.position),
                "goal": list(self.goal),
                "steps": self.steps,
                "terminal": self.terminal,
                "success": self.success,
                "reward": self.reward,
            },
            "contract": dict(self.contract),
        }

    def restore(self, state):
        physical = state["physical"]
        self.position = tuple(physical["position"])
        self.goal = tuple(physical["goal"])
        self.steps = int(physical["steps"])
        self.terminal = bool(physical["terminal"])
        self.success = bool(physical["success"])
        self.reward = float(physical["reward"])
        return {"verified": True, "max_abs": 0.0}

    def close(self):
        pass
