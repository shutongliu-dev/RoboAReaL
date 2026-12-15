"""Synchronous EnvironmentProxy adapter for the existing ManiSkill worker.

It reuses recipes.rua.worker's snapshot/restore/execute protocol and owns one
isolated subprocess per session. It is a simulator adapter, not an agent: no
prompts, policies or task-specific reward logic live here.
"""
from pathlib import Path
import math

from roboareal.backends.worker import WorkerClient, worker_command
from roboareal.capabilities import CapabilityOffer
from roboareal.states import digest


class ManiSkillWorkerAdapter:
    capabilities = CapabilityOffer(level=1, features=frozenset({"snapshot", "restore"}))

    def __init__(self, *, python, root, gpu, task="PushCube-v1", physics="cpu",
                 timeout=180.0, log_path=None, headless=False, fresh_scene=False, verified_replay=False, binary=False):
        self.python = str(python)
        self.root = str(Path(root).resolve())
        self.gpu = str(gpu)
        self.task = task
        self.timeout = timeout
        self.headless = headless
        self.log_path = Path(log_path) if log_path else Path("/tmp/roboareal-maniskill-adapter.log")
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        arguments = (["--cpu"] if physics == "cpu" else []) + (["--headless"] if headless else [])
        if binary:
            arguments.append("--binary")
        if fresh_scene:
            arguments.append("--fresh-scene")
        if verified_replay:
            if physics != "cpu":
                raise ValueError("Verified control replay requires CPU physics")
            arguments.append("--verified-replay")
            self.capabilities = CapabilityOffer(level=2, features=frozenset({
                "snapshot", "restore", "fork", "migrate", "rng", "pending_ops", "controller_state"}),
                metadata={"strategy": "verified_replay"})
        command = worker_command(self.python, self.root, "recipes.rua.worker", gpu=self.gpu,
                                 arguments=arguments)
        self.client = WorkerClient(command, self.log_path, timeout, binary=binary)
        self._call = self.client.exchange
        self.contract = None
        self.terminal = False
        self.success = False
        self.reward = 0.0
        self.steps = 0
        self._last_obs = None
        self.fixture = None

    def _render(self, extra=None):
        r = self._call({"op": "observe_state"}) if self.headless else self._call({"op": "render"})
        result = {"tcp": r["tcp"], "task": self.task, "step": self.steps, "fixture": self.fixture,
                  "success": self.success, "terminated": self.terminal}
        if not self.headless:
            result["image"] = r["image"]
        if extra:
            result.update(extra)
        self._last_obs = result
        return result

    def reset(self, seed, options=None):
        self.task = (options or {}).get("task", self.task)
        response = self._call({"op": "reset", "task": self.task, "seed": int(seed)})
        self.contract = response["contract"]
        self.fixture = response["fixture"]
        self.terminal = False
        self.success = False
        self.reward = 0.0
        self.steps = 0
        return self._render({"fixture": response.get("fixture"), "seed": int(seed)})

    def observe(self):
        return self._render()

    def step(self, action):
        if self.terminal:
            raise RuntimeError("No action allowed after termination")
        if isinstance(action, dict) and "target" in action:
            target = list(action["target"])
            speed, steps = action.get("speed", 0.85), action.get("steps", 10)
            if (len(target) != 3 or not all(math.isfinite(x) for x in target)
                    or not 0 < speed <= 1 or type(steps) is not int or not 1 <= steps <= 40):
                raise ValueError("Expected finite xyz, 0 < speed <= 1 and 1..40 steps")
            response = self._call({"op": "execute", "target": target, "speed": speed, "steps": steps})
        else:
            raise ValueError("ManiSkill adapter expects {'target': [x,y,z], 'speed': ..., 'steps': ...}")
        self.success = bool(response.get("success"))
        self.terminal = bool(response.get("terminal"))
        self.reward = float(response.get("reward", self.reward))
        self.steps = int(response.get("elapsed", self.steps + int(action.get("steps", 0))))
        return self._render({"last_reward": response.get("last_reward", 0.0),
                             "action_count": response.get("count")})

    def snapshot(self):
        response = self._call({"op": "snapshot"})
        return {"physical": response["physical"], "contract": response["contract"],
                "fixture": self.fixture, "success": self.success}

    def restore(self, state):
        contract = state["contract"]
        physical = state["physical"]
        # Rebuild a complete StateStore frame just like the existing runtime.
        frame = dict(schema=1, contract=contract, node="restore", physical=physical,
                     context=[], tools={}, rng={}, parent=None)
        key = digest(frame)
        response = self._call({"op": "restore", "state": frame, "key": key})
        self.contract = response["contract"]
        self.task = contract["task"]
        self.fixture = state.get("fixture")
        self.terminal = bool(physical.get("terminal"))
        self.success = bool(state.get("success", physical.get("success", False)))
        self.reward = float(physical.get("reward", 0.0))
        self.steps = int(physical.get("elapsed", 0))
        return response

    def close(self):
        self.client.close()
