"""Run one ManiSkill worker subprocess per EnvironmentProxy session."""

from pathlib import Path
import math

from roboareal.backends.worker import WorkerClient, worker_command
from roboareal.capabilities import CapabilityOffer
from roboareal.states import digest


class ManiSkillWorkerAdapter:
    capabilities = CapabilityOffer(level=1, features=frozenset({"snapshot", "restore"}))

    def __init__(
        self,
        *,
        python,
        root,
        gpu,
        task="PushCube-v1",
        physics="cpu",
        timeout=180.0,
        log_path=None,
        headless=False,
        defer_render=False,
        visual_cache=None,
        fresh_scene=False,
        verified_replay=False,
        binary=False,
        pose=False,
        rgb_dir=None,
        slot=None,
    ):
        self.python = str(python)
        self.root = str(Path(root).resolve())
        self.gpu = str(gpu)
        self.task = task
        self.timeout = timeout
        self.headless = headless
        self.pose = pose
        self.defer_render = defer_render
        self.log_path = Path(log_path) if log_path else Path("/tmp/roboareal-maniskill-adapter.log")
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        arguments = (["--cpu"] if physics == "cpu" else []) + (["--headless"] if headless else [])
        self.visual_cache = visual_cache
        self._view_key = None
        if visual_cache and visual_cache.budget and not headless and physics == "cpu":
            arguments.append("--view-keys")
        if binary:
            arguments.append("--binary")
        if pose:
            if headless:
                raise ValueError("Pose mode requires the native RGB camera")
            arguments.append("--pose")
        if rgb_dir is not None:
            if not pose or type(slot) is not int or slot < 0:
                raise ValueError("Shared RGB requires pose mode and a nonnegative slot")
            arguments.extend(["--rgb-dir", str(rgb_dir), "--slot", str(slot)])
        if fresh_scene:
            arguments.append("--fresh-scene")
        if verified_replay:
            if physics != "cpu":
                raise ValueError("Verified control replay requires CPU physics")
            arguments.append("--verified-replay")
            self.capabilities = CapabilityOffer(
                level=2,
                features=frozenset(
                    {"snapshot", "restore", "fork", "migrate", "rng", "pending_ops", "controller_state"}
                ),
                metadata={"strategy": "verified_replay"},
            )
        command = worker_command(
            self.python, self.root, "recipes.rua.worker", gpu=self.gpu, arguments=arguments
        )
        self.client = WorkerClient(command, self.log_path, timeout, binary=binary)
        self._call = self.client.exchange
        self.contract = None
        self.terminal = False
        self.success = False
        self.reward = 0.0
        self.steps = 0
        self._camera = self._native = None
        self._observed = False
        self.fixture = None

    def _observation(self, response=None, **extra):
        if response is not None:
            # Even identical TCP poses can hide different object poses.
            self._camera = self._native = None
            self._view_key = response.get("view_key")
        if self.headless:
            view = self._call({"op": "observe_state"})
        elif response is not None and self.defer_render:
            view = response
        else:
            if self._camera is None:

                def render():
                    return self._call({"op": "render", "view": "agent"})

                if self._view_key is None or not self.visual_cache:
                    self._camera = render()
                else:
                    self._camera, _ = self.visual_cache.get_sync(
                        self._view_key, render, lambda obs: len(obs["image"]) + 128, timeout=self.timeout
                    )
            view = self._camera
        result = dict(
            tcp=list(view["tcp"]),
            task=self.task,
            step=self.steps,
            fixture=self.fixture,
            success=self.success,
            terminated=self.terminal,
            **extra,
        )
        if "image" in view:
            result["image"] = view["image"]
        self._observed = True
        return result

    def native_observation(self):
        if not self.pose or not self._observed:
            raise ValueError("Render the pose-mode environment before requesting a VLA observation")
        if self._native is None:
            frame = self._call({"op": "render", "view": "native"})
            self._native = {
                k: frame[k] for k in ("base", "rgb_slot", "rgb_hash", "qpos", "task") if k in frame
            }
        return self._native.copy()

    def reset(self, seed, options=None):
        self.task = (options or {}).get("task", self.task)
        response = self._call({"op": "reset", "task": self.task, "seed": int(seed)})
        self.contract = response["contract"]
        self.fixture = response["fixture"]
        self.terminal = False
        self.success = False
        self.reward = 0.0
        self.steps = 0
        return self._observation(response, seed=int(seed))

    def observe(self):
        return self._observation()

    def step(self, action):
        if self.terminal:
            raise RuntimeError("No action allowed after termination")
        if isinstance(action, dict) and "target" in action:
            target = list(action["target"])
            speed, steps = action.get("speed", 0.85), action.get("steps", 10)
            if (
                len(target) != 3
                or not all(math.isfinite(x) for x in target)
                or not 0 < speed <= 1
                or type(steps) is not int
                or not 1 <= steps <= 40
            ):
                raise ValueError("Expected finite xyz, 0 < speed <= 1 and 1..40 steps")
            response = self._call({"op": "execute", "target": target, "speed": speed, "steps": steps})
        elif self.pose and isinstance(action, dict) and action.get("op") == "chunk":
            actions = action.get("actions", ())
            if len(actions) != 10 or any(
                len(row) != 7 or not all(map(math.isfinite, row)) for row in actions
            ):
                raise ValueError("Expected ten finite 7-D pose actions")
            response = self._call({"op": "chunk", "actions": actions})
        else:
            raise ValueError("ManiSkill adapter expects {'target': [x,y,z], 'speed': ..., 'steps': ...}")
        self.success = bool(response.get("success"))
        self.terminal = bool(response.get("terminal"))
        self.reward = float(response.get("reward", self.reward))
        self.steps = int(response.get("elapsed", self.steps + int(action.get("steps", 0))))
        return self._observation(
            response, last_reward=response.get("last_reward", 0.0), action_count=response.get("count")
        )

    def snapshot(self):
        response = self._call({"op": "snapshot"})
        return {
            "physical": response["physical"],
            "contract": response["contract"],
            "fixture": self.fixture,
            "success": self.success,
        }

    def restore(self, state):
        contract = state["contract"]
        physical = state["physical"]
        # Rebuild a complete StateStore frame just like the existing runtime.
        frame = dict(
            schema=1,
            contract=contract,
            node="restore",
            physical=physical,
            context=[],
            tools={},
            rng={},
            parent=None,
        )
        key = digest(frame)
        response = self._call({"op": "restore", "state": frame, "key": key})
        self.contract = response["contract"]
        self.task = contract["task"]
        self.fixture = state.get("fixture")
        self.terminal = bool(physical.get("terminal"))
        self.success = bool(state.get("success", physical.get("success", False)))
        self.reward = float(physical.get("reward", 0.0))
        self.steps = int(physical.get("elapsed", 0))
        self._camera = self._native = None
        self._observed = False
        self._view_key = response.get("view_key")
        return response

    def close(self):
        self.client.close()
