"""Two independent agent runtimes driving a real, shared ManiSkill tool contract."""

import json
import os
from pathlib import Path
import sys
from threading import Lock
from types import SimpleNamespace

from recipes.rua.env_adapter import ManiSkillWorkerAdapter
from recipes.rua.harness import parse_program
from .clients import launch_spec

ROOT = Path(__file__).resolve().parents[2]
SYSTEM = """You operate a simulated Panda. Use only the provided robot tools.
First call observe_robot to see the camera. Call run_program to move, then use the new
image and receipt to decide your next program. Write one or two calls per program.
lower() puts the gripper at table height. push() slides forward 6 cm. pull() slides
backward 6 cm. Horizontal motion above table height misses the cube. The table is at
3 cm. Move the blue cube about 20 cm to the circular target. Stop and call finish_task
when the simulator reports success or termination. Do not use file or shell tools."""


class Cube:
    """Use a scripted reset fixture. Only observations and receipts cross the agent boundary."""

    def __init__(self, args, options):
        self.args = args
        self.agents = options.get("agents", ["ura"])
        self.seeds = options.get("seeds", [17, 18, 19, 20])
        if not self.agents or not set(self.agents) <= {"ura", "qwen-code"} or not self.seeds:
            raise ValueError("Provide supported agents and nonempty seeds")

    def task(self, group):
        # Keep harness, physical reset and task constant within each GRPO group.
        index, agent = divmod(group, len(self.agents))
        return dict(agent=self.agents[agent], seed=self.seeds[(index // 4) % len(self.seeds)],
                    task=("PushCube-v1", "PullCube-v1")[index % 2],
                    stage=("hover", "contact_ready")[(index // 2) % 2])

    def evaluation_tasks(self, seeds):
        if not seeds or len(set(seeds)) != len(seeds) or set(seeds).intersection(self.seeds):
            raise ValueError("Use unique held-out evaluation seeds outside the training set")
        return [dict(self.task(index), seed=seed) for seed in seeds for index in range(4 * len(self.agents))]

    def environment(self, slot, gpu):
        return ManiSkillWorkerAdapter(
            python=self.args.maniskill_python, root=ROOT, gpu=gpu, timeout=self.args.episode_timeout,
            log_path=self.args.output / "resource-pool" / f"worker-{slot}.log")

    def setup(self, episode):
        anchor = episode.observation["fixture"]
        for stage, dz, steps in (("hover", .125, 11), ("contact_ready", 0., 10)):
            episode.step(dict(target=[*anchor[:2], anchor[2]+dz], speed=.85, steps=steps))
            if episode.observation["terminated"]:
                raise RuntimeError("Unexpected terminal state during reset")
            if episode.task["stage"] == stage:
                break
        episode.metrics.update(motions=0, invalid=0, actions=[], initial_steps=episode.observation["step"])
        lock = Lock()

        def receipt():
            return {k: v for k, v in episode.observation.items()
                    if k in ("image", "tcp", "success", "terminated", "step")}

        def observe(args, context):
            with lock:
                return receipt()

        def run(args, context):
            with lock:
                if episode.terminal_ns is not None:
                    return {"terminated": True, "success": episode.observation["success"]}
                source = args.get("code")
                commands = parse_program(source, {"lower", "push", "pull"}) if isinstance(source, str) else []
                if not commands:
                    episode.metrics["invalid"] += 1
                    return {"error": "Provide one or two lines of lower(), push() or pull()."}
                for command in commands:
                    target = list(episode.observation["tcp"])
                    if command == "lower":
                        target[2] = .03
                        move = dict(target=target, speed=.85, steps=11)
                    else:
                        target[0] += .06 if command == "push" else -.06
                        move = dict(target=target, speed=.52, steps=5)
                    episode.metrics["motions"] += 1
                    episode.metrics["actions"].append(command)
                    if episode.step(move)["terminated"]:
                        episode.finish()
                        break
                return receipt()

        def finish(args, context):
            with lock:
                episode.finish()
                return {"success": episode.observation["success"]}

        for name, fn, description, fields in [
            ("observe_robot", observe, "View the camera, TCP position (meters) and simulator status.", {}),
            ("run_program", run, "Execute one or two lines of lower(), push() or pull(). Return a camera receipt.",
             {"code": {"type": "string"}}),
            ("finish_task", finish, "End the episode. Success is checked by the simulator.", {}),
        ]:
            schema = dict(type="object", properties=fields, required=list(fields), additionalProperties=False)
            episode.gateway.tools.register_local(name, fn, kind="environment", resources={"env": 1},
                                                 description=description, input_schema=schema)

    def agent(self, episode, endpoints):
        args = SimpleNamespace(
            agent=episode.task["agent"], model_name=endpoints.model_name, policy_url=endpoints.model_url,
            timeout_s=self.args.episode_timeout, max_turns=self.args.turn_limit,
            task_text=f"Task {episode.task['task']}. Slide the blue cube onto the circular target.",
            ura_root=os.environ.get("URA_ROOT", ""), ura_python=os.environ.get("URA_PYTHON", sys.executable),
        )
        (episode.directory / "scratch").mkdir()
        if args.agent == "qwen-code":
            episode.on_close((episode.directory / "qwen-home" / "settings.json").unlink, missing_ok=True)
        return launch_spec(args, episode.directory, endpoints.gateway_url, endpoints.gateway_key,
                           endpoints.client_key, episode.session_id, SYSTEM, episode.gateway.tools.tools)

    def reward(self, episode, process):
        if episode.task["agent"] == "ura":
            result = json.loads((episode.directory / "ura-run" / "result.json").read_text())
            if result["errors"]:
                raise OSError(f"Agent runtime error, see {episode.directory}")
        obs = episode.observation
        episode.metrics.update(success=bool(obs["success"]), terminal=bool(obs["terminated"]),
                               physics_steps=obs["step"] - episode.metrics["initial_steps"])
        # Score only the simulator, never the agent's own completion claim.
        dense = obs.get("last_reward", 0.) if episode.metrics["motions"] else 0.
        return float(obs["success"]) + .05 * round(dense, 2) - .02 * episode.metrics["invalid"]

    @staticmethod
    def truncated(episode, process):
        """A documented turn cap is an outcome. A timeout or provider crash is not."""
        return (episode.task["agent"] == "qwen-code" and process.exit_code == 53
                and "Reached max session turns for this session." in Path(process.stderr_path).read_text(
                    encoding="utf-8", errors="replace"))
