"""Two independent agent runtimes driving a real, shared ManiSkill tool contract."""

from pathlib import Path
from threading import Lock

from recipes.rua.env_adapter import ManiSkillWorkerAdapter
from recipes.rua.harness import parse_program
from .clients import launch_tool_agent, truncated, validate_agent_result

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
        self.pi05 = options.get("pi05")
        self.commands = {"lower", "push", "pull"}
        self.help = "lower(), push() or pull()"
        self.system = SYSTEM
        if self.pi05 is not None:
            self.commands.add("actor")
            self.help = "lower(), push(), pull() or actor()"
            self.system += (
                "\nYou may also write actor() as one line. It delegates up to ten physical steps "
                "to a visual manipulation policy for the current task. Check the returned view."
            )
        self.agents = options.get("agents", ["ura"])
        self.seeds = options.get("seeds", [17, 18, 19, 20])
        if not self.agents or not set(self.agents) <= {"ura", "qwen-code"} or not self.seeds:
            raise ValueError("Provide supported agents and nonempty seeds")

    def task(self, group):
        # Keep harness, physical reset and task constant within each GRPO group.
        index, agent = divmod(group, len(self.agents))
        return dict(
            agent=self.agents[agent],
            seed=self.seeds[(index // 4) % len(self.seeds)],
            task=("PushCube-v1", "PullCube-v1")[index % 2],
            stage=("hover", "contact_ready")[(index // 2) % 2],
        )

    def evaluation_tasks(self, seeds):
        if not seeds or len(set(seeds)) != len(seeds) or set(seeds).intersection(self.seeds):
            raise ValueError("Use unique held-out evaluation seeds outside the training set")
        return [dict(self.task(index), seed=seed) for seed in seeds for index in range(4 * len(self.agents))]

    def bind_resources(self, owner):
        if self.pi05 is not None:
            from recipes.rua.pi05_service import provision

            self.service_gpus = self.pi05["gpus"]
            self.directory, self.delegate = provision(owner, self.args.output / "resource-pool", self.pi05)

    def environment(self, slot, gpu):
        options = (
            dict(pose=True, rgb_dir=self.directory, slot=slot, binary=True) if self.pi05 is not None else {}
        )
        return ManiSkillWorkerAdapter(
            python=self.args.maniskill_python,
            root=ROOT,
            gpu=gpu,
            timeout=self.args.episode_timeout,
            log_path=self.args.output / "resource-pool" / f"worker-{slot}.log",
            **options,
        )

    def setup(self, episode):
        anchor = episode.observation["fixture"]
        for stage, dz, steps in (("hover", 0.125, 11), ("contact_ready", 0.0, 10)):
            episode.step(dict(target=[*anchor[:2], anchor[2] + dz], speed=0.85, steps=steps))
            if episode.observation["terminated"]:
                raise RuntimeError("Unexpected terminal state during reset")
            if episode.task["stage"] == stage:
                break
        episode.metrics.update(motions=0, invalid=0, actions=[], initial_steps=episode.observation["step"])
        lock = Lock()

        def receipt():
            return {
                k: v
                for k, v in episode.observation.items()
                if k in ("image", "tcp", "success", "terminated", "step")
            }

        def observe(args, context):
            with lock:
                return receipt()

        def run(args, context):
            with lock:
                if episode.terminal_ns is not None:
                    return {"terminated": True, "success": episode.observation["success"]}
                source = args.get("code")
                commands = parse_program(source, self.commands) if isinstance(source, str) else []
                if not commands:
                    episode.metrics["invalid"] += 1
                    return {"error": f"Provide one or two lines of {self.help}."}
                for command in commands:
                    target = list(episode.observation["tcp"])
                    if command == "actor":
                        item = dict(
                            seed=episode.task["seed"] + episode.metrics["motions"],
                            observation=episode.environment.native_observation(),
                        )
                        move = self.delegate(item, session_id=episode.session_id)
                    elif command == "lower":
                        target[2] = 0.03
                        move = dict(target=target, speed=0.85, steps=11)
                    else:
                        target[0] += 0.06 if command == "push" else -0.06
                        move = dict(target=target, speed=0.52, steps=5)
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
            (
                "run_program",
                run,
                f"Execute one or two lines of {self.help}. Return a camera receipt.",
                {"code": {"type": "string"}},
            ),
            ("finish_task", finish, "End the episode. Success is checked by the simulator.", {}),
        ]:
            schema = dict(type="object", properties=fields, required=list(fields), additionalProperties=False)
            episode.gateway.tools.register_local(
                name,
                fn,
                kind="environment",
                resources={"env": 1},
                description=description,
                input_schema=schema,
            )

    truncated = staticmethod(truncated)

    def agent(self, episode, endpoints):
        task_text = f"Task {episode.task['task']}. Slide the blue cube onto the circular target."
        return launch_tool_agent(self.args, episode, endpoints, self.system, task_text)

    def reward(self, episode, process):
        validate_agent_result(episode)
        obs = episode.observation
        episode.metrics.update(
            success=bool(obs["success"]),
            terminal=bool(obs["terminated"]),
            physics_steps=obs["step"] - episode.metrics["initial_steps"],
        )
        # Score only the simulator, never the agent's own completion claim.
        dense = obs.get("last_reward", 0.0) if episode.metrics["motions"] else 0.0
        return float(obs["success"]) + 0.05 * round(dense, 2) - 0.02 * episode.metrics["invalid"]
