"""LIBERO Spatial continuation with stock task success, dual cameras and bounded CaP.

The logged reset stops a fixed number of steps after the first close command.
Agents get only live images and proprioception. No demonstration suffix is used
to plan a move, determine the outcome, or score the rollout.
"""

from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from threading import Lock

from recipes.libero.env_adapter import LiberoAdapter, worker_target
from recipes.libero.execution import Execution
from recipes.libero.worker import SPATIAL
from recipes.rua.harness import parse_program
from roboareal.backends.environment import WorkerMetrics
from roboareal.rollout.reset import ResetPlan
from roboareal.simulation.controls import RESET_VIEW, control_chunk
from roboareal.states import digest

from .clients import launch_tool_agent, truncated, validate_agent_result

TASK = SPATIAL[0]
COMMAND_STEPS = {"lift": 18, "transfer": 28, "lower": 17, "release": 10, "hold": 5}
COMMANDS = set(COMMAND_STEPS)
SYSTEM = """Control a simulated Panda with the supplied robot tools only.
Start with observe_robot. The views are the scene and the wrist camera.
The arm is partway through a manipulation. Use live feedback to finish it.
Write one or two lines per run_program. Each line must be one allowed call.
lift() raises the wrist for clearance. transfer() moves across to the plate
at the current height. lower() descends in place. release() opens the gripper.
hold() waits briefly. The hand stays closed unless released.
Call finish_task on success or when no more moves are possible.
Do not use shell, file, or other tools."""


@lru_cache(maxsize=128)
def setup_plan(root, index, offset, size):
    """Read only the initial pose and the prefix needed for this reset."""
    import h5py

    with h5py.File(Path(root) / (TASK + "_demo.hdf5"), "r") as f:
        episode = f[f"data/demo_{index}"]
        start = episode["states"][0].tolist()
        commands = episode["actions"]
        first = next((j for j in range(len(commands)) if commands[j, -1] > 0), None)
        if first is None or first + offset >= len(commands):
            raise ValueError("The demonstration does not contain the requested post-close decision")
        prefix = commands[: first + offset].tolist()
    chunks = tuple(prefix[i : i + 100] for i in range(0, len(prefix), 100))
    return ResetPlan(f"libero-osc-pose-v3/{size}", index, dict(task=TASK, initial=start), chunks)


def velocity_program(command, tcp, released):
    """Map one CaP command to a short 20 Hz OSC_POSE trajectory in world coordinates."""
    x, y, z = tcp
    # Fixed station on the public tabletop layout. The gripper holds the rim.
    # No per-episode object, goal or contact state is queried.
    steps = COMMAND_STEPS[command]
    destination = {
        "lift": (x, y, 1.08),
        "transfer": (0.06, 0.237, z),
        "lower": (x, y, 0.928),
        "release": (x, y, z),
        "hold": (x, y, z),
    }[command]
    delta = [
        max(-1.0, min(1.0, 3.7 * (target - pos) / (steps * 0.05)))
        for target, pos in zip(destination, tcp, strict=True)
    ]
    control = [*delta, 0.0, 0.0, 0.0, -1.0 if released or command == "release" else 1.0]
    return [control.copy() for _ in range(steps)]


class BowlTransfer:
    """A lab workload with a reset prefix and a raw binary LIBERO success reward."""

    truncated = staticmethod(truncated)

    def __init__(self, args, options):
        self.args = args
        self.data = options["data"]
        self.stop_ura_on_terminal = options.get("stop_ura_on_terminal", False)
        if type(self.stop_ura_on_terminal) is not bool:
            raise ValueError("stop_ura_on_terminal must be a boolean")
        self.worker_metrics = WorkerMetrics()
        self.python = options["python"]
        self.target = worker_target(self.python, root=options.get("worker_root"), host=options.get("host"))
        self.size = options.get("size", 160)
        self.execution = Execution.parse(options.get("execution"))
        self.render_options = options.get("render_service")
        if self.execution.strip_visual_assets and self.render_options is None:
            raise ValueError("A headless visual-asset profile requires render_service")
        self.renderer = None
        self.agents = options.get("agents", ["ura", "qwen-code"])
        self.seeds = options.get("demos", list(range(16)))
        self.offsets = options.get("offsets", [14])
        if (
            not self.agents
            or not set(self.agents) <= {"ura", "qwen-code"}
            or not self.seeds
            or not self.offsets
            or min(self.offsets) < 1
        ):
            raise ValueError("Provide agents, demonstration IDs and positive offsets")

    def task(self, group):
        index, agent = divmod(group, len(self.agents))
        seed, phase = divmod(index, len(self.offsets))
        return dict(
            agent=self.agents[agent],
            seed=self.seeds[seed % len(self.seeds)],
            task=TASK,
            offset=self.offsets[phase],
        )

    def evaluation_tasks(self, seeds):
        if set(seeds).intersection(self.seeds) or len(set(seeds)) != len(seeds):
            raise ValueError("Evaluation demonstration IDs must be unique and held out")
        return [
            dict(self.task(i), seed=seed)
            for seed in seeds
            for i in range(len(self.agents) * len(self.offsets))
        ]

    def bind_resources(self, owner):
        if self.render_options is not None:
            from recipes.libero.rendering import RenderPool

            self.renderer = RenderPool(
                owner,
                self.render_options,
                python=self.python,
                task=TASK,
                size=self.size,
                host=self.target.host,
                root=self.target.root,
                execution=self.execution,
                output=self.args.output,
                devices=self.args.render_gpus,
                metrics=self.worker_metrics,
            )

    def simulation_resources(self):
        if self.renderer is not None:
            return {"render_cache": self.renderer.cache.stats()}
        return {}

    def environment(self, slot, gpu):
        if self.render_options is not None and self.renderer is None:
            raise RuntimeError("Bind the LIBERO render service before starting physics workers")
        return LiberoAdapter(
            python=self.python,
            task=TASK,
            gpu=gpu,
            size=self.size,
            metrics=self.worker_metrics,
            host=self.target.host,
            root=self.target.root,
            execution=self.execution,
            renderer=self.renderer,
            log_path=self.args.output / "resource-pool" / f"libero-{slot}.log",
        )

    def reset_plan(self, task):
        plan = setup_plan(self.data, task["seed"], task["offset"], self.size)
        if contract := self.execution.physics_contract():
            plan = replace(plan, namespace=plan.namespace + "/" + digest(contract))
        if self.execution.lazy_render:
            # replay_plan requests one full observation after the prefix.
            plan = replace(
                plan,
                options={**plan.options, RESET_VIEW: "state"},
                actions=tuple(control_chunk(a, view="state") for a in plan.actions),
            )
        return plan

    def preview_reset(self, group):
        return self.reset_plan(self.task(group))

    def _run_program(self, episode, actions):
        """Only expose the final observation, including an early terminal result."""
        log = episode.metrics["actions"]
        start = len(log)
        for index, command in enumerate(actions):
            controls = velocity_program(command, episode.observation["tcp"], "release" in log)
            log.append(command)
            if self.execution.lazy_render and index + 1 < len(actions):
                controls = control_chunk(controls, view="state")
            if episode.step(controls)["terminated"]:
                episode.finish()
                break
        # Preserve the real decision boundaries for later offline replay.
        episode.metrics["program_lengths"].append(len(log) - start)

    def setup(self, episode):
        lock = Lock()
        episode.metrics.update(
            actions=[], program_lengths=[], invalid=0, initial_steps=episode.observation["step"]
        )

        def receipt():
            obs = episode.observation
            return dict(
                images=obs["images"],
                tcp=obs["tcp"],
                gripper=obs["gripper"],
                success=obs["success"],
                step=obs["step"],
                terminated=obs["terminated"],
            )

        def observe(args, context):
            with lock:
                return receipt()

        def execute(args, context):
            with lock:
                if episode.terminal_ns is not None:
                    return {"terminated": True}
                code = args.get("code")
                actions = parse_program(code, COMMANDS) if isinstance(code, str) else []
                if not actions:
                    episode.metrics["invalid"] += 1
                    return dict(error="Write one or two valid calls, one per line.")
                self._run_program(episode, actions)
                return receipt()

        def finish(args, context):
            with lock:
                episode.finish()
                return dict(success=episode.observation["success"])

        for name, fn, description, fields in [
            ("observe_robot", observe, "Read both cameras and the current gripper pose.", {}),
            (
                "run_program",
                execute,
                "Execute up to two calls to lift(), transfer(), lower(), release() or hold().",
                {"code": {"type": "string"}},
            ),
            ("finish_task", finish, "End this attempt. The simulator determines success.", {}),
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

    def agent(self, episode, endpoints):
        text = "Finish placing the black bowl from the center of the table onto the plate."
        spec = launch_tool_agent(self.args, episode, endpoints, SYSTEM, text)
        if self.stop_ura_on_terminal and episode.task["agent"] == "ura":
            spec.command.append("--stop-on-terminal")
        return spec

    def reward(self, episode, process):
        result = validate_agent_result(episode)
        obs = episode.observation
        if self.stop_ura_on_terminal and episode.task["agent"] == "ura":
            if not isinstance(result, dict) or not result:
                raise OSError(f"Missing URA result, see {episode.directory}")
            episode.metrics["ura_rejected_tool_calls"] = result.get("rejected_tool_calls", 0)
            reason = result.get("stop_reason")
            error = result.get("error")
            if reason in ("environment_terminal", "agent_finished"):
                if reason == "environment_terminal" and not obs["terminated"]:
                    raise ValueError("Agent reported a terminal action without simulator confirmation")
                # URA closes the SDK transport when cancelling a turn. Preserve
                # that diagnostic separately from the simulator's binary outcome.
                if error and not str(error).startswith("TransportClosedError:"):
                    raise OSError(f"Agent failed during cancellation, see {episode.directory}")
                episode.metrics.update(ura_stop=reason, ura_transport_closed=bool(error))
            elif error or reason not in (None, "max_turns"):
                # The SDK reports transport failures, timeouts and interruptions
                # in the result even when its launcher exits successfully.
                raise OSError(f"URA did not finish cleanly, see {episode.directory}")
            elif reason == "max_turns":
                episode.metrics.update(ura_stop=reason, truncated=True)
        episode.metrics.update(
            success=obs["success"],
            terminal=obs["terminated"],
            physics_steps=obs["step"] - episode.metrics["initial_steps"],
        )
        return float(obs["success"])
