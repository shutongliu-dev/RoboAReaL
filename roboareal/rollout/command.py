"""Config-only bridge for projects that own an executable agent and scoring code."""

from copy import deepcopy
import json
from pathlib import Path
from typing import Any

from roboareal.backends.environment import EnvironmentWorker, WorkerTarget, WorkerMetrics
from roboareal.blackbox import AgentLaunchSpec
from roboareal.hooks import reference, resolve


EXTERNAL = "roboareal.rollout.external:ExternalRollouts"
COMMAND = "roboareal.rollout.command:CommandAgent"


def worker_routes(options, devices):
    """Each render device accepts one target and an optional dedicated standby."""
    if "workers" not in options:
        return []
    workers = options["workers"]
    if (
        "environment" not in options
        or not isinstance(workers, list)
        or len(workers) not in (1, len(devices))
        or not workers
    ):
        raise ValueError("Provide an environment and one worker template or one worker per render GPU")
    routes = []
    for entry in workers:
        if not isinstance(entry, dict):
            raise ValueError("Each worker must be a mapping")
        primary = dict(entry)
        standby = primary.pop("standby", {})
        if not isinstance(standby, dict):
            raise ValueError("Worker standby must be a mapping")
        try:
            routes.append((WorkerTarget(**primary), WorkerTarget(**{**primary, **standby})))
        except TypeError as exc:
            raise ValueError(f"Invalid worker options: {exc}") from exc
    return routes


def validate_agent(options):
    if not isinstance(options, dict):
        raise ValueError("agent must be a mapping")
    required = {"command", "tasks", "reward"}
    extra = (
        set(options)
        - required
        - {"name", "cwd", "environment", "setup", "evaluation_tasks", "capabilities", "workers"}
    )
    if extra or not required.issubset(options):
        raise ValueError(
            f"Missing agent keys {sorted(required - options.keys())}, unknown keys {sorted(extra)}"
        )
    name = options.get("name", "external")
    if not isinstance(options["command"], list) or not isinstance(name, str):
        raise ValueError("Provide an agent name and a command as an argument list")
    AgentLaunchSpec(name, options["command"]).validate()
    if "cwd" in options and (not isinstance(options["cwd"], str) or not Path(options["cwd"]).is_dir()):
        raise ValueError("agent.cwd must be an existing directory")
    if "capabilities" in options and not isinstance(options["capabilities"], dict):
        raise ValueError("agent.capabilities must be an object")
    for key in ("reward", "setup", "environment", "evaluation_tasks"):
        if key in options:
            reference(options[key])
    tasks = options["tasks"]
    if not isinstance(tasks, list) or not tasks or not all(isinstance(t, dict) for t in tasks):
        raise ValueError("agent.tasks must contain at least one task object")
    if "environment" in options and any(type(t.get("seed")) is not int for t in tasks):
        raise ValueError("A managed environment needs an integer seed in each task")
    json.dumps(options, allow_nan=False)


def adapt_job(job: dict[str, Any]) -> dict[str, Any]:
    if "agent" not in job:
        return job
    options = job.get("options", {})
    if (
        not isinstance(options, dict)
        or "rollout" in job
        or {"adapter", "adapter_options"}.intersection(options)
    ):
        raise ValueError("Use the command agent or a custom rollout adapter, once per job")
    agent = job["agent"]
    validate_agent(agent)
    devices = job.get("render_gpus")
    worker_routes(agent, devices if isinstance(devices, list) else [])
    result = {k: v for k, v in job.items() if k != "agent"}
    result.update(rollout=EXTERNAL, options=dict(options, adapter=COMMAND, adapter_options=agent))
    return result


class CommandAgent:
    """Use the same lifecycle, scoped capture and trainer as a custom adapter."""

    def __init__(self, args, options):
        validate_agent(options)
        self.options = deepcopy(options)
        self.timeout = args.episode_timeout
        self.reward = resolve(options["reward"])
        self._setup = resolve(options["setup"]) if "setup" in options else None
        if "workers" in options:
            self.routes = worker_routes(options, args.render_gpus)
            self.logs = Path(args.output) / "simulators"
            self.worker_metrics = WorkerMetrics()
            self.environment = self.replacement_environment = self._remote
        elif "environment" in options:
            self.environment = resolve(options["environment"])

    def _remote(self, slot, gpu, generation=0):
        primary, standby = self.routes[slot % len(self.routes)]
        target = standby if generation % 2 else primary
        return EnvironmentWorker(
            self.options["environment"],
            slot,
            gpu,
            target,
            self.logs / f"slot-{slot}-{generation}.log",
            metrics=self.worker_metrics,
        )

    def task(self, group):
        tasks = self.options["tasks"]
        return deepcopy(tasks[group % len(tasks)])

    def evaluation_tasks(self, seeds):
        if "evaluation_tasks" not in self.options:
            raise ValueError("Provide agent.evaluation_tasks for held-out evaluation")
        tasks = list(resolve(self.options["evaluation_tasks"])(list(seeds)))
        if not all(isinstance(t, dict) for t in tasks):
            raise ValueError("Evaluation tasks must be task objects")
        if any(t in self.options["tasks"] for t in tasks):
            raise ValueError("Evaluation contains a training task")
        return tasks

    def setup(self, episode):
        if self._setup:
            self._setup(episode)

    def agent(self, episode, endpoints):
        opts = self.options
        # An isolated default cwd prevents concurrent attempts overwriting files.
        return AgentLaunchSpec(
            name=opts.get("name", "external"),
            command=list(opts["command"]),
            cwd=opts.get("cwd", str(episode.workspace)),
            capabilities=deepcopy(opts.get("capabilities")),
            timeout_s=self.timeout,
        )
