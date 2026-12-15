"""Config-only bridge for projects that own an executable agent and scoring code."""

from copy import deepcopy
from importlib import import_module
import json
from pathlib import Path
from typing import Any

from roboareal.blackbox import AgentLaunchSpec


EXTERNAL = "roboareal.rollout.external:ExternalRollouts"
COMMAND = "roboareal.rollout.command:CommandAgent"


def reference(value):
    """Return a portable import path. Never pickle agent or trainer code."""
    if callable(value):
        module = getattr(value, "__module__", None)
        name = getattr(value, "__qualname__", None)
        if not module or not name or getattr(import_module(module), name, None) is not value:
            raise ValueError("Use a top-level function from an importable project module")
        value = f"{module}:{name}"
    module, _, name = value.partition(":") if isinstance(value, str) else ("", "", "")
    if module == "__main__" or not all(p.isidentifier() for p in module.split(".")) or not name.isidentifier():
        raise ValueError("Use an importable module:function reference")
    return value


def resolve(ref):
    module, name = reference(ref).split(":")
    fn = getattr(import_module(module), name, None)
    if not callable(fn):
        raise ValueError(f"Expected a callable at {ref}")
    return fn


def validate_agent(options):
    if not isinstance(options, dict):
        raise ValueError("agent must be a mapping")
    required = {"command", "tasks", "reward"}
    extra = set(options) - required - {"name", "cwd", "environment", "setup", "evaluation_tasks", "capabilities"}
    if extra or not required.issubset(options):
        raise ValueError(f"Missing agent keys {sorted(required - options.keys())}, unknown keys {sorted(extra)}")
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
    if not isinstance(options, dict) or "rollout" in job or {"adapter", "adapter_options"}.intersection(options):
        raise ValueError("Use the command agent or a custom rollout adapter, once per job")
    agent = job["agent"]
    validate_agent(agent)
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
        if "environment" in options:
            self.environment = resolve(options["environment"])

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
            name=opts.get("name", "external"), command=list(opts["command"]),
            cwd=opts.get("cwd", str(episode.directory)), capabilities=deepcopy(opts.get("capabilities")),
            timeout_s=self.timeout,
        )
