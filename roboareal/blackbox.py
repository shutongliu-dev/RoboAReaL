"""Launch an arbitrary external agent process without importing its code.

The launcher injects only service addresses, a session id and an optional task
payload. Prompting, context management, planning, tools, reward logic and the
process lifetime stay with the external agent.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import signal
import subprocess
import time

from .backends.child_guard import guarded_command


@dataclass
class AgentLaunchSpec:
    name: str
    command: list[str]
    cwd: str | None = None
    env: dict[str, str] = field(default_factory=dict)
    timeout_s: float = 600.0
    capabilities: dict | None = None

    def validate(self):
        if not self.name or not self.command or not all(isinstance(x, str) and x for x in self.command):
            raise ValueError("AgentLaunchSpec needs a name and non-empty argv")
        return self


@dataclass
class AgentRun:
    name: str
    session_id: str
    argv: list[str]
    exit_code: int | None
    timed_out: bool
    started_ns: int
    ended_ns: int
    stdout_path: str
    stderr_path: str
    context_path: str

    @property
    def seconds(self):
        return (self.ended_ns - self.started_ns) / 1e9

    def to_dict(self):
        return {**self.__dict__, "seconds": self.seconds}


def launch_context(*, session_id, gateway_url, model_url, model_name,
                   reward_url=None, task=None, capabilities=None):
    """The minimal contract between RoboAReaL and any external agent runtime."""
    return {
        "session_id": session_id,
        "gateway_url": gateway_url.rstrip("/"),
        "model_url": model_url.rstrip("/"),
        "openai_base_url": model_url.rstrip("/"),
        "model_name": model_name,
        "reward_url": reward_url or f"{gateway_url.rstrip('/')}/v1/sessions/{session_id}/reward",
        "task": task,
        "capabilities": capabilities,
    }


def run_external_agent(spec: AgentLaunchSpec, *, gateway_url, model_url, model_name,
                       session_id, output_dir, task=None, reward_url=None,
                       capabilities=None, extra_env=None):
    """Spawn an external agent as a black-box subprocess.

    The process receives both explicit ROBOAREAL_* variables and standard
    OPENAI_BASE_URL / OPENAI_API_KEY variables so existing OpenAI clients work
    without modification. A JSON context file is also written to output_dir.
    """
    spec.validate()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    context = launch_context(session_id=session_id, gateway_url=gateway_url,
                             model_url=model_url, model_name=model_name,
                             reward_url=reward_url, task=task, capabilities=capabilities)
    context_path = output_dir / "agent-context.json"
    context_path.write_text(json.dumps(context, indent=2), encoding="utf-8")
    env = dict(os.environ)
    env.update(spec.env)
    env.update({
        "ROBOAREAL_GATEWAY_URL": context["gateway_url"],
        "ROBOAREAL_MODEL_URL": context["model_url"],
        "ROBOAREAL_MODEL_NAME": model_name,
        "ROBOAREAL_SESSION_ID": session_id,
        "ROBOAREAL_REWARD_URL": context["reward_url"],
        "ROBOAREAL_AGENT_CONTEXT": str(context_path),
        "OPENAI_BASE_URL": context["openai_base_url"],
        "OPENAI_API_KEY": env.get("OPENAI_API_KEY", "EMPTY"),
        "ANTHROPIC_BASE_URL": context["openai_base_url"],
        "ANTHROPIC_API_KEY": env.get("ANTHROPIC_API_KEY", "EMPTY"),
    })
    if extra_env:
        env.update(extra_env)
    if capabilities is not None:
        env["ROBOAREAL_CAPABILITIES"] = json.dumps(capabilities)
    stdout_path, stderr_path = output_dir / "agent.stdout.log", output_dir / "agent.stderr.log"
    started = time.time_ns()
    timed_out = False
    exit_code = None
    with stdout_path.open("w", encoding="utf-8") as stdout, stderr_path.open("w", encoding="utf-8") as stderr:
        process = subprocess.Popen(guarded_command(spec.command), cwd=spec.cwd, env=env, stdout=stdout, stderr=stderr,
                                   start_new_session=True)
        try:
            exit_code = process.wait(timeout=spec.timeout_s)
        except subprocess.TimeoutExpired:
            timed_out = True
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()
            exit_code = process.returncode
    ended = time.time_ns()
    return AgentRun(spec.name, session_id, list(spec.command), exit_code, timed_out,
                    started, ended, str(stdout_path), str(stderr_path), str(context_path))
