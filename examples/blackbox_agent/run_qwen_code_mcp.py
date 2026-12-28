"""Run a scripted agent, Qwen Code or Uni-Robot-Agent against a local tool gateway."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import secrets
import sys
import time

from examples.blackbox_agent.clients import launch_spec
from examples.blackbox_agent.goal_env import Goal2DAdapter
from recipes.rua.env_adapter import ManiSkillWorkerAdapter
from roboareal.blackbox import run_external_agent
from roboareal.resource_http import serve_gateway
from roboareal.resource_plane import ResourceGateway

ROOT = Path(__file__).resolve().parents[2]


SYSTEM = """You are a robot-use agent. You may only call the provided roboareal MCP tools:
- observe_robot: return a fresh camera image (when available), TCP position [x,y,z] and current fixture coordinates.
- move_robot: move the Panda end-effector to a target [x,y,z] with speed/steps.
- finish_task: report whether the task succeeded.
Do not use shell, file, search or any other tool. Call observe_robot first. The task is to move the TCP to the fixture point returned by observe_robot (within 3 cm). Use small target moves, re-observe, and finish_task when done."""


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--policy-url", default="", help="OpenAI-compatible base URL, e.g. http://127.0.0.1:29600/v1"
    )
    p.add_argument("--model-name", default="qwen35-9b")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--task", default="PushCube-v1")
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--maniskill-python", default=os.environ.get("MANISKILL_PYTHON", sys.executable))
    p.add_argument("--render-gpu", type=int, default=0)
    p.add_argument("--gateway-port", type=int, default=0)
    p.add_argument("--max-turns", type=int, default=4)
    p.add_argument("--move-limit", type=int, default=0, help="Maximum motion commands, zero for unlimited")
    p.add_argument("--timeout-s", type=float, default=240)
    p.add_argument(
        "--headless", action="store_true", help="CPU physics with TCP-only observations (no render GPU)"
    )
    p.add_argument("--env", choices=("maniskill", "goal2d"), default="maniskill")
    p.add_argument("--agent", choices=("qwen-code", "ura", "minimal"), default="qwen-code")
    p.add_argument("--ura-python", default=os.environ.get("URA_PYTHON", sys.executable))
    p.add_argument("--ura-root", default=os.environ.get("URA_ROOT", ""))
    p.add_argument("--tolerance", type=float, default=0.03)
    p.add_argument(
        "--task-text", default="Move the TCP to the fixture point returned by observe_robot and finish."
    )
    args = p.parse_args()
    if args.agent != "minimal" and not args.policy_url:
        p.error("--policy-url is required for Qwen Code and Uni-Robot-Agent")
    if args.env == "goal2d":
        args.task = "goal2d"
    if args.move_limit < 0 or not 0 < args.tolerance < float("inf"):
        p.error("Require nonnegative move limit and positive finite tolerance")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out / "scratch").mkdir()
    gateway = ResourceGateway(out / "gateway")
    gateway.attach_scheduler({"env": 1}, max_queue=8, max_inflight=8)
    try:
        sid = secrets.token_hex(16)
        agent = gateway.open_agent_session(args.agent, session_id=sid)
        client_key = "roboareal-" + secrets.token_hex(24)
        if args.env == "maniskill":
            gateway.environments.register(
                "maniskill",
                lambda: ManiSkillWorkerAdapter(
                    python=args.maniskill_python,
                    root=str(ROOT),
                    gpu=args.render_gpu,
                    task=args.task,
                    timeout=args.timeout_s,
                    headless=args.headless,
                    log_path=out / "gateway" / "maniskill-worker.log",
                ),
            )
            env_id, observation = gateway.open_environment(
                "maniskill",
                args.agent,
                seed=args.seed,
                options={"task": args.task},
                parent_agent=agent.session_id,
            )
        else:
            gateway.environments.register("goal2d", lambda: Goal2DAdapter(seed=args.seed))
            env_id, observation = gateway.open_environment(
                "goal2d", args.agent, seed=args.seed, parent_agent=agent.session_id
            )
        target = list(observation["fixture"])
        state = {"last": observation, "steps": 0, "target": target}

        def reached():
            return math.dist(state["last"]["tcp"], state["target"]) <= args.tolerance

        def observe(tool_args, context):
            current = gateway.environments.observe(env_id)
            state["last"] = current
            return current

        def move(tool_args, context):
            if gateway.rewards[agent.session_id]:
                raise ValueError("Episode already finished")
            if args.move_limit and state["steps"] >= args.move_limit:
                return {
                    "error": "Motion budget exhausted. Call the finish tool.",
                    "tcp": state["last"]["tcp"],
                }
            target = tool_args.get("target")
            speed, steps = tool_args.get("speed", 0.5), tool_args.get("steps", 5)
            if (
                not isinstance(target, list)
                or len(target) != 3
                or any(type(x) not in (int, float) or not math.isfinite(x) for x in target)
                or type(speed) not in (int, float)
                or not 0 < speed <= 1
                or type(steps) is not int
                or not 1 <= steps <= 40
            ):
                return {"error": "Expected finite xyz, 0 < speed <= 1 and 1..40 integer steps. Retry."}
            result = gateway.environments.step(
                env_id,
                {
                    "target": left_clamp(target),
                    "speed": speed,
                    "steps": steps,
                },
            )
            state["last"] = result
            state["steps"] += 1
            return result

        def finish(tool_args, context):
            success = reached()
            if not gateway.rewards[agent.session_id]:
                gateway.reward(
                    agent.session_id,
                    1.0 if success else 0.0,
                    breakdown={
                        "target_reached": 1.0 if success else 0.0,
                        "agent_claimed": float(bool(tool_args.get("success", False))),
                    },
                )
            return {
                "acknowledged": True,
                "success": success,
                "distance_m": math.dist(state["last"]["tcp"], state["target"]),
                "reason": str(tool_args.get("reason", "")),
            }

        gateway.tools.register_local(
            "observe_robot",
            observe,
            kind="environment",
            resources={"env": 1},
            description="Observe the real ManiSkill camera and TCP.",
            input_schema={"type": "object", "properties": {}, "additionalProperties": False},
        )
        gateway.tools.register_local(
            "move_robot",
            move,
            kind="environment",
            resources={"env": 1},
            description="Move the end effector to [x,y,z] target.",
            input_schema={
                "type": "object",
                "properties": {
                    "target": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                    "speed": {"type": "number", "exclusiveMinimum": 0, "maximum": 1},
                    "steps": {"type": "integer", "minimum": 1, "maximum": 40},
                },
                "required": ["target"],
                "additionalProperties": False,
            },
        )
        gateway.tools.register_local(
            "finish_task",
            finish,
            kind="reward",
            resources={"env": 1},
            description="Report task success/failure and end.",
            input_schema={
                "type": "object",
                "properties": {"success": {"type": "boolean"}, "reason": {"type": "string"}},
                "required": ["success"],
                "additionalProperties": False,
            },
        )
        token = secrets.token_urlsafe(24)
        with serve_gateway(
            gateway, port=args.gateway_port, api_key=token, default_session_id=agent.session_id
        ) as (server, gateway_url):
            spec = launch_spec(
                args,
                out,
                gateway_url,
                token,
                client_key,
                agent.session_id,
                SYSTEM,
                ["observe_robot", "move_robot", "finish_task"],
            )
            started = time.time()
            run = run_external_agent(
                spec,
                gateway_url=gateway_url,
                model_url=args.policy_url,
                model_name=args.model_name,
                session_id=agent.session_id,
                output_dir=out / "agent-run",
                task={"task": args.task, "seed": args.seed},
            )
            wall = time.time() - started
        if run.timed_out or run.exit_code:
            raise SystemExit(
                f"Agent failed (exit {run.exit_code}, timeout={run.timed_out}). See {run.stderr_path}"
            )
        if not gateway.rewards[agent.session_id]:
            if gateway.sessions.get(agent.session_id).status == "open":
                state["last"] = gateway.environments.observe(env_id)
            success = reached()
            gateway.reward(
                agent.session_id,
                1.0 if success else 0.0,
                breakdown={"target_reached": 1.0 if success else 0.0},
            )
        final_observation = (
            gateway.environments.observe(env_id)
            if gateway.sessions.get(agent.session_id).status == "open"
            else state["last"]
        )
        reward_summary = gateway.finalize_session(agent.session_id)
        scheduler = gateway._scheduler
        external_result = None
        candidate = out / ("ura-run" if args.agent == "ura" else "agent-run") / "result.json"
        if candidate.exists():
            external_result = json.loads(candidate.read_text())
        summary = {
            "session_digest": hashlib.sha256(("Bearer " + client_key).encode()).hexdigest(),
            "move_limit": args.move_limit,
            "max_turns": args.max_turns,
            "task_text": args.task_text,
            "environment": args.env,
            "headless": args.headless,
            "tolerance": args.tolerance,
            "initial_tcp": observation["tcp"],
            "agent": run.to_dict(),
            "external_result": external_result,
            "wall_s": wall,
            "task": args.task,
            "seed": args.seed,
            "success": reached(),
            "distance_m": math.dist(state["last"]["tcp"], state["target"]),
            "target": state["target"],
            "steps": state["steps"],
            "reward": reward_summary["reward"],
            "reward_records": reward_summary["rewards"],
            "final_observation": {k: v for k, v in final_observation.items() if k != "image"},
            "events": gateway.trajectory(agent.session_id)["events"],
            "scheduler": {"stats": scheduler.stats(), "profile": scheduler.profile()} if scheduler else None,
            "model": None if args.agent == "minimal" else args.model_name,
            "policy_url": args.policy_url,
        }
        (out / "result.json").write_text(json.dumps(summary, indent=2))
        print(json.dumps({k: summary[k] for k in ("wall_s", "success", "reward", "task", "seed")}, indent=2))
    finally:
        gateway.close()


def left_clamp(target):
    # Bound all target coordinates to the workspace volume; never let the tool
    # dispatch reject a malformed model action as an infrastructure crash.
    return [min(0.6, max(-0.6, float(x))) for x in target]


if __name__ == "__main__":
    main()
