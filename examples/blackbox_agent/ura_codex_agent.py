"""Thin external launcher for Uni-Robot-Agent's own CodexAgent + toolkit runtime.

This file is a RoboAReaL example adapter only: prompt, planning, tool selection
and loop stay in Uni-Robot-Agent. The launcher forwards the gateway's tool
descriptors into a URA Toolkit and lets URA's ProviderGateway talk to the
given OpenAI-compatible endpoint via its Omnirouter Chat adapter.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
from pathlib import Path
import urllib.request

from examples.blackbox_agent.ura_tools import REJECT_CALL, RobotTools
from roboareal.resource_http import separate_views
from uni_robot_agent.agents import create_agent
from uni_robot_agent.artifacts.store import ArtifactStore
from uni_robot_agent.context.prompt import Prompt
from uni_robot_agent.events import EventBus
from uni_robot_agent.execution import SerialToolExecutor
from uni_robot_agent.provider.gateway import ProviderGateway
from uni_robot_agent.tools.toolkit import ImageAttachment, ToolDef, Toolkit, ToolOutput


def request(url, *, body=None, token=None, timeout=60):
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(
        url,
        data=None if body is None else json.dumps(body).encode(),
        headers=headers,
        method="GET" if body is None else "POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as reply:
        return json.load(reply)


SYSTEM = """You are a robot-use agent. You may only call the provided roboareal MCP tools:
- observe_robot: return current TCP [x,y,z] and the goal (fixture) point.
- move_robot: move the end-effector toward a target [x,y,z].
- finish: report whether the target was reached.
Do not use shell, file or any other tool. Call observe_robot first, then move_robot
towards the fixture point, observe again, and finish when the TCP is within 3 cm."""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gateway-url", required=True)
    parser.add_argument("--session-id", required=True)
    parser.add_argument("--policy-url", required=True)
    parser.add_argument("--model", default="qwen35-9b")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--timeout", type=int, default=220)
    parser.add_argument("--max-turns", type=int, default=6)
    parser.add_argument("--max-new-tokens", type=int)
    parser.add_argument(
        "--stop-on-terminal",
        action="store_true",
        help="Interrupt the SDK when an action returns a terminal environment observation",
    )
    parser.add_argument("--task", default="Move the TCP to the fixture point and finish.")
    parser.add_argument("--reasoning-effort", default="none")
    args = parser.parse_args()
    if args.max_new_tokens is not None and args.max_new_tokens <= 0:
        parser.error("--max-new-tokens must be positive")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    scratch = out / "scratch"
    scratch.mkdir()
    token = os.environ.get("ROBOAREAL_GATEWAY_TOKEN")
    gateway_url = args.gateway_url.rstrip("/")
    tools = request(gateway_url + "/v1/tools", token=token)["tools"]
    toolkit = Toolkit()
    bus = EventBus()
    toolkit.set_event_bus(bus)

    def make_handler(tool):
        def handler(**arguments):
            result = request(
                gateway_url + f"/v1/tools/{tool['name']}/call",
                body={"arguments": arguments, "session_id": args.session_id},
                token=token,
                timeout=args.timeout,
            )
            value = result["result"]
            value, views = separate_views(value)
            images = [ImageAttachment(base64.b64decode(im, validate=True), "image/jpeg") for im in views]
            # The simulator has committed the last action before replying. A tool-only
            # loop may never consume the SDK's assistant-message turn budget.
            if args.stop_on_terminal and isinstance(value, dict):
                if tool["name"] == "run_program" and value.get("terminated") is True:
                    agent.cancel("environment_terminal")
                elif tool["name"] == "finish_task" and type(value.get("success")) is bool:
                    agent.cancel("agent_finished")
            return ToolOutput(extra=value if isinstance(value, dict) else {"result": value}, images=images)

        return handler

    definitions = [
        ToolDef(
            name=name,
            spec={"name": name, "description": tool["description"], "input_schema": tool["inputSchema"]},
            handler=make_handler(tool),
            readonly=name == "observe_robot",
            provider_id="roboareal",
        )
        for tool in tools
        for name in ["finish" if tool["name"] == "finish_task" else tool["name"]]
    ]
    robot_tools = RobotTools(tool.name for tool in definitions)
    rejected = 0

    def reject_call(**_):
        nonlocal rejected
        rejected += 1
        return ToolOutput(
            success=False, error="Tool unavailable. Use only the robot tools listed for this task."
        )

    # Only the SDK sees this handler. Never let an undeclared call fall through
    # to an SDK built-in, or mistake a policy error for a transport failure.
    toolkit.register_tools(
        [
            *definitions,
            ToolDef(
                name=REJECT_CALL,
                handler=reject_call,
                readonly=True,
                provider_id="roboareal",
                spec=dict(
                    name=REJECT_CALL, description="Reject unavailable tool", input_schema={"type": "object"}
                ),
            ),
        ]
    )
    executor = SerialToolExecutor(toolkit)
    executor.bind_event_bus(bus)
    artifacts = ArtifactStore(out)
    agent = create_agent(
        "codex",
        model=args.model,
        timeout_s=args.timeout,
        api_key=os.environ["OPENAI_API_KEY"],
        cwd=str(scratch),
        base_prompt="robot",
        reasoning_effort=args.reasoning_effort,
    )
    runtime = agent.model_runtime("omnirouter.chat_completions", bus)
    base_adapter = runtime.adapter

    class _CappedAdapter:
        profile_name = base_adapter.profile_name
        target_url = staticmethod(base_adapter.target_url)

        def decode_response(self, response, decode_state):
            return base_adapter.decode_response(response, robot_tools.response_routes(response, decode_state))

        def encode_request(self, request):
            encoded = base_adapter.encode_request(robot_tools.request(request))
            robot_tools.bind(encoded)
            # URA defaults Codex max_output_tokens to 65536; cap to the local
            # vLLM context window while keeping the adapter behavior intact.
            limit = args.max_new_tokens or 1024
            encoded.body["max_tokens"] = min(limit, int(encoded.body.get("max_tokens") or limit))
            if args.max_new_tokens is not None:
                encoded.body.update(temperature=1.0, top_p=1.0)
            messages = encoded.body.get("messages", [])
            systems = [m.get("content") for m in messages if m.get("role") == "system"]
            if systems:
                rest = [m for m in messages if m.get("role") != "system"]
                encoded.body["messages"] = [
                    {
                        "role": "system",
                        "content": "\n".join(str(item) for item in systems),
                    }
                ] + rest
            return encoded

    gateway = ProviderGateway(
        args.policy_url,
        trace_dir=out / runtime.trace_directory,
        artifacts=artifacts,
        adapter=_CappedAdapter(),
        protocol=runtime.protocol,
        model_binding=runtime.binding,
        event_bus=bus,
        request_timeout_s=min(args.timeout, 120),
        max_retries=0 if args.max_new_tokens is not None else 1,
        retry_backoff_initial_s=1,
    )
    errors = []
    result = None
    try:
        endpoint = gateway.start()
        prompt = Prompt(system=os.environ.get("ROBOAREAL_AGENT_SYSTEM", SYSTEM), user=args.task)
        result = agent.run(
            prompt=prompt,
            task=args.task,
            toolkit=toolkit,
            executor=executor,
            max_turns=args.max_turns,
            event_bus=bus,
            session_dir=out,
            model_endpoint=endpoint,
        )
    except Exception as exc:
        errors.append(f"{type(exc).__name__}: {exc}")
    finally:
        for close in (agent.close, gateway.stop, executor.close, artifacts.close):
            try:
                close()
            except Exception:
                pass
    if args.max_new_tokens is not None:
        # The native proxy exports every generated call. A client retry must
        # never train a response that the agent did not receive.
        exchanges = gateway.trace_records
        if not exchanges or any(
            not row.get("complete")
            or row.get("status") != 200
            or row.get("error")
            or row.get("response_error")
            or len(row.get("provider_attempts") or ()) > 1
            for row in exchanges
        ):
            errors.append("Incomplete or retried URA policy request")
    payload = {
        "result": None
        if result is None
        else {
            k: getattr(result, k, None)
            for k in ("success", "message", "error", "stop_reason", "tool_calls", "elapsed_s")
        },
        "errors": errors,
    }
    if result is not None:
        payload["result"]["rejected_tool_calls"] = rejected
    (out / "result.json").write_text(json.dumps(payload, indent=2, default=str))
    print(json.dumps(payload, default=str))


if __name__ == "__main__":
    main()
