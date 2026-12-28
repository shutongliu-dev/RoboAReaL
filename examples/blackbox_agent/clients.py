"""Register robot tools and launch external agents."""

import json
import os
from pathlib import Path
import sys
from threading import Lock
from types import SimpleNamespace

from roboareal.blackbox import AgentLaunchSpec

ROOT = Path(__file__).resolve().parents[2]
QWEN = os.environ.get("QWEN_CLI", "qwen")
NODE = os.environ.get("NODE_BIN", "node")
# Tasks select a client. Episode receipts carry the name of the launched program.
LAUNCH_NAMES = {"qwen-code": "qwen-code", "ura": "ura-codex", "minimal": "minimal-agent"}

# Qwen Code enables these outside tools.core. A robot episode only needs the
# tools exposed by the scoped MCP server.
_EXTRA_QWEN_TOOLS = [
    "agent",
    "enter_worktree",
    "exit_worktree",
    "get_goal",
    "list_agents",
    "record_artifact",
    "report_findings",
    "send_message",
    "skill",
    "task_stop",
    "update_goal",
]


def launch_spec(args, out, gateway_url, token, client_key, session_id, system, tools):
    generation = getattr(args, "agent_generation", None)
    if args.agent == "qwen-code":
        qwen_home = out / "qwen-home"
        qwen_home.mkdir(mode=0o700)
        settings = {
            "security": {"auth": {"selectedType": "openai"}},
            "model": {"name": args.model_name},
            "modelProviders": {
                "openai": [
                    {
                        "id": args.model_name,
                        "baseUrl": args.policy_url,
                        "envKey": "ROBOAREAL_QWEN_KEY",
                        "generationConfig": {
                            "contextWindowSize": 32768,
                            "modalities": {"image": True},
                            "maxRetries": 0,
                            "timeout": 180000,
                        },
                    }
                ]
            },
            "mcpServers": {
                "roboareal": {
                    "httpUrl": gateway_url + "/mcp",
                    "headers": {"Authorization": "Bearer " + token},
                    "includeTools": list(tools),
                    "timeout": args.timeout_s * 1000,
                    "trust": True,
                }
            },
            "tools": {
                "toolSearch": {"enabled": False},
                "core": ["mcp__roboareal__" + name for name in tools],
            },
            "telemetry": {"enabled": False},
        }
        if generation:
            config = settings["modelProviders"]["openai"][0]["generationConfig"]
            config.update(
                contextWindowSize=generation["context_window"],
                samplingParams=dict(max_tokens=generation["max_new_tokens"], temperature=1.0, top_p=1.0),
            )
            # Otherwise Qwen Code may issue a second, non-robot inference call
            # after the final answer, using a separate memory-writing agent.
            settings["memory"] = dict(
                enableManagedAutoMemory=False, enableManagedAutoDream=False, enableAutoSkill=False
            )
            settings["tools"]["exclude"] = _EXTRA_QWEN_TOOLS
        (qwen_home / "settings.json").write_text(json.dumps(settings, indent=2))
        system_path = out / "qwen-system.md"
        system_path.write_text(system, encoding="utf-8")
        cli = [NODE, QWEN] if "QWEN_CLI" in os.environ else [QWEN]
        command = [
            *cli,
            "--model",
            args.model_name,
            "--approval-mode",
            "default",
            "--allowed-mcp-server-names",
            "roboareal",
            "--max-session-turns",
            str(args.max_turns),
            "--output-format",
            "stream-json",
            "-p",
            args.task_text,
        ]
        env = {
            "QWEN_HOME": str(qwen_home),
            "QWEN_SYSTEM_MD": str(system_path),
            "QWEN_RUNTIME_DIR": str(out / "qwen-runtime"),
            "QWEN_CODE_DISABLE_TELEMETRY": "1",
            "ROBOAREAL_QWEN_KEY": client_key,
            "OPENAI_API_KEY": client_key,
            "OPENAI_BASE_URL": args.policy_url,
            "OPENAI_MODEL": args.model_name,
            "NO_PROXY": "127.0.0.1,localhost",
            "no_proxy": "127.0.0.1,localhost",
        }
    elif args.agent == "ura":
        command = [
            args.ura_python,
            str(ROOT / "examples/blackbox_agent/ura_codex_agent.py"),
            "--gateway-url",
            gateway_url,
            "--session-id",
            session_id,
            "--policy-url",
            args.policy_url,
            "--model",
            args.model_name,
            "--output",
            str(out / "ura-run"),
            "--timeout",
            str(int(args.timeout_s)),
            "--max-turns",
            str(args.max_turns),
            "--task",
            args.task_text.replace("finish_task", "finish"),
        ]
        if generation:
            command.extend(["--max-new-tokens", str(generation["max_new_tokens"])])
        env = {
            "ROBOAREAL_GATEWAY_TOKEN": token,
            "ROBOAREAL_AGENT_SYSTEM": system.replace("finish_task", "finish"),
            "PYTHONPATH": os.pathsep.join(
                filter(None, [args.ura_root, str(ROOT), os.environ.get("PYTHONPATH")])
            ),
            "OPENAI_API_KEY": client_key,
            "UNI_ROBOT_AGENT_API_KEY": client_key,
            "NO_PROXY": "127.0.0.1,localhost",
            "no_proxy": "127.0.0.1,localhost",
        }
    elif args.agent == "minimal":
        command = [sys.executable, str(ROOT / "examples/blackbox_agent/minimal_agent.py")]
        env = {"ROBOAREAL_GATEWAY_TOKEN": token}
    else:
        raise ValueError(f"Unsupported agent {args.agent}")
    return AgentLaunchSpec(
        LAUNCH_NAMES[args.agent], command, cwd=str(out / "scratch"), timeout_s=args.timeout_s, env=env
    )


def register_program_tools(episode, receipt, run, *, observe_help, program_help, finish_help):
    # Serialize reads and writes so a camera receipt reflects a complete program.
    lock = Lock()

    def observe(args, context):
        with lock:
            return receipt()

    def execute(args, context):
        with lock:
            return run(args.get("code"))

    def finish(args, context):
        with lock:
            episode.finish()
            return {"success": episode.observation["success"]}

    for name, handler, description, fields in [
        ("observe_robot", observe, observe_help, {}),
        ("run_program", execute, program_help, {"code": {"type": "string"}}),
        ("finish_task", finish, finish_help, {}),
    ]:
        episode.gateway.tools.register_local(
            name,
            handler,
            kind="environment",
            resources={"env": 1},
            description=description,
            input_schema=dict(
                type="object", properties=fields, required=list(fields), additionalProperties=False
            ),
        )


def launch_tool_agent(settings, episode, endpoints, system, task_text):
    args = SimpleNamespace(
        agent=episode.task["agent"],
        model_name=endpoints.model_name,
        policy_url=endpoints.model_url,
        timeout_s=settings.episode_timeout,
        max_turns=settings.turn_limit,
        agent_generation=getattr(settings, "agent_generation", None),
        task_text=task_text,
        ura_root=os.environ.get("URA_ROOT", ""),
        ura_python=os.environ.get("URA_PYTHON", sys.executable),
    )
    (episode.workspace / "scratch").mkdir()
    if args.agent == "qwen-code":
        episode.on_close((episode.workspace / "qwen-home" / "settings.json").unlink, missing_ok=True)
    return launch_spec(
        args,
        episode.workspace,
        endpoints.gateway_url,
        endpoints.gateway_key,
        endpoints.client_key,
        episode.session_id,
        system,
        episode.gateway.tools.tools,
    )


def validate_agent_result(episode):
    if episode.task["agent"] == "ura":
        result = json.loads((episode.workspace / "ura-run" / "result.json").read_text())
        if result["errors"]:
            raise OSError(f"Agent runtime error, see {episode.directory}")
        return result["result"]


def truncated(episode, process):
    """A documented turn cap is an outcome. A timeout or provider crash is not."""
    return (
        episode.task["agent"] == "qwen-code"
        and process.exit_code == 53
        and "Reached max session turns for this session."
        in Path(process.stderr_path).read_text(encoding="utf-8", errors="replace")
    )
