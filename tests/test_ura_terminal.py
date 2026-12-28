"""Run the real URA launcher with loopback action and policy endpoints."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from examples.blackbox_agent.libero_transfer import BowlTransfer
from examples.blackbox_agent.ura_tools import REJECT_CALL, RobotTools


class ToolScopeTests(unittest.TestCase):
    def test_nested_flat_and_late_declarations_share_one_scope(self):
        scope = RobotTools(["observe_robot", "finish"])
        observe = dict(type="function", name="observe_robot")
        unrelated = dict(type="function", name="other")
        namespace = dict(type="namespace", name="mcp__uni_robot_agent", tools=[unrelated, observe])
        finish = dict(type="function", name="mcp__uni_robot_agent__finish")
        request = dict(
            tools=[unrelated, namespace, dict(namespace, name="other"), dict(type="web_search")],
            input=[dict(type="message"), dict(type="additional_tools", tools=[finish, unrelated])],
        )
        filtered = scope.request(request)
        self.assertEqual(filtered["tools"], [dict(namespace, tools=[observe])])
        self.assertEqual(filtered["input"][1]["tools"], [finish])
        self.assertEqual(namespace["tools"], [unrelated, observe])
        self.assertEqual(len(request["input"][1]["tools"]), 2)

    def test_only_declared_wire_names_can_be_returned(self):
        scope = RobotTools(["observe_robot", "finish"])
        allowed = "mcp__uni_robot_agent__finish"
        tool = dict(type="function", function=dict(name=allowed))
        original = dict(type="function", name="finish", namespace="mcp__uni_robot_agent")
        encoded = SimpleNamespace(body=dict(tools=[tool]), decode_state=dict(routes={allowed: original}))
        scope.bind(encoded)

        def check(message):
            response = json.dumps(dict(choices=[dict(message=message)])).encode()
            return scope.response_routes(response, encoded.decode_state)["routes"]

        check(dict(content="done", tool_calls=None))
        check(dict(tool_calls=[tool]))
        for name in (
            "finish",
            "mcp__uni_robot_agent__observe_robot",
            "multi_agent_v1__spawn_agent",
            "exec_command",
            "mcp__other__finish",
        ):
            with self.subTest(name=name):
                routes = check(dict(tool_calls=[tool, dict(type="function", function=dict(name=name))]))
                self.assertEqual(routes[allowed], original)
                self.assertEqual(
                    routes[name], dict(type="function", name=REJECT_CALL, namespace="mcp__uni_robot_agent")
                )
                self.assertNotIn(name, encoded.decode_state["routes"])
        with self.assertRaises(ValueError):
            RobotTools([REJECT_CALL])
        with self.assertRaises(ValueError):
            check(dict(function_call=dict(name="other")))
        for tools in ([], [tool, tool], [dict(type="function", function=dict(name="other"))]):
            encoded.body["tools"] = tools
            with self.assertRaises(ValueError):
                scope.bind(encoded)


class AdapterTests(unittest.TestCase):
    def test_runtime_failures_are_not_policy_outcomes(self):
        adapter = BowlTransfer(None, dict(data=".", python=sys.executable, stop_ura_on_terminal=True))
        for success in (True, False):
            episode = SimpleNamespace(
                task={"agent": "ura"},
                directory="test",
                metrics={"initial_steps": 2},
                observation=dict(terminated=False, success=success, step=3),
            )
            for result in (
                None,
                {},
                dict(stop_reason=None, error="provider failure"),
                dict(stop_reason="interrupted"),
                dict(stop_reason="wall_time_limit"),
                dict(stop_reason="max_turns", error="provider failure"),
                dict(stop_reason=None, error="TransportClosedError: closed"),
            ):
                with (
                    self.subTest(result=result, success=success),
                    patch(
                        "examples.blackbox_agent.libero_transfer.validate_agent_result", return_value=result
                    ),
                    self.assertRaises(OSError),
                ):
                    adapter.reward(episode, None)
            for reason in (None, "max_turns"):
                with patch(
                    "examples.blackbox_agent.libero_transfer.validate_agent_result",
                    return_value=dict(stop_reason=reason, error=None),
                ):
                    self.assertEqual(adapter.reward(episode, None), float(success))
            self.assertTrue(episode.metrics["truncated"])

    def test_stop_requires_simulator_confirmation_and_keeps_reward(self):
        adapter = BowlTransfer(None, dict(data=".", python=sys.executable, stop_ura_on_terminal=True))
        episode = SimpleNamespace(
            task={"agent": "ura"},
            directory="test",
            metrics={"initial_steps": 2},
            observation=dict(terminated=False, success=False, step=3),
        )
        result = dict(
            stop_reason="environment_terminal", error="TransportClosedError: closed", rejected_tool_calls=2
        )
        with patch("examples.blackbox_agent.libero_transfer.validate_agent_result", return_value=result):
            with self.assertRaisesRegex(ValueError, "confirmation"):
                adapter.reward(episode, None)
            episode.observation["terminated"] = True
            self.assertEqual(adapter.reward(episode, None), 0.0)
            self.assertTrue(episode.metrics["ura_transport_closed"])
            self.assertEqual(episode.metrics["ura_rejected_tool_calls"], 2)
            episode.observation["success"] = True
            self.assertEqual(adapter.reward(episode, None), 1.0)
            result["error"] = "provider failure"
            with self.assertRaises(OSError):
                adapter.reward(episode, None)

    def test_only_enabled_ura_launches_opt_in(self):
        for enabled, agent in ((True, "ura"), (False, "ura"), (True, "qwen-code")):
            adapter = BowlTransfer(None, dict(data=".", python=sys.executable, stop_ura_on_terminal=enabled))
            with patch(
                "examples.blackbox_agent.libero_transfer.launch_tool_agent",
                return_value=SimpleNamespace(command=["agent"]),
            ):
                spec = adapter.agent(SimpleNamespace(task=dict(agent=agent)), None)
                self.assertEqual("--stop-on-terminal" in spec.command, enabled and agent == "ura")


@unittest.skipUnless(os.getenv("ROBOAREAL_TEST_URA"), "requires URA and Codex SDK")
class TerminalTests(unittest.TestCase):
    def run_agent(self, enabled, finish=False, fail_first=False, invalid_call=False):
        requests, actions = [], []
        tool = "finish_task" if finish else "run_program"

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def reply(self, **body):
                data = json.dumps(body).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                self.reply(
                    tools=[dict(name=tool, description="Act", inputSchema=dict(type="object", properties={}))]
                )

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if self.path.endswith(f"/{tool}/call"):
                    actions.append(body["session_id"])
                    # Success alone must not stop the session. A terminal loss must.
                    self.reply(
                        result=dict(success=False)
                        if finish
                        else dict(success=len(actions) == 1, terminated=len(actions) == 2)
                    )
                    return
                requests.append(body)
                turn = len(requests)
                if fail_first and turn == 1:
                    self.send_error(503, "Unavailable")
                    return
                message = dict(role="assistant", content="done")
                if invalid_call and turn == 1:
                    message.update(
                        content=None,
                        tool_calls=[
                            dict(
                                id="bad",
                                type="function",
                                function=dict(name="unlisted_robot_tool", arguments="{}"),
                            )
                        ],
                    )
                elif turn <= (1 if finish else 2) + int(invalid_call):
                    name = next(
                        t["function"]["name"]
                        for t in body["tools"]
                        if t.get("function", {}).get("name", "").endswith("finish" if finish else tool)
                    )
                    call = dict(id=f"call_{turn}", type="function", function=dict(name=name, arguments="{}"))
                    message.update(content=None, tool_calls=[call])
                self.reply(
                    id=f"test{turn}",
                    object="chat.completion",
                    created=1,
                    model=body["model"],
                    choices=[
                        dict(
                            index=0,
                            message=message,
                            finish_reason="tool_calls" if "tool_calls" in message else "stop",
                        )
                    ],
                    usage=dict(prompt_tokens=10, completion_tokens=10, total_tokens=20),
                )

        root = Path(__file__).resolve().parents[1]
        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as http, TemporaryDirectory() as tmp:
            url = f"http://127.0.0.1:{http.server_port}"
            thread = Thread(target=http.serve_forever, daemon=True)
            thread.start()
            try:
                args = [
                    os.environ.get("URA_PYTHON", sys.executable),
                    str(root / "examples/blackbox_agent/ura_codex_agent.py"),
                    "--gateway-url",
                    url,
                    "--policy-url",
                    url + "/v1",
                    "--session-id",
                    "test",
                    "--output",
                    str(Path(tmp) / "out"),
                    "--timeout",
                    "25",
                    "--model",
                    "test",
                ]
                if enabled:
                    args.extend(["--stop-on-terminal", "--max-new-tokens", "127"])
                env = dict(
                    os.environ,
                    OPENAI_API_KEY="test",
                    ROBOAREAL_GATEWAY_TOKEN="test",
                    NO_PROXY="127.0.0.1,localhost",
                    no_proxy="127.0.0.1,localhost",
                )
                env["PYTHONPATH"] = os.pathsep.join(
                    filter(None, [str(root), env.get("URA_ROOT"), env.get("PYTHONPATH")])
                )
                subprocess.run(args, cwd=tmp, env=env, check=True, timeout=45, stdout=subprocess.DEVNULL)
                result = json.loads((Path(tmp) / "out/result.json").read_bytes())
            finally:
                http.shutdown()
                thread.join()
        self.assertTrue(requests)
        expected = "mcp__uni_robot_agent__" + ("finish" if finish else tool)
        for request in requests:
            self.assertEqual([t["function"]["name"] for t in request["tools"]], [expected])
        if fail_first:
            self.assertIn("Incomplete or retried URA policy request", result["errors"])
            return
        self.assertFalse(result["errors"])
        self.assertEqual(actions, ["test"] if finish else ["test", "test"])
        self.assertEqual(len(requests), len(actions) + int(not enabled) + int(invalid_call))
        self.assertEqual(result["result"]["rejected_tool_calls"], int(invalid_call))
        if invalid_call:
            self.assertIn("Tool unavailable", str(requests[1]["messages"]))
        self.assertEqual({r["max_tokens"] for r in requests}, {127 if enabled else 1024})
        if enabled:
            self.assertTrue(all(r["temperature"] == r["top_p"] == 1 for r in requests))
            self.assertEqual(
                result["result"]["stop_reason"], "agent_finished" if finish else "environment_terminal"
            )
            error = result["result"]["error"]
            self.assertTrue(not error or error.startswith("TransportClosedError:"), error)

    def test_agent_declared_finish(self):
        self.run_agent(True, finish=True)

    def test_stop_after_terminal_action(self):
        self.run_agent(True)

    def test_default_keeps_final_response(self):
        self.run_agent(False)

    def test_provider_failure_invalidates_the_episode_even_if_retried(self):
        self.run_agent(True, fail_first=True)

    def test_unknown_function_returns_a_local_denial_before_normal_robot_actions(self):
        self.run_agent(True, invalid_call=True)
