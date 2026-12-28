"""Native LIBERO client limits, with an opt-in real Qwen Code loopback test."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from threading import Thread
from types import SimpleNamespace
import unittest

from examples.blackbox_agent.clients import launch_spec


def launch(folder, agent, url, generation):
    args = SimpleNamespace(
        agent=agent,
        model_name="test-policy",
        policy_url=url + "/v1",
        timeout_s=25,
        max_turns=3,
        task_text="Say OK.",
        ura_python=sys.executable,
        ura_root="",
        agent_generation=generation,
    )
    (folder / "scratch").mkdir()
    return launch_spec(
        args, folder, url, "local-test", "local-test", "test", "You are a robot assistant.", ["finish_task"]
    )


class NativeClientTests(unittest.TestCase):
    def test_only_native_clients_override_their_defaults(self):
        for native in (True, False):
            generation = dict(max_new_tokens=193, context_window=8192) if native else None
            with self.subTest(native=native), tempfile.TemporaryDirectory() as tmp:
                folder = Path(tmp)
                launch(folder, "qwen-code", "http://127.0.0.1", generation)
                settings = json.loads((folder / "qwen-home/settings.json").read_text())
                config = settings["modelProviders"]["openai"][0]["generationConfig"]
                if native:
                    self.assertEqual(config["contextWindowSize"], 8192)
                    self.assertEqual(config["samplingParams"], dict(max_tokens=193, temperature=1, top_p=1))
                    self.assertFalse(settings["memory"]["enableManagedAutoMemory"])
                    self.assertIn("agent", settings["tools"]["exclude"])
                else:
                    self.assertEqual(config["contextWindowSize"], 32768)
                    self.assertNotIn("samplingParams", config)
                    self.assertNotIn("memory", settings)
            with tempfile.TemporaryDirectory() as tmp:
                command = launch(Path(tmp), "ura", "http://127.0.0.1", generation).command
                self.assertEqual("--max-new-tokens" in command, native)
                if native:
                    self.assertEqual(command[command.index("--max-new-tokens") + 1], "193")

    @unittest.skipUnless(os.getenv("ROBOAREAL_TEST_QWEN"), "requires the Qwen Code CLI")
    def test_actual_qwen_request_has_one_scoped_call_and_no_memory_agent(self):
        calls = []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                self.send_error(405)

            def do_POST(self):
                request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if self.path == "/mcp":
                    if "id" not in request:
                        self.send_response(202)
                        self.end_headers()
                        return
                    result = {}
                    if request["method"] == "initialize":
                        result = dict(
                            protocolVersion=request["params"]["protocolVersion"],
                            serverInfo=dict(name="test", version="1.0"),
                            capabilities=dict(tools={}),
                        )
                    elif request["method"] == "tools/list":
                        result = dict(
                            tools=[
                                dict(
                                    name="finish_task",
                                    description="Finish",
                                    inputSchema=dict(type="object", properties={}),
                                )
                            ]
                        )
                    data = json.dumps(dict(jsonrpc="2.0", id=request["id"], result=result))
                    kind = "application/json"
                elif self.path == "/v1/chat/completions":
                    calls.append(request)
                    chunks = [
                        dict(
                            id="chatcmpl-test",
                            object="chat.completion.chunk",
                            model=request["model"],
                            created=1,
                            choices=[dict(index=0, delta=delta, finish_reason=stop)],
                        )
                        for delta, stop in [(dict(role="assistant", content="OK"), None), ({}, "stop")]
                    ]
                    data = (
                        "".join("data: " + json.dumps(chunk) + "\n\n" for chunk in chunks)
                        + "data: [DONE]\n\n"
                    )
                    kind = "text/event-stream"
                else:
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(data.encode())))
                self.end_headers()
                self.wfile.write(data.encode())

        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as http, tempfile.TemporaryDirectory() as tmp:
            url = f"http://127.0.0.1:{http.server_port}"
            spec = launch(Path(tmp), "qwen-code", url, dict(max_new_tokens=193, context_window=24576))
            thread = Thread(target=http.serve_forever, daemon=True)
            thread.start()
            try:
                subprocess.run(
                    spec.command,
                    env=dict(os.environ, **spec.env, HOME=tmp),
                    cwd=spec.cwd,
                    capture_output=True,
                    check=True,
                    timeout=35,
                )
            finally:
                http.shutdown()
                thread.join()
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["max_tokens"], 193)
        self.assertEqual(calls[0]["temperature"], 1)
        self.assertEqual(calls[0]["top_p"], 1)
        self.assertEqual([t["function"]["name"] for t in calls[0]["tools"]], ["mcp__roboareal__finish_task"])
