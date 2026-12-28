"""Stdlib HTTP front door for the agent-agnostic ResourceGateway.

Agents only need a URL (and optional bearer token). Chat/Responses traffic goes
to AReaL's OpenAI proxy; robotics resources use this gateway. The same service
also provides an MCP-style JSON-RPC endpoint (initialize, tools/list, tools/call).
"""

from __future__ import annotations

from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
from urllib.parse import urlparse


def separate_views(value):
    """Keep named JPEG views in insertion order, outside a tool's text metadata."""
    if not isinstance(value, dict):
        return value, []
    if isinstance(value.get("image"), str) and value["image"]:
        return {k: v for k, v in value.items() if k != "image"}, [value["image"]]
    views = value.get("images")
    if not (isinstance(views, dict) and views and all(isinstance(x, str) and x for x in views.values())):
        return value, []
    if "view_order" in value and value["view_order"] != list(views):
        raise ValueError("Image names disagree with declared view order")
    fields = {k: v for k, v in value.items() if k != "images"}
    return dict(fields, view_order=list(views)), list(views.values())


class GatewayHandler(BaseHTTPRequestHandler):
    server_version = "RoboAReaL-ResourceGateway/1"
    timeout = 30

    def log_message(self, *args):
        pass

    def _send(self, status, body):
        data = json.dumps(body, default=str).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _json(self):
        length = int(self.headers.get("Content-Length", "0"))
        if not length:
            return {}
        try:
            return json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON body: {exc}") from exc

    def _authorized(self):
        token = self.server.api_key
        if not token:
            return True
        expected = f"Bearer {token}"
        return self.headers.get("Authorization") == expected or self.headers.get("X-API-Key") == token

    def _dispatch(self, method, path, body):
        gateway = self.server.gateway
        parts = [p for p in path.split("/") if p]
        if self.server.tools_only:
            # An episode client can invoke registered tools but cannot set its
            # own reward or access simulator reset, snapshot and admin routes.
            if not (
                (method == "GET" and path in ("/health", "/v1/tools"))
                or (method == "POST" and (path == "/mcp" or parts[:2] == ["v1", "tools"]))
            ):
                raise KeyError("Route unavailable to a scoped tool client")
            sid = self.server.default_session_id
            if path == "/mcp":
                body = {**body, "params": {**(body.get("params") or {}), "session_id": sid}}
            else:
                body = {**body, "session_id": sid}
        if method == "GET" and path == "/health":
            return {"status": "ok", "sessions": gateway.sessions.stats()}
        if method == "GET" and path == "/v1/resources":
            return {"resources": [r.to_dict() for r in gateway.registry.list()]}
        if method == "GET" and path == "/v1/tools":
            return {"tools": gateway.tools.describe()}
        if method == "POST" and path == "/mcp":
            return self._mcp(gateway, body)
        if method == "POST" and parts[:2] == ["v1", "sessions"] and len(parts) == 2:
            session = gateway.open_agent_session(
                body.get("owner", "external-agent"),
                session_id=body.get("session_id"),
                policy=body.get("policy"),
                capabilities=body.get("capabilities"),
                metadata=body.get("metadata"),
            )
            return {"session": session.to_dict()}
        if parts[:2] == ["v1", "sessions"] and len(parts) >= 3:
            sid, action = parts[2], parts[3:]
            if method == "GET" and not action:
                return {"session": gateway.sessions.get(sid).to_dict()}
            if method == "POST" and action == ["reward"]:
                return gateway.reward(
                    sid,
                    body.get("value"),
                    interaction_id=body.get("interaction_id"),
                    breakdown=body.get("breakdown"),
                )
            if method == "POST" and action == ["finalize"]:
                return gateway.finalize_session(sid)
            if method == "GET" and action == ["trajectory"]:
                return gateway.trajectory(sid)
            if method == "POST" and action[:1] == ["environment"]:
                op = action[1] if len(action) > 1 else None
                env_id = gateway.sessions.get(sid).metadata.get("environment_session")
                if op == "open":
                    env_id, observation = gateway.open_environment(
                        body["profile"],
                        body.get("owner", gateway.sessions.get(sid).owner),
                        seed=body.get("seed"),
                        options=body.get("options"),
                        metadata=body.get("metadata"),
                        parent_agent=sid,
                    )
                    return {"environment_session": env_id, "observation": observation}
                if op == "reset":
                    return gateway.environments.reset(env_id, body["seed"], body.get("options"))
                if op == "observe":
                    return gateway.environments.observe(env_id)
                if op == "step":
                    return gateway.environments.step(env_id, body.get("action"))
                if op == "snapshot":
                    return {"state": gateway.environments.snapshot(env_id)}
                if op == "restore":
                    return {"result": gateway.environments.restore(env_id, body["state"])}
                if op == "close":
                    return {"closed": gateway.environments.close(env_id)}
            if method == "POST" and action == ["state", "snapshot"]:
                handle = gateway.snapshot(
                    sid,
                    agent_context=body.get("agent_context"),
                    controller_state=body.get("controller_state"),
                    rng=body.get("rng"),
                    tool_state=body.get("tool_state"),
                    observations=body.get("observations"),
                    pending_ops=body.get("pending_ops"),
                    complete=bool(body.get("complete", False)),
                )
                return {"handle": handle.to_dict()}
            if method == "POST" and action == ["state", "restore"]:
                bundle = gateway.restore(
                    sid, body["key"], require_complete=bool(body.get("require_complete", True))
                )
                return {
                    "restored": bundle.session_id,
                    "agent_context": bundle.agent_context,
                    "tool_state": bundle.tool_state,
                    "controller_state": bundle.controller_state,
                    "observations": bundle.observations,
                    "rng": bundle.rng,
                    "policy_revision": bundle.policy_revision,
                }
            if method == "POST" and action == ["state", "fork"]:
                child, obs = gateway.fork(
                    sid, body["session_id"], rng=body.get("rng"), complete=bool(body.get("complete", True))
                )
                return {"session": child.to_dict(), "observation": obs}
        if method == "POST" and parts[:2] == ["v1", "tools"]:
            if parts[2:] == ["call"]:
                name = body["name"]
            elif len(parts) == 4 and parts[3] == "call":
                name = parts[2]
            else:
                raise KeyError(f"No route for {method} {path}")
            return {
                "result": gateway.call_tool(
                    name, body.get("arguments", {}), session_id=body.get("session_id")
                )
            }
        if method == "POST" and parts[:2] == ["v1", "reward"]:
            return gateway.reward(
                body["session_id"],
                body.get("value"),
                interaction_id=body.get("interaction_id"),
                breakdown=body.get("breakdown"),
            )
        raise KeyError(f"No route for {method} {path}")

    def _mcp(self, gateway, body):
        method = body.get("method")
        request_id = body.get("id")
        if method == "notifications/initialized":
            return {}
        if method == "initialize":
            result = {
                "protocolVersion": "2025-06-18",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "roboareal-resource-gateway", "version": "1.0"},
            }
        elif method == "tools/list":
            result = {
                "tools": [
                    {"name": tool.name, "description": tool.description, "inputSchema": tool.input_schema}
                    for tool in gateway.tools.tools.values()
                ]
            }
        elif method == "tools/call":
            params = body.get("params", {})
            session_id = params.get("session_id") or self.server.default_session_id
            value = gateway.call_tool(params["name"], params.get("arguments", {}), session_id=session_id)
            meta, images = separate_views(value)
            result = {"content": [{"type": "text", "text": json.dumps(meta, default=str)}]}
            result["content"].extend(
                {"type": "image", "data": image, "mimeType": "image/jpeg"} for image in images
            )
            if isinstance(meta, dict):
                # Repeating encoded pixels in structured text can spill to disk in MCP clients.
                result["structuredContent"] = meta
        else:
            return {
                "jsonrpc": "2.0",
                "id": request_id,
                "error": {"code": -32601, "message": f"Unknown method: {method}"},
            }
        return {"jsonrpc": "2.0", "id": request_id, "result": result}

    def _handle(self, method):
        path = urlparse(self.path).path
        if not self._authorized():
            return self._send(401, {"error": "Unauthorized"})
        try:
            body = self._json() if method == "POST" else {}
            return self._send(200, self._dispatch(method, path, body))
        except KeyError as exc:
            return self._send(404, {"error": str(exc)})
        except (ValueError, TypeError, RuntimeError) as exc:
            return self._send(400, {"error": f"{type(exc).__name__}: {exc}"})
        except Exception as exc:  # keep HTTP boundary alive, include cause class
            return self._send(500, {"error": f"{type(exc).__name__}: {exc}"})

    def do_GET(self):
        self._handle("GET")

    def do_POST(self):
        self._handle("POST")


@contextmanager
def serve_gateway(
    gateway, *, host="127.0.0.1", port=0, api_key=None, default_session_id=None, tools_only=False
):
    """Run the HTTP ResourceGateway in a daemon thread; yields (server, url)."""
    if tools_only and (not api_key or not default_session_id):
        raise ValueError("A scoped tool gateway needs a key and session")
    server = ThreadingHTTPServer((host, port), GatewayHandler)
    server.tools_only = tools_only
    # Drain outstanding HTTP handlers before a pooled simulator can be reset.
    server.daemon_threads = False
    server.gateway = gateway
    server.api_key = api_key
    server.default_session_id = default_session_id
    thread = threading.Thread(
        target=server.serve_forever, args=(0.025,), name="roboareal-gateway", daemon=True
    )
    thread.start()
    try:
        yield server, f"http://{host}:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
