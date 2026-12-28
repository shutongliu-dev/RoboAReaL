"""Limit the URA Codex adapter to the tools registered for one robot episode."""

from __future__ import annotations

import json


_SERVER = "mcp__uni_robot_agent"
REJECT_CALL = "reject_unavailable_robot_tool"


class RobotTools:
    """Keep the SDK's tool routing intact and check generated calls before dispatch."""

    def __init__(self, names):
        self.names = frozenset(names)
        if REJECT_CALL in self.names:
            raise ValueError("Reserved robot tool name")
        self.wire_names = frozenset(f"{_SERVER}__{name}" for name in self.names)

    def _declarations(self, tools):
        # Codex can declare tools as individual functions or under a namespace.
        for tool in tools:
            if tool.get("type") == "namespace" and tool.get("name") == _SERVER:
                functions = [
                    item
                    for item in tool.get("tools", ())
                    if item.get("type") == "function" and item.get("name") in self.names
                ]
                if functions:
                    yield dict(tool, tools=functions)
            elif tool.get("type") == "function" and tool.get("name") in self.wire_names:
                yield tool

    def request(self, request):
        """Filter both the initial declarations and tools added in the conversation."""
        scoped = dict(request, tools=list(self._declarations(request.get("tools", ()))))
        if isinstance(request.get("input"), list):
            scoped["input"] = [
                dict(item, tools=list(self._declarations(item.get("tools", ()))))
                if isinstance(item, dict) and item.get("type") == "additional_tools"
                else item
                for item in request["input"]
            ]
        return scoped

    def bind(self, encoded):
        """Verify the exact Chat Completions names after URA converts the request."""
        names = [tool["function"]["name"] for tool in encoded.body.get("tools", ())]
        if not names or not set(names) <= self.wire_names or len(names) != len(set(names)):
            raise ValueError("Expected only the episode's robot MCP tools")
        encoded.decode_state["robot_tools"] = tuple(names)

    @staticmethod
    def response_routes(response, decode_state):
        """Route invented functions to a local denial without changing training tokens.

        URA restores SDK names only in the client view. Keep the original Chat
        response and training view intact, including rejected policy decisions.
        """
        allowed = decode_state["robot_tools"]
        routes = dict(decode_state["routes"])
        for choice in json.loads(response)["choices"]:
            message = choice["message"]
            if message.get("function_call"):
                raise ValueError("Unexpected legacy function call")
            for call in message.get("tool_calls") or ():
                if call.get("type") != "function":
                    raise ValueError("Expected a function call")
                name = call["function"]["name"]
                if name not in allowed:
                    routes[name] = dict(type="function", namespace=_SERVER, name=REJECT_CALL)
        return dict(decode_state, routes=routes)
