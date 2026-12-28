#!/usr/bin/env python3
"""Reach a target through the HTTP gateway using only the Python standard library."""

import json
import math
import os
from urllib.request import Request, urlopen


def call(gateway, path, body=None):
    url = gateway.rstrip("/") + path
    headers = {"Content-Type": "application/json"}
    token = os.environ.get("ROBOAREAL_GATEWAY_TOKEN")
    if token:
        headers["Authorization"] = "Bearer " + token
    data = None if body is None else json.dumps(body).encode()
    req = Request(url, data=data, headers=headers, method="GET" if body is None else "POST")
    with urlopen(req, timeout=120) as response:
        return json.load(response)


def main():
    gateway = os.environ["ROBOAREAL_GATEWAY_URL"]
    session = os.environ["ROBOAREAL_SESSION_ID"]

    def tool(name, arguments):
        return call(gateway, f"/v1/tools/{name}/call", {"arguments": arguments, "session_id": session})[
            "result"
        ]

    state = tool("observe_robot", {})
    for _ in range(12):
        target = state["fixture"]
        tcp = state["tcp"]
        distance = math.dist(tcp, target)
        if distance <= 0.025:
            break
        step = [tcp[i] + (target[i] - tcp[i]) * min(1.0, 0.12 / distance) for i in range(3)]
        observation = tool("move_robot", {"target": step, "speed": 0.8, "steps": 1})
        if "error" in observation:
            break
        state = observation
    reached = math.dist(state["tcp"], state["fixture"]) <= 0.025
    result = tool("finish_task", {"success": reached, "reason": "minimal example"})
    print(json.dumps({"observed": state, "finish": result}, indent=2))


if __name__ == "__main__":
    main()
