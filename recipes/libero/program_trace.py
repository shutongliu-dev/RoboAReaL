"""Recover executed program lengths from legacy LIBERO gateway receipts."""

import json
from pathlib import Path

from examples.blackbox_agent.libero_transfer import COMMAND_STEPS
from roboareal.simulation.controls import is_chunk, requested_view


def _read(group, identity):
    if (
        not isinstance(identity, str)
        or not identity
        or identity in (".", "..")
        or Path(identity).name != identity
    ):
        raise ValueError("Expected a local episode identity to recover program_lengths")
    path = (group / identity / "gateway" / "resource-trace.jsonl").resolve()
    if not path.is_relative_to(group.resolve()) or not path.is_file():
        raise ValueError("Missing the episode gateway trace required to recover program_lengths")
    with path.open(encoding="utf-8") as stream:
        events = [json.loads(line) for line in stream]
    if any(
        not isinstance(event, dict) or type(event.get("seq")) is not int or event["seq"] != i
        for i, event in enumerate(events, 1)
    ):
        raise ValueError("Missing or unordered gateway receipts")
    return events


def _interval(event):
    start, end = event.get("started_ns"), event.get("ended_ns")
    if type(start) is not int or type(end) is not int or not 0 <= start <= end:
        raise ValueError("Missing or invalid execution interval")
    return start, end


def _programs(events, episode, prefix):
    tools = [event for event in events if event["kind"] == "tool.call"]
    if [tool["tool"] for tool in tools] != episode["tool_calls"] or any(
        tool["session_id"] != episode["identity"] or tool["seq"] <= prefix["seq"] for tool in tools
    ):
        raise ValueError("Gateway calls disagree with the episode")
    calls = [tool for tool in tools if tool["tool"] == "run_program"]
    previous = 0
    for call in calls:
        start, end = _interval(call)
        if call["ok"] is not True or start < previous:
            raise ValueError("Cannot recover failed or overlapping programs")
        previous = end
    return calls


def _steps(events, episode, prefix):
    world = prefix["session_id"]
    bindings = [event for event in events if event["kind"] == "session.bind"]
    if (
        len(bindings) != 1
        or bindings[0]["session_id"] != episode["identity"]
        or bindings[0]["environment_session"] != world
        or bindings[0]["seq"] >= prefix["seq"]
    ):
        raise ValueError("Expected one bound LIBERO world")
    steps = [
        event for event in events if event["kind"] == "environment.step" and event["seq"] > prefix["seq"]
    ]
    # In this recipe every command has a fixed requested length. The final
    # command may terminate early, so check the request, not the executed count.
    for step, command in zip(steps, episode["metrics"]["actions"], strict=True):
        if step["session_id"] != world or command not in COMMAND_STEPS:
            raise ValueError("Inconsistent LIBERO world or command")
        requested = step["action"]
        if is_chunk(requested):
            requested_view(requested)
            requested = requested["controls"]
        if not isinstance(requested, list) or len(requested) != COMMAND_STEPS[command]:
            raise ValueError("Gateway controls disagree with the logged command")
    return steps


def recover_lengths(group, episode):
    """Join each post-prefix motion to exactly one completed program. Never infer pairs."""
    events = _read(group, episode.get("identity"))
    prefixes = [event for event in events if event["kind"] == "environment.prefix"]
    if len(prefixes) != 1:
        raise ValueError("Expected a single completed reset prefix")
    calls = _programs(events, episode, prefixes[0])
    steps = _steps(events, episode, prefixes[0])
    lengths = [0] * len(calls)
    previous = -1
    for step in steps:
        start, end = _interval(step)
        owners = [
            i
            for i, call in enumerate(calls)
            if call["started_ns"] <= start and end <= call["ended_ns"] and step["seq"] < call["seq"]
        ]
        if len(owners) != 1 or owners[0] < previous:
            raise ValueError("Cannot uniquely assign an executed command to its program")
        previous = owners[0]
        lengths[previous] += 1
        if lengths[previous] > 2:
            raise ValueError("Unexpected third command in a LIBERO program")
    # Invalid agent syntax and attempts after termination do not move the arm.
    return [length for length in lengths if length]
