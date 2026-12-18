"""Common workload and simulator lifecycle for LIBERO command replay."""

import json
from concurrent.futures import ThreadPoolExecutor
from itertools import islice

from examples.blackbox_agent.libero_transfer import COMMANDS, TASK

from .program_trace import recover_lengths

EPISODE_FIELDS = frozenset({"agent", "seed", "offset", "actions", "success", "steps"})


def choices(run, *, recover=False):
    """Export just the task and executed command sequence. Exclude prompts and traces."""
    for path in sorted((run / "groups").glob("*/rollouts.json")):
        group = json.loads(path.read_bytes())
        episodes = []
        for row in group["episodes"]:
            task = json.loads(row["case"])
            if task.get("task", TASK) != TASK:
                raise ValueError("Expected a LIBERO Spatial table-center transfer run")
            metrics = row["metrics"]
            episode = dict(
                agent=task["agent"],
                seed=task["seed"],
                offset=task["offset"],
                actions=metrics["actions"],
                success=metrics["success"],
                steps=metrics["physics_steps"],
            )
            if "program_lengths" in metrics:
                episode["program_lengths"] = metrics["program_lengths"]
            elif recover:
                episode["program_lengths"] = recover_lengths(path.parent, row)
            episodes.append(episode)
        yield dict(group=group["group"], episodes=episodes)


def programs(task, layout):
    """Rebuild the tool calls without changing the original command order."""
    actions = task["actions"]
    if not isinstance(actions, list) or any(not isinstance(a, str) or a not in COMMANDS for a in actions):
        raise ValueError("Invalid logged program")
    if layout == "recorded":
        lengths = task.get("program_lengths")
        if (
            not isinstance(lengths, list)
            or any(type(n) is not int or n not in (1, 2) for n in lengths)
            or sum(lengths) != len(actions)
        ):
            raise ValueError("This log lacks valid program_lengths. Choose singles or synthetic pairs.")
    elif layout in ("singles", "pairs"):
        width = {"singles": 1, "pairs": 2}[layout]
        lengths = [min(width, len(actions) - i) for i in range(0, len(actions), width)]
    else:
        raise ValueError(f"Unknown program layout {layout!r}")
    result = []
    start = 0
    for length in lengths:
        result.append("\n".join(f"{cmd}()" for cmd in actions[start : start + length]))
        start += length
    return result


def load_groups(source, *, limit=None, layout="singles"):
    """Validate the entire selected workload before launching any simulators."""
    if source.is_dir():
        groups = list(islice(choices(source, recover=layout == "recorded"), limit))
    else:
        groups = json.loads(source.read_bytes())
        if not isinstance(groups, list):
            raise ValueError("Expected a list of rollout groups")
        groups = groups[:limit]
    if not groups:
        raise ValueError("Expected at least one nonempty group")
    width = None
    for group in groups:
        episodes = group.get("episodes") if isinstance(group, dict) else None
        if not isinstance(episodes, list) or not episodes:
            raise ValueError("Expected a nonempty episode list in every group")
        if width is None:
            width = len(episodes)
        if len(episodes) != width:
            raise ValueError("Select full groups of equal size")
        for task in episodes:
            if not isinstance(task, dict) or not EPISODE_FIELDS.issubset(task):
                raise ValueError("Incomplete logged episode")
            programs(task, layout)
    return groups


def launch_workers(stack, adapter, devices, width):
    """Assign devices round-robin and own all successes, even on partial failure."""
    with ThreadPoolExecutor(max_workers=width) as pool:
        launches = [pool.submit(adapter.environment, i, devices[i % len(devices)]) for i in range(width)]
    for job in launches:
        if job.exception() is None:
            stack.callback(job.result().close)
    return [job.result() for job in launches]
