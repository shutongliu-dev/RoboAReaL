"""Check archived training actions, terminal flags and rewards outside the timed replay."""

import argparse
import json
from pathlib import Path

from recipes.libero.replay import load_groups
from roboareal.simulation.controls import is_chunk, requested_view
from roboareal.states import digest


def commands(path):
    events = [json.loads(line) for line in path.read_bytes().splitlines()]
    if [e["seq"] for e in events] != list(range(1, len(events) + 1)):
        raise ValueError("Incomplete gateway log")
    (reset,) = [e for e in events if e["kind"] == "environment.prefix"]
    result = []
    for event in events[reset["seq"] :]:
        if event["kind"] != "environment.step":
            continue
        if event["session_id"] != reset["session_id"]:
            raise ValueError("Step belongs to another world")
        action = event["action"]
        requested_view(action)
        controls = action["controls"] if is_chunk(action) else action
        result.append((controls, event["terminal"], event["reward"]))
    return result


def historical(run):
    result = {}
    files = sorted((run / "groups").glob("*/rollouts.json"))
    for i, path in enumerate(files):
        original = json.loads(path.read_bytes())
        for j, row in enumerate(original["episodes"]):
            trace = (path.parent / row["identity"] / "gateway/resource-trace.jsonl").resolve()
            if not trace.is_relative_to(path.parent.resolve()):
                raise ValueError("Invalid trace location")
            steps = commands(trace)
            end = steps[-1][1:] if steps else (False, 0.0)
            if len(steps) != len(row["metrics"]["actions"]) or end != (
                row["metrics"]["terminal"],
                row["reward"],
            ):
                raise ValueError("Historical commands disagree with the rollout")
            result[f"g{i}-w{j}"] = steps
    return result


def audit(run, study):
    summary = json.loads((study / "summary.json").read_bytes())
    groups = load_groups(run, layout="recorded")
    if digest(dict(groups=groups, layout="recorded")) != summary["workload"]:
        raise ValueError("Expected the entire recorded workload")
    original = historical(run)
    expected = digest(original)
    checks = {}
    for trial, order in enumerate(summary["orders"]):
        for arm in order:
            name = f"r{trial}-{arm}"
            observed = {key: commands(study / name / key / "resource-trace.jsonl") for key in original}
            checks[name] = digest(observed)
            if checks[name] != expected:
                bad = next(key for key in original if digest(original[key]) != digest(observed[key]))
                raise ValueError(f"Command, terminal or reward mismatch in {name}/{bad}")
    return dict(
        workload=summary["workload"],
        episodes=len(original),
        commands=sum(map(len, original.values())),
        requested_controls=sum(len(c) for seq in original.values() for c, _, _ in seq),
        executed_controls=sum(e["steps"] for g in groups for e in g["episodes"]),
        training=expected,
        replays=checks,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("study", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.run, args.study), indent=2))
