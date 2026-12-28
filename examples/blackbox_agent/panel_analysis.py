"""Pair saved external manipulator evaluations by physical case and agent.

Export counts and action sequences without model messages, image data, session
identifiers, or host-specific paths. This is an analysis step, never a group filter.
"""

import argparse
from collections import Counter
from pathlib import Path
import json

from roboareal.backends.journal import read_json
from roboareal.backends.publication import store_json


def actions(rows):
    summary = {}
    for task in sorted({r["task"] for r in rows}):
        selected = [r for r in rows if r["task"] == task]
        stats = Counter()
        for row in selected:
            chosen = set(row["actions"]) & {"push", "pull"}
            stats["+".join(sorted(chosen)) or "neither"] += 1
        summary[task] = dict(
            episodes=len(selected), hits=sum(r["success"] for r in selected), directions=dict(stats)
        )
    return summary


def observation(path):
    row = read_json(path)
    case = json.loads(row["case"])
    metrics = row["metrics"]
    return dict(
        agent=row["agent"],
        task=case["task"],
        stage=case["stage"],
        seed=case["seed"],
        success=metrics["success"],
        actions=metrics["actions"],
        truncated=metrics["truncated"],
        version=row["policy_version"],
        calls=len(row["turns"]),
        images=sum(row["image_counts"]),
    )


def collect(panels):
    index = {}
    for path in panels:
        for entry in read_json(path / "evaluation.json"):
            step = entry["step"]
            directory = path / f"step-{step}"
            records = {}
            for record in directory.glob("case-*.json"):
                saved = read_json(record)
                row = observation(directory / saved["episode"] / "episode.json")
                key = (row["task"], row["stage"], row["seed"], row["agent"])
                if (
                    key in records
                    or saved["digest"] != entry["digest"]
                    or row["version"] != entry["digest"][:16]
                    or row["success"] != saved["success"]
                ):
                    raise ValueError("Duplicate or mismatched case")
                records[key] = row
            if (
                len(records) != entry["n"]
                or sum(r["success"] for r in records.values()) != entry["hits"]
                or step in index
            ):
                raise ValueError("Panel summary or step mismatch")
            index[step] = records
    reference = index[0]
    stats = []
    for step in sorted(index):
        records = index[step]
        if records.keys() != reference.keys():
            raise ValueError("Cannot compare panels with different tasks")
        stats.append(
            dict(
                step=step,
                tasks=actions(records.values()),
                gained=sum(records[k]["success"] > v["success"] for k, v in reference.items()),
                lost=sum(records[k]["success"] < v["success"] for k, v in reference.items()),
                truncated=sum(r["truncated"] for r in records.values()),
                cases=[records[k] for k in sorted(records)],
            )
        )
    return stats


def main():
    opts = argparse.ArgumentParser(description=__doc__)
    opts.add_argument("run", type=Path)
    opts.add_argument("output", type=Path)
    opts.add_argument("panels", type=Path, nargs="+")
    args = opts.parse_args()
    stats = collect(args.panels)
    records = []
    for group in sorted((args.run / "groups").glob("*/rollouts.json")):
        for ep in read_json(group)["episodes"]:
            records.append(observation(group.parent / ep["identity"] / "episode.json"))
    if not records or set(r["seed"] for r in records).intersection(r["seed"] for r in stats[0]["cases"]):
        raise ValueError("Empty training set or seed overlap")
    store_json(args.output, dict(training=actions(records), panels=stats))


if __name__ == "__main__":
    main()
