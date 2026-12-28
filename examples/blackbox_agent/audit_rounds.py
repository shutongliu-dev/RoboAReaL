"""Verify the external LoRA publication chain and emit shareable, path-free receipts."""

import argparse
import json

from pathlib import Path
from roboareal.backends.publication import active_binding, read_binding, verify_weight
from roboareal.inference.episodes import episode_from_calls, trace_index


def read(path):
    return json.loads(path.read_text())


def audit(root, updates, sessions):
    registry = root / "registry"
    policy = read(root / "run.json")["initial"]
    verify_weight(policy)
    rounds = []
    seen = set()
    for folder in updates:
        result = read(folder / "result.json")
        (step,) = result["updates"]
        ranks = step["ranks"]
        published = read(folder / "run.json")["initial"]
        verify_weight(published)
        if (
            result["initial"] != policy
            or step["policy"] != policy["weight_sha256"]
            or step["revision"] != policy["revision"] + 1
            or step["lag"]
            or published["revision"] != step["revision"]
            or read_binding(registry, published["alias"]) != published
            or published["weight_sha256"] == policy["weight_sha256"]
            or {r["digest"] for r in ranks} != {published["weight_sha256"]}
            or {r["rank"] for r in ranks} != set(range(result["world"]))
            or step["context_loss"]
            or not step["tokens"]
            or sum(r["tokens"] for r in ranks) != step["tokens"]
        ):
            raise ValueError("Invalid update chain")
        group = read(folder.with_suffix(".json"))
        if group["policy"] != policy:
            raise ValueError("Unexpected behavior policy")
        episodes = []
        for row in group["episodes"]:
            if seen.intersection(row["turns"]):
                raise ValueError("Duplicate model call")
            seen.update(row["turns"])
            episodes.append({k: row[k] for k in ("agent", "reward", "moves", "distance_m", "image_counts")})
        rounds.append(dict(episodes=episodes, update=step))
        policy = published
    if active_binding(registry) != policy:
        raise ValueError("Inactive final weights")
    checks = {}
    for path in sessions:
        result = read(path / "result.json")
        agent = result["agent"]
        (reward,) = result["reward_records"]
        digest = result["session_digest"]
        row = episode_from_calls(
            trace_index(root / "traces", {digest}),
            binding=policy,
            session_digest=digest,
            identity=agent["session_id"],
            case=result["task"],
            reward=result["reward"],
            start_ns=agent["started_ns"],
            end_ns=agent["ended_ns"],
            terminal_ns=reward["time_ns"],
        )
        if (
            agent["exit_code"]
            or agent["timed_out"]
            or not any(row["image_counts"])
            or agent["name"] in checks
            or result["environment"] != "maniskill"
            or result["model"] != policy["alias"]
            or not result["steps"]
            or result["reward"] != float(result["distance_m"] <= result["tolerance"])
            or agent["started_ns"] <= rounds[-1]["update"]["optimizer_finished_ns"]
        ):
            raise ValueError("Invalid final rollout")
        checks[agent["name"]] = dict(
            model=result["model"],
            reward=result["reward"],
            distance_m=result["distance_m"],
            calls=len(row["turns"]),
            image_counts=row["image_counts"],
            seconds=result["wall_s"],
            tools=[e["tool"] for e in result["events"] if e["kind"] == "tool.call"],
        )
    return dict(rounds=rounds, final_sha256=policy["weight_sha256"], checks=checks)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--updates", required=True, nargs="+", type=Path)
    p.add_argument("--sessions", required=True, nargs="+", type=Path)
    args = p.parse_args()
    print(json.dumps(audit(args.root, args.updates, args.sessions), indent=2))
