"""Export completed fixture-reaching sessions for the native AReaL actor."""

import argparse
import json
from pathlib import Path

from roboareal.backends.publication import store_json
from roboareal.inference.episodes import episode_from_calls, trace_index


def export(results, traces, policy):
    sessions = {r["session_digest"] for r in results}
    if not sessions or len(sessions) != len(results):
        raise ValueError("A session may only be used once")
    calls = list(trace_index(traces, sessions))
    episodes = []
    for result in results:
        agent = result["agent"]
        if (
            agent["exit_code"] != 0
            or agent["timed_out"]
            or result["model"] != policy["alias"]
            or result["environment"] != "maniskill"
            or result["headless"]
            or (result.get("external_result") or {}).get("errors")
            or any(e["kind"] == "tool.call" and not e["ok"] for e in result["events"])
        ):
            raise ValueError("Failed external process, policy mismatch or missing camera")
        (reward,) = result["reward_records"]
        if (
            reward["session_id"] != agent["session_id"]
            or reward["value"] != result["reward"]
            or result["reward"] != float(result["distance_m"] <= result["tolerance"])
        ):
            raise ValueError("Reward disagrees with the physical outcome")
        # Each harness has its own system prompt. Compare only identical conditions.
        case = json.dumps(
            [
                agent["name"],
                result["task"],
                result["seed"],
                result["target"],
                result["initial_tcp"],
                result["move_limit"],
                result["max_turns"],
                result["tolerance"],
                result["task_text"],
            ]
        )
        row = episode_from_calls(
            calls,
            binding=policy,
            session_digest=result["session_digest"],
            identity=agent["session_id"],
            case=case,
            reward=result["reward"],
            start_ns=agent["started_ns"],
            end_ns=agent["ended_ns"],
            terminal_ns=reward["time_ns"],
        )
        if not any(row["image_counts"]):
            raise ValueError("No recorded visual interaction")
        row.update(agent=agent["name"], distance_m=result["distance_m"], moves=result["steps"])
        episodes.append(row)
    for case in {row["case"] for row in episodes}:
        if len({row["reward"] for row in episodes if row["case"] == case}) < 2:
            raise ValueError("Each harness and scene needs distinct returns for this GRPO example")
    return dict(group=0, policy=policy, episodes=episodes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", type=Path, required=True)
    parser.add_argument("--traces", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("sessions", type=Path, nargs="+")
    args = parser.parse_args()
    policy = json.loads((args.source_run / "run.json").read_text())["initial"]
    group = export(
        [json.loads((path / "result.json").read_text()) for path in args.sessions], args.traces, policy
    )
    store_json(args.output, group, immutable=True)
    for row in group["episodes"]:
        print(row["agent"], row["reward"], row["image_counts"])
