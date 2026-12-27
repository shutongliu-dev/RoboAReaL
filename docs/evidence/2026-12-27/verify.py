"""Check the public H100 evidence offline, without importing the training stack."""

import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PREVIOUS = ROOT.parent / "2026-12-26"


def read(path):
    return json.loads(path.read_bytes())


def check(condition, label):
    if not condition:
        raise ValueError(label)


def same_seconds(a, b, label):
    check(math.isclose(a, b, rel_tol=0, abs_tol=0.000003), label)


def check_restart(data, prior):
    for key in ("commit", "source_sha256", "experiment_sha256", "model_sha256", "training_seed", "arm",
                "groups_per_update", "samples_per_group"):
        check(data[key] == prior[key], f"changed trial field {key}")
    saved, rows = data["restart"], data["second_launch_updates"]
    check([u["step"] for u in rows] == [17, 18, 19, 20], "second launch order")
    hashes = prior["published_adapter_sha256"]
    check(hashes[-1] == rows[0]["weight_sha256"], "retry of step 17")
    weights = hashes + [u["weight_sha256"] for u in rows[1:]]
    check(len(weights) == len(set(weights)) == saved["policies_verified"] == 21, "adapter history")
    check(all(re.fullmatch(r"[0-9a-f]{64}", item) for item in weights), "adapter digest")
    check(weights[-1] == saved["adapter_sha256"], "restored adapter")
    check(saved["training_revision"] == saved["recovered_revision"] == 20, "restored revision")
    check(saved["trained_groups"] == saved["training_revision"] * data["groups_per_update"], "trained groups")
    check(saved["trained_episodes"] == saved["trained_groups"] * data["samples_per_group"], "trained episodes")
    check(saved["max_policy_lag"] == 0, "stale training sample")
    tokens = prior["controller"]["trained_response_tokens"] + sum(u["response_tokens"] for u in rows[1:])
    check(tokens == saved["trained_response_tokens"], "trained tokens")
    first, second = saved["launch_durations_s"]
    same_seconds(first, prior["interruption"]["launch_seconds"], "lost first launch")
    previous = first
    for row in rows:
        same_seconds(first + row["publication_from_launch_s"], row["active_s"], "publication clock")
        coverage = row["process_coverage"]
        check(coverage["processes"] > 0 and
              0 <= coverage["longest_gap_s"] <= coverage["uncovered_s"] <= row["rollout_wait_s"], "agent coverage")
        check(0 <= row["environment_s"] <= row["rollout_wait_s"], "simulation coverage")
        check(row["rollout_wait_s"] + row["train_s"] + row["publish_s"] <= row["active_s"] - previous + 0.000003,
              "overlapping phases")
        previous = row["active_s"]
    tail = saved["since_publication"]
    same_seconds(previous, saved["through_publication_s"], "publication 20")
    same_seconds(first + second, saved["combined_controller_s"], "controller total")
    same_seconds(previous + tail["controller_end_s"], saved["combined_controller_s"], "lost time after v20")
    same_seconds(tail["last_agent_exit_s"] + tail["uncovered_tail_s"], tail["controller_end_s"], "agent-free tail")
    check(tail["last_completed_group_s"] <= tail["last_agent_exit_s"] < tail["controller_end_s"], "tail order")
    timeouts = tail["timeout_events_s"]
    timeout = tail["controller_timeout_s"]
    check(len(timeouts) == 11 and tail["agent_timeouts"] == 0, "controller versus process timeouts")
    check(timeout == 3600 and tail["last_agent_exit_s"] < timeouts[0] and timeouts[-1] < tail["controller_end_s"],
          "timeout window")
    check(all(abs((b - a) - timeout) < 1 for a, b in zip([tail["last_completed_group_s"], *timeouts], timeouts)),
          "timeout cadence")
    groups = tail["dispatch_outcomes"]
    check(groups["informative"] == data["groups_per_update"] - 1, "unfinished batch")
    check([x["behavior_revision"] for x in tail["unresolved"]] == [19, 20], "unresolved revisions")
    started = 0
    for row in tail["unresolved"]:
        check(row["status"] == "cancelled" and timeouts[-1] < row["closed_s"] < tail["controller_end_s"],
              "cancelled group")
        starts = row["agent_starts_after_dispatch_s"]
        check(sum(row["outcomes"].values()) == data["samples_per_group"] and
              len(starts) == row["outcomes"]["scored"] + row["outcomes"]["stale"], "partial group size")
        check(all(0 <= row["dispatch_from_publication_s"] + s <= tail["last_agent_exit_s"] for s in starts),
              "agent start outside window")
        started += len(starts)
    check(sum(groups.values()) * data["samples_per_group"] + started == tail["agent_processes"], "agent starts")
    check(sum(tail["scored_by_policy"].values()) + tail["unscored"] == tail["agent_processes"], "scored episodes")
    print(f"Reference v20    {saved['trained_episodes']} trained    {tokens:,} response tokens    "
          f"{saved['through_publication_s']/3600:.2f} controller hours through publication")
    print(f"Two launches    {saved['combined_controller_s']/3600:.2f} controller hours    "
          f"{tail['uncovered_tail_s']/3600:.2f} hours after last recorded agent exit    "
          f"{len(timeouts)} controller timeouts")


def check_serving(data, smoke):
    test = data["serving_test"]
    expected = [smoke["training"]["initial_sha256"], smoke["updates"][0]["weight_sha256"]]
    check(test["adapters_sha256"] == expected, "serving adapters")
    check(smoke["model_sha256"] == data["model_sha256"] == test["model_sha256"], "base model")
    processor = "roboareal/inference/sglang_processors/__init__.py"
    check(test["file_sha256"][processor] == data["restart"]["third_launch_sglang_processor_sha256"],
          "processor identity")
    result = test["checked"]
    accepted = result["admitted"]
    check(accepted["requested_new"] == accepted["generated"] == 959 and accepted["prompt"] == 23617,
          "clipped generation")
    check([r["mode"] for r in result["rejected"]] == ["text", "image"], "rejection coverage")
    for r in result["rejected"]:
        check(r["prompt"] + r["max_new_tokens"] == r["requested"] >= r["limit"] == 24704 and r["status"] == 400,
              "rejection budget")
    check(test["status"] == "passed" and result["removed_from_listing"] and result["unload_revision"] == 0
          and result["matching_logprobs_after_unload_revision"] == 1 and result["compared_top_logprobs"] == 12,
          "adapter unload")
    print(f"SGLang {test['sglang']}    {accepted['generated']} generated    "
          "text and image rejected    v0 unloaded    v1 preserved")


def main():
    data = read(ROOT / "native-restart.json")
    check_restart(data, read(PREVIOUS / "native-publication.json"))
    check_serving(data, read(PREVIOUS / "native-eight-groups.json")["trial"])


if __name__ == "__main__":
    main()
