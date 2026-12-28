"""Recompute published single-H100 summaries using only the archived JSON files."""

import json
import math
import re
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent


def read(name):
    return json.loads((ROOT / name).read_bytes())


def check(condition, label):
    if not condition:
        raise ValueError(label)


def policies(values, count):
    check(len(values) == len(set(values)) == count, "missing or repeated adapter digest")
    check(all(re.fullmatch("[0-9a-f]{64}", x) for x in values), "invalid adapter digest")


def check_diagnostic(smoke, panel):
    check(panel["training"] == "native-smoke.json" and panel["status"] == "complete", "panel origin")
    check(panel["index_base"] == 0 and panel["native_panel"]["libero_arm"] == "reference", "panel setup")
    check(smoke["groups_per_update"] == 2 and smoke["group_size"] == 3, "diagnostic batch")
    steps = smoke["updates"]
    policies([smoke["initial_sha256"]] + [u["weight_sha256"] for u in steps], 4)
    for i, row in enumerate(steps, 1):
        check(row["revision"] == i and row["used_revisions"] == [i - 1] * 2, "diagnostic policy lag")
    check(sum(u["episodes"] for u in steps) == smoke["trained_episodes"] == 18, "diagnostic episodes")
    check(sum(u["trained_tokens"] for u in steps) == smoke["trained_tokens"], "diagnostic tokens")

    # The full panel interleaves the two clients, beginning with demonstration 16.
    expected = {(step, demo, agent): 2 * (demo - 16) + offset
                for step in (0, 3) for demo in (16, 38, 39, 46)
                for offset, agent in enumerate(("ura", "qwen-code"))}
    hits = {0: set(), 3: set()}
    for case in panel["cases"]:
        key = case["step"], case["seed"], case["agent"]
        check(key in expected and expected.pop(key) == case["index"], f"duplicate or misindexed case {key}")
        check(type(case["success"]) is bool and case["calls"] > 0 and case["images"] > 0, f"invalid case {key}")
        if case["success"]:
            hits[case["step"]].add(case["index"])
    check(not expected, "missing diagnostic case")
    gained, lost = hits[3] - hits[0], hits[0] - hits[3]
    check((len(hits[0]), len(hits[3])) == (5, 7) and gained == {46, 47, 61} and lost == {1}, "paired diagnostic cases")
    print(f"Diagnostic v0 to v3    {len(hits[0])}/8 to {len(hits[3])}/8    gained {sorted(gained)}    lost {sorted(lost)}")


def check_full_batch(data):
    trial, config = data["trial"], data["training"]
    train, steps = trial["training"], trial["updates"]
    log = data["learner_log"]
    check(trial["state"] == "complete" and train["verified"] and not train["problems"], "unverified run")
    check(trial["source_sha256"] == config["source_sha256"], "training source")
    check(config["groups_per_update"] == 8 and config["group_size"] == 3, "full batch")
    digests = [train["initial_sha256"]] + [u["weight_sha256"] for u in steps]
    policies(digests, 4)
    check(digests[-1] == train["final_sha256"] and trial["policies_verified"] == 4, "published policies")
    check(not log["unpaired_entries"] and len(log["steps"]) == len(steps) == train["updates"], "learner steps")
    for i, (row, entry) in enumerate(zip(steps, log["steps"], strict=True), 1):
        check(i == row["step"] == entry["step"], "learner step order")
        check(row["trained_episodes"] == sum(row["by_agent"].values()) == 24, f"batch {i}")
    groups = train["settled_groups"]
    check(groups["total"] == groups["equal_reward"] + groups["informative"] == 49, "settled groups")
    check(groups["failed"] == groups["stale"] == groups["cancelled"] == 0, "unusable groups")
    check(groups["informative"] == train["trained_groups"] == train["policy_lag"]["0"] == 24, "accepted groups")
    check(trial["sampling"]["sampled_episodes"] == 3 * groups["total"] == 147, "sampled episodes")
    check(sum(u["trained_episodes"] for u in steps) == train["trained_episodes"] == 72, "trained episodes")
    check(sum(u["trained_response_tokens"] for u in steps) == train["trained_tokens"] == 23805, "trained tokens")
    for agent, summary in trial["training_mix"]["by_agent"].items():
        check(sum(u["by_agent"][agent] for u in steps) == summary["episodes"], f"trained episodes for {agent}")
    for key in ("success", "unsuccessful", "unknown"):
        count = sum(x["truncated_outcomes"][key] for x in trial["sampled_by_agent"].values())
        check(count == trial["sampling"]["truncated_outcomes"][key], f"capped episodes with outcome {key}")
    for sample in (trial["sampling"], *trial["sampled_by_agent"].values()):
        check(sum(sample["truncated_outcomes"].values()) == sample["truncated"], "capped episodes")
    for key, value in (("calls", 476), ("input_tokens", 1684103)):
        check(sum(row[key] for row in log["steps"]) == value, f"learner {key}")
    panel = data["evaluation"]
    check(panel["case_order"] == [[16, "ura-codex"], [16, "qwen-code"]], "full-batch diagnostic order")
    for step, row in zip((0, 3), panel["steps"], strict=True):
        check(row["step"] == step and row["weight_sha256"] == digests[step], "evaluation policy")
        bits = row["success_by_case_index"]
        check(len(bits) == row["valid_cases"] == 2 and set(bits) <= {"0", "1"}, "evaluation cases")
        check(bits.count("1") == row["hits"] == int(step == 3), "evaluation hits")
    print(f"Integrated preflight    {trial['sampling']['sampled_episodes']} sampled    "
          f"{train['trained_episodes']} trained    {train['trained_tokens']:,} response tokens")


def check_recovery(data):
    full, compact = data["full"], data["compact"]
    check(full["experiment_sha256"] == compact["experiment_sha256"], "different recovery experiments")
    check(full["policy_sha256"][0] == compact["policy_sha256"][0], "different initial adapters")
    for record in (full, compact):
        first, second = record["launches"]
        check(record["verified"] and (first["status"], second["status"]) == ("failed", "completed"), "restart")
        check(first["published_revisions"] == [1] and second["resumed_revision"] == 1, "recovery point")
        check(second["published_revisions"] == [2, 3], "resumed publications")
        policies(record["policy_sha256"], 4)
        check(sum(record["breakdown_bytes"].values()) == record["last_dcp_payload_bytes"], "DCP total")
        times = record["checkpoint_for_recover_s"]
        check(len(times) == 3 and min(times) > 0 and median(times) == record["median_checkpoint_for_recover_s"],
              "median save time")
    retained = dict(full["breakdown_bytes"])
    retained.pop("base")
    check(compact["breakdown_bytes"] == retained, "DCP entries after omitting frozen weights")
    reduction = 1 - compact["median_checkpoint_for_recover_s"] / full["median_checkpoint_for_recover_s"]
    print(f"Recovery DCP    {full['last_dcp_payload_bytes']:,} to {compact['last_dcp_payload_bytes']:,} bytes    "
          f"median save time down {reduction:.1%}")


def check_publication(data):
    before, failure, resumed = data["before"], data["interruption"], data["resumed"]
    controller = data["controller"]
    rows = before["by_update"]
    check(len(rows) == before["updates"] == failure["last_publication"] == 16, "last publication")
    check(before["elapsed_s"] == rows[-1]["active_s"], "first reported duration")
    previous = 0
    for i, row in enumerate(rows, 1):
        check(i == row["step"] and row["informative_groups"] == data["groups_per_update"] == 8, f"step {i}")
        check(row["settled_groups"] == row["equal_reward_groups"] + row["informative_groups"] + row["failed_groups"],
              f"settled groups at step {i}")
        check(0 <= row["environment_in_wait_s"] <= row["rollout_wait_s"] <= row["active_s"] - previous,
              f"overlap at step {i}")
        previous = row["active_s"]
    for key in ("settled_groups", "informative_groups", "equal_reward_groups", "failed_groups",
                "trained_response_tokens", "rollout_wait_s", "environment_in_wait_s"):
        check(math.isclose(sum(row[key] for row in rows), before[key], rel_tol=0, abs_tol=1e-5), key)

    digests = data["published_adapter_sha256"]
    policies(digests, 18)
    discarded = failure["discarded_optimizer_step"]
    check(failure["retained_sha256"] == digests[16] and resumed["adapter_sha256"] == digests[17], "retained weights")
    check(failure["resume_revision"] == resumed["recovered_revision"] == 16, "resumed revision")
    check(failure["unpublished_revision"] == discarded["step"] == resumed["published_revision"] == 17, "retry")
    check(discarded["adapter_sha256"] not in digests and failure["superseded"] == [17], "discarded weights")
    check(discarded["response_tokens"] == failure["unpublished_tokens"] == 7553, "unpublished tokens")
    check(failure["timeout_seconds"] == [600] and failure["failure_method"] == "update_weights", "timeout")
    check(sum(x["http_400_events"] for x in failure["rejected_lengths"]) == 6, "rejected requests")
    for event in failure["rejected_lengths"]:
        check(event["input_tokens"] + event["max_new_tokens"] == event["requested"] == event["context"] == 24576,
              "rejected token budget")
    check(failure["launch_seconds"] >= before["elapsed_s"] + 600, "missing timeout cost")
    check(0 < resumed["seconds_to_recovery_record"] < resumed["seconds_to_publication"], "recovery timing")
    elapsed = failure["launch_seconds"] + resumed["seconds_to_publication"]
    check(math.isclose(controller["controller_s"], elapsed, rel_tol=0, abs_tol=1e-6), "controller time through v17")
    check(controller["trained_groups"] == controller["policy_lag"]["0"] == 17 * 8, "retained groups")
    check(controller["trained_episodes"] == controller["trained_groups"] * data["samples_per_group"] == 408,
          "retained episodes")
    check(controller["trained_response_tokens"] == before["trained_response_tokens"] + resumed["trained_response_tokens"],
          "retained tokens")
    check(controller["gpus"] == 1 and controller["launches"] == 2 and controller["unpublished_steps"] == 1,
          "controller accounting")
    print(f"Reference through v16    {16 * 3600 / before['elapsed_s']:.2f} updates/h    "
          f"environment active during {before['environment_in_wait_s'] / before['rollout_wait_s']:.1%} of sampling waits")
    print(f"Through v17 including failed launch    {17 * 3600 / elapsed:.2f} updates/h    "
          f"{elapsed / 3600:.2f} controller hours    {controller['trained_episodes']} trained episodes")


def main():
    smoke = read("native-smoke.json")
    batch = read("native-eight-groups.json")
    recovery = read("native-recovery.json")
    incident = read("native-publication.json")
    check(smoke["model_manifest_sha256"] == batch["trial"]["model_sha256"] ==
          recovery["model_manifest_sha256"] == incident["model_sha256"], "base model")
    check(smoke["initial_sha256"] == batch["trial"]["training"]["initial_sha256"] ==
          recovery["full"]["policy_sha256"][0] == incident["published_adapter_sha256"][0], "initial policy")
    check_diagnostic(smoke, read("held-out-smoke.json"))
    check_full_batch(batch)
    check_recovery(recovery)
    check_publication(incident)


if __name__ == "__main__":
    main()
