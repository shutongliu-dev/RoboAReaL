"""Check the H100 replay, control and overlap measurements with standard Python."""

import argparse
import json
import sys
from collections import Counter, defaultdict
from math import isclose
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[2]))

from recipes.libero.demonstrations import load_demo
from recipes.libero.execution import Execution
from recipes.libero.execution_study import CHOICES, job_templates, summarize
from roboareal.metrics import percentiles, simulator_transport
from roboareal.states import digest
from roboareal.timeline import environment_activity


def read(name):
    return json.loads((ROOT / "execution" / f"{name}.json").read_bytes())


def check(value, context):
    if not value:
        raise ValueError(context)


def check_rows(name, data, groups):
    layout, rows = data["layout"], data["rows"]
    check(data["workload"] == digest(dict(groups=groups, layout=layout)), f"{name} work")
    check(data["outcome"] == digest(rows), f"{name} outcome")
    check(len(groups) == data["groups"] and len(rows) == data["episodes"] == 3 * len(groups), name)
    episodes = (e for g in groups for e in g["episodes"])
    for original, row in zip(episodes, rows, strict=True):
        lengths = original.get("program_lengths", [1] * len(original["actions"]))
        check(all(n in (1, 2) for n in lengths) and sum(lengths) == len(original["actions"]), name)
        check(row["decisions"] == 1 + len(lengths) and row["commands"] == sum(lengths), name)
        check(row["success"] == original["success"] and row["controls"] == original["steps"], name)
        check(row["logged_match"] and len(row["observations"]) == len(row["physical"]) == 64, name)
    if "receipts" in data:
        receipt = data["receipts"]
        names = {f"r{i}-{arm}" for i, order in enumerate(data["orders"]) for arm in order}
        check(receipt["workload"] == data["workload"] and receipt["episodes"] == len(rows), name)
        check(receipt["commands"] == sum(r["commands"] for r in rows), name)
        check(receipt["executed_controls"] == sum(r["controls"] for r in rows), name)
        check(receipt["replays"] == dict.fromkeys(names, receipt["training"]), f"{name} motion")


def check_trial(trial, rows, context):
    totals = trial["totals"]
    check(trial["outcome"] == digest(rows) and trial["episodes"] == len(rows), context)
    check(len(trial["group_seconds"]) * 3 == len(rows), context)
    check(isclose(sum(trial["group_seconds"]), trial["seconds"]), context)
    check(isclose(trial["episodes_s"], len(rows) / trial["seconds"]), context)
    for key in ("success", "controls", "commands", "decisions"):
        check(totals[key] == sum(r[key] for r in rows), f"{context} {key}")
    check(totals["controls"] == totals["shared_controls"] + totals["executed_controls"], context)
    wire = simulator_transport(trial["rpc"], trial["bundled_reads"])
    check(wire == trial["transport"] and wire["failures"] == 0, f"{context} transport")
    if "simulation" in trial:
        ticks = trial["simulation"]["step"]["counts"]["physics_substeps"]
        check(ticks == 25 * (totals["executed_controls"] + totals["reset_controls"]), context)


def study(name, groups, *, profile=False):
    data = read(name)
    check_rows(name, data, groups)
    order = data["orders"][0]
    check(order[0] == "reference" and set(order) == set(data["trials"]), f"{name} arms")
    check(data["orders"] == ([order] if profile else [order, order[::-1]]), f"{name} order")
    check(data["summary"] == summarize(data["trials"]), f"{name} rates")
    jobs = job_templates(engine_timers=profile)
    for arm in order:
        plan = jobs[arm]["options"]
        config = data["settings"][arm]
        expected = Execution.parse(plan["adapter_options"].get("execution"))
        check(Execution.parse(config["execution"]) == expected, f"{name} {arm} controller")
        check(config["reset_bytes"] == plan["reset_cache_bytes"], arm)
        check(config["transition_bytes"] == plan.get("transition_cache_bytes", 0), arm)
        check(config["transition_options"]["share_views"] == (arm in ("projected", "integrated")), arm)
        trials = data["trials"][arm]
        check(len(trials) == len(data["orders"]), name)
        for trial in trials:
            check_trial(trial, data["rows"], f"{name}/{arm}")
        s = data["summary"][arm]
        if not profile:
            print(f"{name:12} {arm:12} {s['episodes_s']:.3f} ep/s  {s['throughput_ratio']:.3f}x")
    return data


def dynamics(version, suite):
    data = read(f"osc-{version}-{suite}")
    audit, timed = data["audit_settings"], data["timing_settings"]
    check(audit["reference"]["backend"] == "reference", suite)
    check(timed["candidate"] == audit["candidate"] == dict(timed["reference"], fused_osc=True), suite)
    check(not timed["reference"]["fused_osc"] and not timed["candidate"]["profile"], suite)
    outcomes, audit_rows = {}, {}
    for item in data["checks"]:
        row = item.copy()
        key = row.pop("task"), row.pop("demo")
        check(row.pop("candidate_sha256") == digest(row), f"{key} paired digest")
        audit_rows[key] = row.copy()
        check(row.pop("ticks") == row["controls"] * 25, key)
        check(len(row.pop("torque_sha256")) == 64, key)
        if suite == "spatial":
            check(row["contact_steps"] > 0, key)
        outcomes[key] = digest(row)
    tasks = data["contracts"]
    check(len(tasks) == 3 and len(data["checks"]) == 150, suite)
    check(set(audit_rows) == {(k, d) for k in tasks for d in range(50)}, suite)
    trials = data["timings"]
    cases = {(r["task"], r["demo"], r["trial"]) for r in trials}
    check(cases == {(k, d, i) for k in tasks for d in range(8) for i in range(4)}, suite)
    check(
        len(trials) == 96 and Counter(t["first"] for t in trials) == dict(reference=48, candidate=48), suite
    )
    for t in trials:
        check(t["outcome"] == outcomes[t["task"], t["demo"]], suite)
    rate = {}
    for arm in ("reference", "candidate"):
        seconds = [r[arm] for r in trials]
        stats = data["summary"][arm]
        for key in ("controls", "success"):
            value = 4 * sum(r[key] for r in data["checks"] if r["demo"] < 8)
            check(stats["successes" if key == "success" else key] == value, suite)
        rate[arm] = stats["controls"] / sum(seconds)
        check(stats["case_s"] == percentiles(seconds) and isclose(rate[arm], stats["controls_s"]), suite)
    ratio = rate["candidate"] / rate["reference"]
    check(isclose(data["summary"]["throughput_ratio"], ratio), suite)
    ticks = sum(r["ticks"] for r in data["checks"])
    successes = sum(r["success"] for r in data["checks"])
    print(f"{version} {suite:8} {ticks:,} ticks, {successes}/150 successes, timed ratio {ratio:.3f}x")
    return audit_rows


def check_versions():
    check(dynamics(311, "spatial") == dynamics(312, "spatial"), "Spatial drift across runtimes")
    old, new = dynamics(311, "goal"), dynamics(312, "goal")
    diagnostic = read("drawer")
    task = diagnostic["task"]
    changes = {key for key in old if old[key] != new[key]}
    check(changes == {(task, i) for i in (16, 17, 22, 28, 42, 43)}, "Goal drift")
    check({r["demo"] for r in diagnostic["rows"]} == {0, 6, 16, 17, 22, 28, 42, 43}, task)
    for row in diagnostic["rows"]:
        key = task, row["demo"]
        check(row["standard"] == new[key] and row["masked"] == old[key], key)
        contact, difference = row["first_contact"], row["first_difference"]
        if key in changes:
            different = {k for k in old[key] if old[key][k] != new[key][k]}
            check(different == {"observations", "final", "torque_sha256"}, key)
            tick = difference["control"] * 25 + difference["substep"]
            check(contact["others"] and tick == contact["tick"] + 1, key)
        else:
            check(contact is None and difference is None, key)
    print("Six cross-version differences begin one tick after first link contact")


def check_inputs(root):
    expected = read("inputs")
    tasks = {task for suite in ("spatial", "goal") for task in read(f"osc-311-{suite}")["contracts"]}
    check(set(expected) == tasks and len(tasks) == 6, "Task list")
    if root:
        for task in tasks:
            observed = digest([load_demo(root, task, demo) for demo in range(50)])
            check(observed == expected[task], f"{task} input controls or initial state")
        print("Verified the initial states and controls of 300 demonstrations")


def check_calls():
    data = read("python-cost")
    spatial = read("osc-311-spatial")
    expected = {row["demo"]: row["outcome"] for row in spatial["timings"] if row["task"] == data["task"]}
    check(set(expected) == set(range(8)), "Bowl demonstrations")
    for arm, rows in data["trials"].items():
        check([row["demo"] for row in rows] == list(range(8)), arm)
        for row in rows:
            check(row["outcome"] == expected[row["demo"]], arm)
            check(row["wall_s"] > 0 and row["cpu_s"] > 0 and row["python_calls"] > 0, arm)
            check(0 < row["python_self_s"] <= row["profiled_wall_s"], arm)
        cpu = sum(row["cpu_s"] for row in rows)
        calls = sum(row["python_calls"] for row in rows)
        print(f"{arm:12} {calls:,} Python calls, {cpu:.3f} CPU seconds without the profiler")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="Also verify the six HDF5 inputs with h5py installed")
    check_inputs(parser.parse_args().data)
    source = json.loads(CHOICES.read_bytes())
    singles = study("singles", source)["rows"]
    check(study("ssh", source)["rows"] == singles, "SSH singles")
    pooled = defaultdict(list)
    for label, history in read("historical").items():
        groups = read(f"choices-{label}")
        check(len(groups) == history["completed_groups"] == int(label), label)
        activity = environment_activity(history["intervals_us"])
        check(history["environment_activity"] == activity, f"{label} overlap")
        check(len(history["intervals_us"]["train"]) == history["updates"] == 36, label)
        check(len(history["intervals_us"]["model"]) == history["calls"]["sampled_calls"], label)
        local = study(f"recorded-{label}", groups)
        for arm, trials in local["trials"].items():
            pooled[arm].extend(trials)
        if label == "60":
            recorded = local["rows"]
            check(study("ssh-60", groups)["rows"] == recorded, "SSH recorded")
            check(study("profile", groups, profile=True)["rows"] == recorded, "Profiled replay")
            plain = json.loads(json.dumps(groups))
            for group in plain:
                for episode in group["episodes"]:
                    del episode["program_lengths"]
            check(plain == source, "Historical input changed")
            check(all(a["physical"] == b["physical"] for a, b in zip(singles, recorded, strict=True)), label)
    check_versions()
    check_calls()
    for arm, row in summarize(pooled).items():
        check(row["episodes"] == 732, f"{arm} pooled workload")
        print(f"Local replay {arm:12} {row['episodes']} episodes in {row['seconds']:.2f}s  "
              f"{row['throughput_ratio']:.2f}x")


if __name__ == "__main__":
    main()
