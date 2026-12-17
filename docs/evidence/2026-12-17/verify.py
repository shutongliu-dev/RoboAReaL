"""Recompute reported work and outcome totals with just the Python standard library."""

import argparse
import json
import random
from hashlib import sha256
from math import ceil, isclose
from pathlib import Path

ROOT = Path(__file__).resolve().parent
INPUT = ROOT.parent / "2026-12-15/bench/transition65/choices.json"


def load(name):
    return json.loads((ROOT / "execution" / (name + ".json")).read_bytes())


def digest(value):
    data = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return sha256(data.encode()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def mixed_commands():
    """Synthetic tool boundaries. Keep every command, seed and historical outcome."""
    groups = json.loads(INPUT.read_bytes())
    rng = random.Random(314)
    for group in groups:
        for episode in group["episodes"]:
            left = len(episode["actions"])
            lengths = episode["program_lengths"] = []
            while left:
                width = 2 if left >= 2 and rng.getrandbits(1) else 1
                lengths.append(width)
                left -= width
    return groups


def latencies(samples):
    times = sorted(samples)
    return {f"p{p}": round(times[ceil(len(times) * p / 100) - 1], 5) for p in (50, 95, 99)}


def check_source(groups, layout, report):
    """Check historical outcomes and decision counts independently of the runner."""
    require(report["workload"] == digest(dict(groups=groups, layout=layout)), f"{layout} input")
    episodes = (item for group in groups for item in group["episodes"])
    for index, (original, result) in enumerate(zip(episodes, report["rows"], strict=True)):
        actions = len(original["actions"])
        if layout == "recorded":
            calls = len(original["program_lengths"])
        elif layout == "pairs":
            calls = (actions + 1) // 2
        else:
            calls = actions
        require(
            result["controls"] == original["steps"]
            and result["success"] == original["success"]
            and result["commands"] == actions
            and result["decisions"] == 1 + calls,
            f"{layout} episode {index}",
        )


def transport(label, report):
    operations = report["rpc"]
    totals = {
        field: sum(item[field] for item in operations.values())
        for field in ("calls", "failures", "sent_bytes", "received_bytes")
    }
    require(not totals["failures"], f"{label} RPC failures")
    totals["read_calls"] = sum(
        operations.get(op, {}).get("calls", 0) for op in ("snapshot", "observe", "observe_view")
    )
    totals["bundled_reads"] = sum(report.get("bundled_reads", {}).values())
    if "transport" in report:
        require(totals == report["transport"], f"{label} wire accounting")
    return totals


def replay(label, report, expected):
    rows = report.get("rows", expected["rows"])
    require(report["workload"] == expected["workload"] and report["contract"] == expected["contract"], label)
    require(not report["logged_mismatches"] and all(row["logged_match"] for row in rows), label)
    require(digest(rows) == report["outcome"] == expected["outcome"], label)
    if "comparison" in report:
        require(report["comparison"]["exact"] and not any(report["comparison"]["mismatches"].values()), label)
    groups = report["group_seconds"]
    require(len(groups) == report["groups"] and isclose(sum(groups), report["seconds"]), label)
    require(latencies(groups) == report["group_latency_s"], f"{label} group latency")
    require(len(rows) == report["episodes"] and isclose(len(rows) / sum(groups), report["episodes_s"]), label)
    totals = report["totals"]
    for key in ("controls", "commands", "success", "decisions"):
        require(totals[key] == sum(item[key] for item in rows), f"{label} {key}")
    require(totals["controls"] == totals["executed_controls"] + totals["shared_controls"], label)
    if report.get("simulation"):
        ticks = report["simulation"]["step"]["counts"]["physics_substeps"]
        require(ticks == 25 * (totals["executed_controls"] + totals["reset_controls"]), f"{label} ticks")
    return transport(label, report)


def dynamics(label):
    report = load(label)
    rows, summary = report["rows"], report["summary"]
    require(summary["exact"] == len(rows) == summary["cases"], label)
    for case in rows:
        ref, test = case["reference"], case["candidate"]
        require(not case["differences"] and set(ref) == set(test), label)
        require(all(test[key] == ref[key] for key in ref if key != "seconds"), label)
        if "grasp" in ref:
            require(ref["contact_steps"] > 0, f"{label} contact")
    rates = []
    for variant in ("reference", "candidate"):
        seconds = sum(row[variant]["seconds"] for row in rows)
        controls = sum(row[variant]["controls"] for row in rows)
        require(
            controls == summary[variant]["controls"] and isclose(seconds, summary[variant]["seconds"]), label
        )
        successes = sum(row[variant]["success"] for row in rows)
        require(successes == summary[variant]["successes"], f"{label} successes")
        require(isclose(controls / seconds, summary[variant]["controls_s"]), f"{label} controls/s")
        rates.append(controls / seconds)
    require(isclose(summary["throughput_ratio"], rates[1] / rates[0]), label)
    print(f"{label:<18} {len(rows):>3} paired trajectories with equal states and observations")


def check_experimental_osc():
    """A counterexample to using task success alone as an equivalence test."""
    report = load("experimental-osc")
    settings = report["settings"]["candidate"]
    require(settings["backend"] == "native_osc" and settings["allow_numerical_changes"], "OSC settings")
    require(report["summary"]["exact"] == 0 and len(report["rows"]) == 3, "OSC comparison count")
    for case in report["rows"]:
        a, b = case["reference"], case["candidate"]
        different = {key for key in a if key != "seconds" and a[key] != b[key]}
        require(a["success"] and b["success"], "OSC task outcome")
        require(different == set(case["differences"]) == {"observations", "grasp", "final"}, "OSC drift")
    print("experimental-osc     3 equal task outcomes with different physical states")


def study(reference):
    doc = load("controlled")
    first, second = doc["orders"]
    require(first == second[::-1] and set(first) == set(doc["trials"]), "study order")
    require(doc["workload"] == reference["workload"], "study workload")
    for name in first:
        trials = doc["trials"][name]
        require(len(trials) == 2, name)
        for trial in trials:
            require(trial["outcome"] == reference["outcome"], name)
            require(trial["episodes"] == reference["episodes"] and not trial["execution"]["profile"], name)
            require(isclose(sum(trial["group_seconds"]), trial["seconds"]), name)
            require(trial["reset_bytes"] == 16 << 20 and trial["transition_bytes"] in (0, 16 << 20), name)
            work = trial["totals"]
            require(work["controls"] == work["executed_controls"] + work["shared_controls"], name)
        times = [s for trial in trials for s in trial["group_seconds"]]
        summary = doc["summary"][name]
        require(len(times) == 2 * reference["groups"], f"{name} group count")
        require(latencies(times) == summary["group_s"], f"{name} group latency")
        require([t["totals"]["executed_controls"] for t in trials] == summary["executions"], name)
        rate = sum(t["episodes"] for t in trials) / sum(t["seconds"] for t in trials)
        ratio = rate / doc["summary"]["reference"]["episodes_s"]
        require(isclose(rate, doc["summary"][name]["episodes_s"]), name)
        require(isclose(ratio, doc["summary"][name]["throughput_ratio"]), name)
        print(f"{name:<18} {rate:.3f} episodes/s  {ratio:.3f}x")


def verify():
    ref = load("reference-profile")
    groups = json.loads(INPUT.read_bytes())
    check_source(groups, "singles", ref)
    for label in ("reference-profile", "combined-profile", "bundled-profile"):
        wire = replay(label, load(label), ref)
        size = wire["sent_bytes"] + wire["received_bytes"]
        print(f"{label:<18} {wire['calls']:>4} RPCs, {size:,} bytes")
    for label, source, layout in (("pairs", groups[:2], "pairs"), ("mixed", mixed_commands(), "recorded")):
        variants = load(label)
        base = variants["reference"]
        check_source(source, layout, base)
        # Grouping commands changes the number of observations. The final world
        # must still match the corresponding single-command episode.
        for single, grouped in zip(ref["rows"][: base["episodes"]], base["rows"], strict=True):
            require(single["physical"] == grouped["physical"], f"{label} physical state")
        for name, item in variants.items():
            replay(label + "/" + name, item, base)
    for label in ("dynamics", "stripped", "actuation", "goal"):
        dynamics(label)
    check_experimental_osc()
    study(ref)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write-mixed", type=Path, help="Export synthetic program boundaries to a new JSON file"
    )
    args = parser.parse_args()
    if args.write_mixed:
        with args.write_mixed.open("x", encoding="utf-8") as stream:
            json.dump(mixed_commands(), stream)
    else:
        verify()
