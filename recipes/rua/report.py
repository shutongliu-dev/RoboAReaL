"""Generate compact auditable timing and accuracy tables from real RUA runs."""
import argparse
from datetime import datetime
import json
import time
from pathlib import Path
from statistics import mean

from roboareal.timeline import overlap


def read(file):
    return json.loads(file.read_text())


def utilization(file, begin, end):
    if not file.exists():
        return {}
    readings = {}
    for line in file.read_text().splitlines():
        fields = line.split(", ")
        if len(fields) != 4:
            continue
        time, index, percent, mib = fields
        try:
            at = datetime.strptime(time, "%Y/%m/%d %H:%M:%S.%f").timestamp()
            if begin <= at <= end:
                readings.setdefault(index, []).append((float(percent), float(mib)))
        except ValueError:
            continue
    return {k:dict(mean_percent=round(mean(r[0] for r in rows),2),
                   peak_mib=max(r[1] for r in rows), readings=len(rows)) for k,rows in readings.items()}


def training(root):
    result = read(root/"result.json")
    updates = result["updates"]
    config = read(root/"run.json")["configuration"]
    dirs = sorted(root.glob("groups/*"))
    start = min(read(d/"admission.json")["admitted_ns"] for d in dirs)
    end = updates[-1]["publication"]["routing_committed_ns"]
    seconds = (end-start)/1e9
    consumed = {u["group"] for u in updates}
    groups = []
    for d in dirs:
        if not (d/"allocation.json").exists() or not (d/"rollouts.json").exists():
            continue
        info = read(d/"allocation.json")
        decision = read(d/"completion.json")
        pairs = info["feedback"]
        rollouts = read(d/"rollouts.json")
        groups.append(dict(group=rollouts["group"], state=info["plan"]["state"], size=info["size"],
                           probability=info["plan"]["proposal"], correction=info["plan"]["correction"],
                           extension=info["extension"], lag_at_completion=decision["lag"],
                           valid_pairs=sum(len(set(p["rewards"]))>1 for p in pairs),
                           binary_pairs=sum(len(set(p["successes"]))>1 for p in pairs),
                           trained=rollouts["group"] in consumed,
                           successes=sum(sum(p["successes"]) for p in pairs),
                           calls=sum(len(r["turns"]) for r in rollouts["episodes"]),
                           seconds=(rollouts["completed_ns"]-rollouts["admitted_ns"])/1e9,
                           reason=decision["reason"]))
    n = sum(g["size"] for g in groups)
    valid = sum(g["valid_pairs"] for g in groups)
    informative = sum(g["valid_pairs"] > 0 for g in groups)
    mixed = sum(g["binary_pairs"] > 0 for g in groups)
    binary = sum(g["binary_pairs"] for g in groups)
    trained = [g for g in groups if g["trained"]]
    if len(trained) != len(updates) or any(not g["valid_pairs"] for g in trained):
        raise ValueError("Cannot reconcile optimizer and rollout records")
    samples = (max(read(d/"rollouts.json")["completed_ns"] for d in dirs if (d/"rollouts.json").exists()) - start)/1e9
    after_one = (end-updates[0]["publication"]["routing_committed_ns"])/1e9
    profile_dir = sorted(root.glob("decision-runs/*"))[-1]
    accuracy = read(root/"accuracy.json")
    held = {}
    for point in accuracy["points"]:
        rows = read(profile_dir/("held-%d.json" % point["step"]))
        cases = {r["case"]:dict(actions=r["actions"], success=r["task_success"]) for r in rows}
        if len(cases) != point["n"] or sum(v["success"] for v in cases.values()) != point["hits"]:
            raise ValueError("Evaluation records disagree with summary")
        if held and cases.keys() != held[0].keys():
            raise ValueError("Evaluation split changed between policy versions")
        held[point["step"]] = cases
    return dict(experiment=root.name, configuration=config["backend_options"], initial=result["initial"]["weight_sha256"],
                groups=groups, episodes=n, pairs=n//2, valid_pairs=valid, updates=len(updates),
                valid_groups=informative, valid_groups_h=3600*informative/seconds,
                binary_groups=mixed, binary_groups_h=3600*mixed/seconds,
                binary_pairs=binary, binary_pairs_h=3600*binary/seconds,
                trained_states=len({g["state"] for g in trained}),
                trained_valid_pairs=sum(g["valid_pairs"] for g in trained),
                max_lag=max(u["lag"] for u in updates),
                overlap_s=overlap([(a["training_started_ns"],a["optimizer_finished_ns"]) for a in updates],
                                  [(b["rollout_admitted_ns"],b["rollout_completed_ns"]) for b in updates])/1e9,
                calls=sum(g["calls"] for g in groups), unique_states=len({g["state"] for g in groups}),
                seconds=seconds, sampling_seconds=samples, sampling_episodes_h=3600*n/samples,
                episodes_h=n*3600/seconds, valid_pairs_h=valid*3600/seconds, updates_h=len(updates)*3600/seconds,
                after_first_updates_h=(len(updates)-1)*3600/after_one if after_one else None,
                accuracy=accuracy, held=held, stage_profile=read(profile_dir/"profile.json"),
                online=read(profile_dir/"online.json"),
                gpu=utilization(root.with_suffix(".gpu"),start/1e9,end/1e9),
                tokens=sum(u["masks"].get("trained_tokens",u["masks"]["response_tokens"]) for u in updates),
                first_update_s=(updates[0]["publication"]["routing_committed_ns"]-start)/1e9)


def simulation(root):
    summary = read(root/"summary.json")
    origin = summary.get("clock_origin", time.time()-time.monotonic())
    for trial in summary["runs"]:
        trial["gpu"] = utilization(root.with_suffix(".gpu"), origin+trial["start"], origin+trial["end"])
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    a = parser.parse_args()
    print(json.dumps([simulation(r) if (r/"summary.json").exists() else training(r) for r in a.runs], indent=2))
