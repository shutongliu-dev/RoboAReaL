"""Export portable metrics from a training journal, including budget-exhausted runs."""

import argparse
from collections import Counter
from pathlib import Path

from roboareal.backends.journal import RunJournal, read_json
from roboareal.backends.publication import active_binding
from .report import utilization


def audit(root):
    journal = RunJournal(root)
    run = read_json(root / "run.json")
    history = journal.history(run["initial"], active_binding(journal.registry))
    if (root / "result.json").exists():
        committed = read_json(root / "result.json")["updates"]
        if [r["parameter_sha256_after"] for r in committed] != [r["parameter_sha256_after"] for r in history]:
            raise ValueError("Final result disagrees with the committed journal")
        history = committed
    groups = [read_json(path) for path in sorted(root.glob("groups/*/rollouts.json"))]
    groups.sort(key=lambda g: g["completed_ns"])
    episodes = [row for group in groups for row in group["episodes"]]
    plans = [read_json(root / "groups" / f"{g['group']:04d}" / "allocation.json") for g in groups]
    start = min(g["admitted_ns"] for g in groups)
    last = history[-1]["publication"]["routing_committed_ns"] if history else start
    finish = max(last, groups[-1]["completed_ns"])
    seconds = (finish - start) * 1e-9
    valid = sum(any(len(set(p["rewards"])) > 1 for p in d["feedback"]) for d in plans)
    mixed = sum(len(set(p["successes"])) > 1 for d in plans for p in d["feedback"])
    by_version = {}
    for g, d in zip(groups, plans, strict=True):
        version = g["policy"]["revision"]
        stats = by_version.setdefault(version, dict(groups=0, informative=0, tools=Counter()))
        stats["groups"] += 1
        stats["informative"] += int(any(len(set(p["rewards"])) > 1 for p in d["feedback"]))
        stats["tools"].update(x["tool"] for r in g["episodes"] for x in r.get("receipts", []))
    config = run["configuration"]
    result = dict(
        run=root.name,
        initial=run["initial"]["weight_sha256"],
        lr=config.get("lr", 2e-5),
        requested_steps=config["steps"],
        committed_steps=len(history),
        complete=(root / "result.json").exists(),
        seconds=seconds,
        groups=len(groups),
        episodes=len(episodes),
        episodes_per_hour=len(episodes) * 3600 / seconds,
        valid_groups=valid,
        valid_groups_per_hour=valid * 3600 / seconds,
        binary_mixed_pairs=mixed,
        pairs=sum(len(d["feedback"]) for d in plans),
        mixed_pairs_per_hour=mixed * 3600 / seconds,
        per_version=by_version,
        updates_per_hour=len(history) * 3600 / seconds,
        last_commit_s=(last - start) * 1e-9,
        assigned_depths=Counter(d.get("depth", 0) for d in plans),
        successes=sum(r["task_success"] for r in episodes),
        model_calls=sum(len(r["turns"]) for r in episodes),
        mcp_calls=sum(
            sum(isinstance(c, str) and c.startswith("mcp_") for c in r.get("call_ids", [])) for r in episodes
        ),
        tools=Counter(c["tool"] for r in episodes for c in r.get("receipts", [])),
        max_restore_error=max(
            (r["restore_error"] for r in episodes if r["restore_error"] is not None), default=None
        ),
        trained_tokens=sum(u["masks"].get("trained_tokens", u["masks"]["response_tokens"]) for u in history),
        context_tokens_in_loss=sum(u["masks"]["context_tokens_in_loss"] for u in history),
        skipped_episodes=sum(u["masks"].get("skipped_episodes", 0) for u in history),
        versions=[
            dict(
                step=i + 1,
                seconds=(u["publication"]["routing_committed_ns"] - start) * 1e-9,
                lag=u["lag"],
                digest=u["parameter_sha256_after"],
                mae=u["logp_mae"],
                packing_mae=u.get("packing_mae"),
                fallback=u.get("packing_fallback", False),
            )
            for i, u in enumerate(history)
        ],
        gpu=utilization(root.with_suffix(".gpu"), start / 1e9, finish / 1e9),
    )
    for key in ("accuracy", "routing"):
        path = root / (key + ".json")
        if path.exists():
            result[key] = read_json(path)
    return result


if __name__ == "__main__":
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, nargs="+")
    args = parser.parse_args()
    print(json.dumps([audit(root) for root in args.run], indent=2))
