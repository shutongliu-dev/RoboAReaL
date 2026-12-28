"""Reject state shortcuts that change a paired, simulator-defined outcome."""

from collections import defaultdict


def certify(reports, *, key="case"):
    """Reports map mode -> list of aligned rollout records, first mode is replay.

    All paired runs must use identical branch inputs. Include at least one duplicate
    action plan to detect instability of replay itself. Unknown states are uncertified.
    """
    reference, *others = reports.values()
    if not reference or not others or any(len(r) != len(reference) for r in others):
        raise ValueError("Need matched reference and restored rollouts")
    evidence = defaultdict(lambda: dict(pairs=0, mismatches=0, unstable_replay=False))
    seen = {}
    for i, ref in enumerate(reference):
        state = ref[key]
        stats = evidence[state]
        if "script_id" in ref:
            context = (state, ref["script_id"])
            if seen.setdefault(context, ref["task_success"]) != ref["task_success"]:
                stats["unstable_replay"] = True
        for rows in others:
            trial = rows[i]
            if trial[key] != state or ref.get("script_id") != trial.get("script_id"):
                raise ValueError("Unmatched rollout schedule")
            stats["pairs"] += 1
            stats["mismatches"] += int(trial["task_success"] != ref["task_success"])
    for stats in evidence.values():
        stats["eligible"] = not (stats["unstable_replay"] or stats["mismatches"])
    return dict(evidence)


def enforce(store, bank, evidence, *, strict=True):
    """Allow fallback to full prefix execution, without dropping the training task."""
    blocked = []
    for state, key in bank.items():
        verdict = evidence.get(state, {})
        if not verdict.get("eligible", not strict):
            store.quarantine(key, verdict or "uncertified")
            blocked.append(state)
    return blocked
