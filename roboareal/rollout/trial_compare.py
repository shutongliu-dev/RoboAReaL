"""Compare two native trials offline, and withhold ratios their records cannot support.

Trials of different experiments are refused. Everything else is reported per
trial, and ``withheld`` lists why a ratio between them would be misleading.
"""

from __future__ import annotations

import math
from pathlib import Path

from roboareal.backends.journal import read_json

from .compare import compare
from .ledger import launches
from .policies import NATIVE_PANEL
from .training_report import Trial, load_trial, summarize_trial
from .trial import differences, read_trial

ROLES = ("reference", "candidate")
_KEPT = (
    "verified",
    "problems",
    "updates",
    "superseded_updates",
    "unpublished_steps",
    "controller_hours",
    "allocated_gpu_hours",
    "updates_per_hour",
    "gpu_hours_per_update",
    "settled_groups",
    "expired_in_queue",
    "informative_untrained",
    "failure_types",
    "policy_lag",
    "trained_tokens",
    "loop_share",
    "phases",
    "initial_sha256",
    "final_sha256",
)


def _ratio(left, right):
    return round(left / right, 6) if left and right else None


def _summary(record: dict, trial: Trial, report: dict) -> dict:
    fields = (*_KEPT, *(k for k in ("workload", "logp_error") if k in report))
    return dict(
        arm=record["treatment"]["arm"],
        launches=[
            dict(status=e["status"], seconds=e["seconds"], deployment=e["deployment"]) for e in trial.launches
        ],
        **{k: report[k] for k in fields},
    )


def _withheld(trials: list[Trial], reports: list[dict]) -> list[str]:
    reasons = []
    for role, trial, report in zip(ROLES, trials, reports, strict=True):
        if not report["verified"]:
            reasons.append(f"{role} records are inconsistent")
        if not trial.launches or trial.launches[-1]["status"] != "completed":
            reasons.append(f"{role} did not finish")
        if any(entry["status"] == "running_or_killed" for entry in trial.launches[:-1]):
            reasons.append(f"{role} has an incomplete launch duration")
    # Every launch counts, since a recovered trial can move to other GPUs or code.
    every = [entry for trial in trials for entry in trial.launches]
    changed = {key for entry in every for key in differences(every[0]["deployment"], entry["deployment"])}
    if changed:
        reasons.append(f"launches differ in {', '.join(sorted(changed))}")
    if len({entry["source_sha256"] for entry in every}) > 1:
        reasons.append("launches ran different RoboAReaL source")
    left, right = reports
    if left["initial_sha256"] != right["initial_sha256"]:
        reasons.append("initial adapters differ")
    if left["updates"] != right["updates"]:
        reasons.append("update counts differ")
    elif not left["updates"]:
        reasons.append("no published updates")
    return reasons


def _curve(trial: Trial, rows: list[dict], target: int | None) -> dict:
    """Attach training time to held-out scores after matching every policy digest."""
    published = {
        0: (trial.initial_sha256, 0.0),
        **{u.revision: (u.weight_sha256, u.active_s) for u in trial.updates},
    }
    steps = []
    for row in rows:
        digest, seconds = published.get(row["step"], (None, None))
        if digest is None or digest != row["digest"]:
            raise ValueError(f"Panel step {row['step']} was not evaluated with this trial's published policy")
        steps.append(
            dict(
                step=row["step"],
                training_s=round(seconds, 6),
                n=row["n"],
                hits=row.get("hits"),
                mean_reward=row["mean_reward"],
            )
        )
    if target is None:
        return dict(steps=steps)
    if any(row["hits"] is None for row in steps):
        raise ValueError("A success target requires boolean success for every case")
    return dict(steps=steps, first_target=next((row for row in steps if row["hits"] >= target), None))


def _at_budget(trial: Trial, evaluated: set[int], hours: float) -> dict:
    """Latest evaluated publication affordable at a cap, independent of its score.

    Called only after validating a common allocation across all launches. The
    controller clock includes prior attempts and work later rolled back.
    """
    gpus = trial.launches[0]["allocated_gpus"]
    if type(gpus) is not int or gpus < 1:
        raise ValueError("GPU budgets require a positive, fixed allocation")
    for update in reversed(trial.updates):
        cost = update.active_s * gpus / 3600
        if update.revision in evaluated and cost <= hours:
            return dict(
                step=update.revision, gpu_hours=round(cost, 9), remaining_gpu_hours=round(hours - cost, 9)
            )
    return dict(step=0, gpu_hours=0.0, remaining_gpu_hours=hours)


def compare_trials(
    reference: Path,
    candidate: Path,
    *,
    reference_panels=(),
    candidate_panels=(),
    target_hits: int | None = None,
    draws: int = 5000,
    gpu_hours=(),
) -> dict:
    """Ratios above one favor the candidate. ``training_s`` is controller time up to
    the publication, including startup and work that a recovery discarded."""
    roots = [Path(reference).resolve(strict=True), Path(candidate).resolve(strict=True)]
    if roots[0] == roots[1]:
        raise ValueError("Cannot compare a trial with itself")
    gpu_hours = tuple(gpu_hours)
    if bool(reference_panels) != bool(candidate_panels) or (
        (target_hits is not None or gpu_hours) and not reference_panels
    ):
        raise ValueError("Held-out comparison requires panels for both trials")
    if any(type(n) not in (int, float) or not math.isfinite(n) or n <= 0 for n in gpu_hours):
        raise ValueError("Specify positive finite GPU-hour budgets")
    budgets = sorted(set(gpu_hours))
    if target_hits is not None and target_hits < 1:
        raise ValueError("Use a positive success target")
    records = [read_trial(root) for root in roots]
    if changed := differences(records[0]["experiment"], records[1]["experiment"]):
        raise ValueError(f"These trials ran different experiments. Changed settings: {', '.join(changed)}")
    trials = [load_trial(root) for root in roots]
    reports = [summarize_trial(trial) for trial in trials]
    if any(r is None or not r["accounting"] for r in reports):
        raise ValueError("Both trials require group accounting from the native LIBERO workflow")
    withheld = _withheld(trials, reports)
    left, right = reports
    result = dict(
        experiment_sha256=records[0]["experiment_sha256"],
        treatment_differences=differences(records[0]["treatment"], records[1]["treatment"]),
        **{role: _summary(*row) for role, *row in zip(ROLES, records, trials, reports, strict=True)},
        withheld=withheld,
        # Update counts are equal here, so total time and cost give the same ratios per update.
        updates_per_hour_ratio=None
        if withheld
        else _ratio(*(sum(e["seconds"] for e in t.launches) for t in trials)),
        gpu_hours_per_update_ratio=None
        if withheld
        else _ratio(*(sum(e["seconds"] * e["allocated_gpus"] for e in t.launches) for t in trials)),
    )
    if not reference_panels:
        return result
    # A shared adapter digest alone cannot identify the training run, especially at step zero.
    for root, panels in zip(roots, (reference_panels, candidate_panels), strict=True):
        first = launches(root)[0]
        for panel in panels:
            plan = read_json(Path(panel) / "evaluation-plan.json")
            if "initial_launch" in plan:
                matches = plan["initial_launch"] == first
            else:
                matches = Path(plan["source"]).resolve() == root
            if not matches:
                raise ValueError("Panel source does not match the trial for this published policy")
            if plan.get("native_panel") != NATIVE_PANEL:
                raise ValueError(
                    "Use the same native reference simulator, terminal behavior and agent generation limits on both panels"
                )
    # This checks every saved case, the summaries and the shared draw schedule.
    base = compare(list(reference_panels), draws=0)
    points, selections = [], []
    if budgets and not withheld:
        evaluated = {row["step"] for row in base["steps"]}
        for limit in budgets:
            reference_point, candidate_point = (_at_budget(trial, evaluated, limit) for trial in trials)
            points.append(dict(limit_gpu_hours=limit, reference=reference_point, candidate=candidate_point))
            selections.append((reference_point["step"], candidate_point["step"]))
    paired = compare(
        list(candidate_panels),
        against=list(reference_panels),
        draws=draws,
        step_pairs=list(dict.fromkeys(selections)),
    )
    curves = [
        _curve(trial, panel["steps"], target_hits)
        for trial, panel in zip(trials, (base, paired), strict=True)
    ]
    held_out = dict(
        panel_sha256=paired["panel_sha256"],
        sampling=paired["sampling"],
        native_panel=dict(NATIVE_PANEL),
        **dict(zip(ROLES, curves, strict=True)),
        paired=[dict(step=row["step"], **row["against"]) for row in paired["steps"]],
    )
    # Matched draws on identical initial weights provide a negative control.
    # Keep observed learning curves and throughput even if this check fails.
    zero = next(row for row in held_out["paired"] if row["step"] == 0)
    score_withheld = []
    if not zero["same_policy"]:
        score_withheld.append("initial adapters differ")
    elif zero.get("gained") or zero.get("lost"):
        score_withheld.append("the same initial policy had different success outcomes on matched cases")
    held_out["withheld"] = score_withheld
    if budgets:
        blocked = list(dict.fromkeys(withheld + score_withheld))
        if not blocked:
            scores = {role: {row["step"]: row for row in held_out[role]["steps"]} for role in ROLES}
            pairs = {(p["reference_step"], p["candidate_step"]): p for p in paired["step_pairs"]}
            for point, key in zip(points, selections, strict=True):
                for role in ROLES:
                    row = scores[role][point[role]["step"]]
                    point[role].update(n=row["n"], hits=row["hits"], mean_reward=row["mean_reward"])
                point["paired"] = pairs[key]
        held_out["gpu_budgets"] = dict(requested=budgets, withheld=blocked, points=[] if blocked else points)
    if target_hits is not None:
        first = [curve["first_target"] for curve in curves]
        # A policy that meets the target before training says nothing about learning speed.
        learned = all(row and row["step"] for row in first)
        held_out.update(
            target_hits=target_hits,
            time_to_target_ratio=(
                _ratio(first[0]["training_s"], first[1]["training_s"])
                if learned and not withheld and not score_withheld
                else None
            ),
        )
    return dict(result, held_out=held_out)
