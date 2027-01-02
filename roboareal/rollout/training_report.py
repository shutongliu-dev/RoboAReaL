"""Reconstruct learner activity from the ledgers of one native trial, offline.

An update counts once actor rank zero reported an applied optimizer step and the
controller then finished publishing the same revision. Sampled groups, accepted
groups and optimizer steps without a publication are listed separately.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from roboareal.metrics import percentiles

from .ledger import LOGP_ERROR_LIMITS, WORKER_FILE, launches, read_ledger, role_path

_REASONS = ("equal_reward", "stale", "failed", "cancelled")
WORK_FIELDS = ("calls", "input_tokens", "response_tokens")
_PREFIX_FIELDS = ("learner_rows", "unpacked_input_tokens")
_PLACEMENT = (
    "scheduler",
    "nodes",
    "gpus_per_node",
    "allocated_gpus",
    "actor",
    "rollout",
    "max_concurrent_rollouts",
    "workers_per_gpu",
)


@dataclass
class Update:
    """One published revision with the groups its optimizer step consumed."""

    revision: int
    weight_sha256: str
    lags: list[int]
    episodes: int
    tokens: int
    dispatches: list[str]
    batch_started_ns: int
    batch_ready_ns: int
    step_ns: int
    publish_started_ns: int
    published_ns: int
    # Controller seconds over all launches so far, without the time between them.
    active_s: float = 0.0
    # Optional on older ledgers. These counts exclude padding for rank synchronization.
    work: dict[str, dict] | None = None
    logp_error: tuple[float, float] | None = None
    completions: tuple[int, int] | None = None


@dataclass
class Trial:
    """Events of one trial. ``problems`` make totals lower bounds or unusable."""

    launches: list[dict] = field(default_factory=list)
    updates: list[Update] = field(default_factory=list)
    superseded: int = 0
    unpublished: int = 0
    expired: dict[str, int] = field(default_factory=dict)
    settled: dict[str, dict] = field(default_factory=dict)
    initial_sha256: str | None = None
    problems: Counter = field(default_factory=Counter)
    accounting: bool = True


def _load(path: Path, problems: Counter, label: str) -> list[dict]:
    try:
        events, damage = read_ledger(path)
    except FileNotFoundError:
        return []
    for name in ("corrupt_lines", "lost_records", "torn_tail"):
        if damage[name]:
            problems[f"{label}_{name}"] += damage[name]
    return events


def _group_work(step: dict) -> dict | None:
    """Read all ranks of a measured step, accepting legacy steps without measurements."""
    groups = step["groups"]
    packed = any(key in row for row in groups for key in _PREFIX_FIELDS)
    if not packed and not any({"rank", "calls", "input_tokens"}.intersection(row) for row in groups):
        return None
    counts = step.get("rank_tokens")
    if not isinstance(counts, list) or not counts or any(type(n) is not int or n < 1 for n in counts):
        raise ValueError("Missing per-rank token counts")
    work, observed = {}, [0] * len(counts)
    for row in groups:
        rank, calls, inputs = row.get("rank"), row.get("calls"), row.get("input_tokens")
        responses = row["tokens"]
        if (
            any(type(n) is not int for n in (rank, calls, inputs, responses, row["episodes"]))
            or not 0 <= rank < len(counts)
            or not 0 < row["episodes"] <= calls <= responses
            or inputs < calls + responses
        ):
            raise ValueError("Invalid rank or token counts")
        observed[rank] += responses
        work[row["dispatch"]] = dict(rank=rank, calls=calls, input_tokens=inputs, response_tokens=responses)
        if packed:
            rows, unpacked = (row.get(k) for k in _PREFIX_FIELDS)
            if (
                type(rows) is not int
                or type(unpacked) is not int
                or not row["episodes"] <= rows <= calls
                or not inputs <= unpacked <= inputs * (calls - rows + 1)
                or (rows == calls) != (inputs == unpacked)
            ):
                raise ValueError("Inconsistent prefix sharing counters")
            work[row["dispatch"]].update(learner_rows=rows, unpacked_input_tokens=unpacked)
    if observed != counts or len(work) != len(groups):
        raise ValueError("Training work disagrees with the rank totals")
    return work


def work_fields(updates: list[Update]) -> tuple[str, ...]:
    """Only surface measurements available throughout the published history."""
    if not updates or not all(update.work for update in updates):
        return ()
    if all("learner_rows" in row for update in updates for row in update.work.values()):
        return WORK_FIELDS + _PREFIX_FIELDS
    return WORK_FIELDS


def _workload(updates: list[Update]) -> dict | None:
    """Mean of per-update peak/mean ratios, so changing rank owners cannot hide skew."""
    fields = work_fields(updates)
    if not fields:
        return None
    totals, skew = Counter(), Counter()
    for update in updates:
        for key in fields:
            ranks = Counter()
            for group in update.work.values():
                ranks[group["rank"]] += group[key]
            total = sum(ranks.values())
            totals[key] += total
            skew[key] += max(ranks.values()) * len(ranks) / total
    return dict(totals, rank_peak_over_mean={k: round(v / len(updates), 6) for k, v in skew.items()})


def _logp_error(step, trial):
    """Read maxima of the per-group mean and 95th percentile, when available."""
    if "logp_error" not in step:
        return None
    error = step["logp_error"]
    # The training check uses float32. Its representation of 0.15 is 0.15000000596...
    if (
        not isinstance(error, list)
        or len(error) != len(LOGP_ERROR_LIMITS)
        or not all(
            type(x) in (float, int) and 0 <= x <= limit + 1e-8
            for x, limit in zip(error, LOGP_ERROR_LIMITS, strict=True)
        )
        or not any(g["revision"] == step["version"] for g in step["groups"])
    ):
        trial.problems["invalid_logp_error"] += 1
        return None
    return tuple(error)


def _launch(events: list[dict], steps: dict[int, dict], trial: Trial) -> list[Update]:
    """Match batch, optimizer step and publication of each revision in one launch."""
    updates, batch = [], None
    used = set()
    for event in events:
        kind = event["kind"]
        if kind == "initial":
            if trial.initial_sha256 not in (None, event["weight_sha256"]):
                trial.problems["initial_policy_changed"] += 1
            trial.initial_sha256 = event["weight_sha256"]
        elif kind == "batch":
            batch = event
            trial.expired.update((token, event["version"] - revision) for token, revision in event["expired"])
        elif kind == "published":
            step, taken, batch = steps.get(event["revision"]), batch, None
            if step is None or taken is None or taken["version"] != step["version"]:
                # Recovery republishes its checkpoint without training. Anything
                # else means that a record is missing.
                if taken is not None:
                    trial.problems["publication_without_step"] += 1
                continue
            used.add(event["revision"])
            consumed = Counter((g["dispatch"], g["revision"]) for g in step["groups"])
            if (
                not step["applied"]
                or step["version"] + 1 != event["revision"]
                or consumed != Counter(map(tuple, taken["groups"]))
            ):
                trial.problems["batch_and_step_disagree"] += 1
                continue
            try:
                work = _group_work(step)
            except ValueError:
                trial.problems["invalid_learner_workload"] += 1
                work = None
            # All three snapshots come from the controller, even on different learner and rollout hosts.
            completions = None
            if "completed_groups" in taken and "completed_before_publish" in event:
                start, mid = taken["completed_groups"], event["completed_before_publish"]
                end = event["queue"]["accepted"] + event["queue"]["rejected"]
                if 0 <= start <= mid <= end:
                    completions = mid - start, end - mid
                else:
                    trial.problems["rollout_counter_regressed"] += 1
            updates.append(
                Update(
                    completions=completions,
                    work=work,
                    logp_error=_logp_error(step, trial),
                    revision=event["revision"],
                    weight_sha256=event["weight_sha256"],
                    lags=[step["version"] - g["revision"] for g in step["groups"]],
                    episodes=sum(g["episodes"] for g in step["groups"]),
                    tokens=sum(g["tokens"] for g in step["groups"]),
                    dispatches=[g["dispatch"] for g in step["groups"]],
                    batch_started_ns=taken["started_ns"],
                    batch_ready_ns=taken["at_ns"],
                    step_ns=step["at_ns"],
                    publish_started_ns=event["started_ns"],
                    published_ns=event["at_ns"],
                )
            )
    trial.unpublished += len(steps.keys() - used)
    return updates


def load_trial(root: Path) -> Trial | None:
    """Read every ledger. None means that the run predates them."""
    root, trial = Path(root), Trial()
    names = launches(root)
    if not names:
        return None
    for name in names:
        events = _load(role_path(root, "controller", name), trial.problems, "controller")
        learner = _load(role_path(root, "learner", name), trial.problems, "learner")
        if not events or events[0]["kind"] != "open":
            trial.problems["unreadable_launch"] += 1
            continue
        header, last = events[0], events[-1]
        trial.accounting &= header["accounting"]
        if any(b["at_ns"] < a["at_ns"] for a, b in zip(events, events[1:])):
            trial.problems["controller_clock_regressed"] += 1
        # Recovery abandons every update after its checkpoint, even if the new
        # launch stops before training them again.
        for event in events:
            if event["kind"] == "recovered":
                kept = [u for u in trial.updates if u.revision <= event["revision"]]
                trial.superseded += len(trial.updates) - len(kept)
                trial.updates = kept
        updates = _launch(events, {e["revision"]: e for e in learner if e["kind"] == "step"}, trial)
        earlier = sum(entry["seconds"] for entry in trial.launches)
        for update in updates:
            update.active_s = earlier + (update.published_ns - header["at_ns"]) / 1e9
        trial.updates += updates
        trial.launches.append(
            dict(
                status=last["status"] if last["kind"] == "finished" else "running_or_killed",
                error=last.get("error"),
                seconds=(last["at_ns"] - header["at_ns"]) / 1e9,
                allocated_gpus=header["allocated_gpus"],
                groups_per_batch=header["groups_per_batch"],
                samples_per_group=header["samples_per_group"],
                max_lag=header["max_lag"],
                # Recovery may continue elsewhere, so the receipt covers only the first launch.
                deployment={k: header.get(k) for k in _PLACEMENT},
                source_sha256=header.get("source_sha256"),
                queue=next((e["queue"] for e in reversed(events) if e["kind"] == "published"), None),
            )
        )
    for path in sorted(root.glob(f"*/{WORKER_FILE}")):
        for event in _load(path, trial.problems, "worker"):
            if event["kind"] == "group":
                if event["dispatch"] in trial.settled:
                    trial.problems["duplicate_dispatch"] += 1
                trial.settled[event["dispatch"]] = event
    _check(trial)
    return trial


def _check(trial: Trial) -> None:
    revisions = [u.revision for u in trial.updates]
    if revisions and revisions != list(range(1, len(revisions) + 1)):
        trial.problems["revision_gap"] += 1
    used = [token for update in trial.updates for token in update.dispatches]
    if len(set(used)) != len(used) or trial.expired.keys() & set(used):
        trial.problems["group_used_twice"] += 1
    limit = max((entry["max_lag"] for entry in trial.launches), default=0)
    if any(not 0 <= lag <= limit for update in trial.updates for lag in update.lags):
        trial.problems["lag_out_of_bounds"] += 1
    sizes = {(e["groups_per_batch"], e["groups_per_batch"] * e["samples_per_group"]) for e in trial.launches}
    if any((len(u.dispatches), u.episodes) not in sizes for u in trial.updates):
        trial.problems["unexpected_batch_size"] += 1
    weights = {0: trial.initial_sha256}
    for update in trial.updates:
        for token, lag in zip(update.dispatches, update.lags, strict=True):
            event = trial.settled.get(token)
            revision = update.revision - 1 - lag
            if event is None:
                trial.problems["untraced_groups"] += 1
            elif event["reason"] is not None:
                trial.problems["rejected_group_trained"] += 1
            # A missing intermediate revision is already reported as a gap.
            elif event["revision"] != revision or (
                revision in weights and event["weight_sha256"] != weights[revision]
            ):
                trial.problems["behavior_policy_mismatch"] += 1
        weights[update.revision] = update.weight_sha256


def _seconds(pairs) -> dict:
    values = [(end - start) / 1e9 for start, end in pairs]
    return dict(n=len(values), total=round(sum(values), 6), **percentiles(values))


def _phases(updates: list[Update], settled: dict) -> dict:
    """Controller-clock phases. Queue time also depends on worker clocks."""
    waited = [(settled[t]["at_ns"], u.batch_ready_ns) for u in updates for t in u.dispatches if t in settled]
    return dict(
        rollout_wait_s=_seconds((u.batch_started_ns, u.batch_ready_ns) for u in updates),
        train_s=_seconds((u.batch_ready_ns, u.publish_started_ns) for u in updates),
        publish_s=_seconds((u.publish_started_ns, u.published_ns) for u in updates),
        group_queue_s=_seconds(waited),
    )


def _bottleneck(phases: dict) -> dict:
    totals = {key: phases[f"{key}_s"]["total"] for key in ("rollout_wait", "train", "publish")}
    whole = sum(totals.values())
    return {key: round(value / whole, 6) if whole else None for key, value in totals.items()}


def shortfall(report: dict | None, updates: int) -> list[str]:
    """Why a trial, for example a smoke run, does not support a longer launch."""
    if updates < 1:
        return ["require-updates must be positive"]
    if report is None or not report["accounting"]:
        return ["no group accounting"]
    reasons = []
    if not report["verified"]:
        reasons.append("inconsistent records " + ", ".join(sorted(report["problems"])))
    last = report["launches"][-1] if report["launches"] else dict(status="unreadable", error=None)
    if last["status"] != "completed":
        reasons.append(
            f"last launch is {last['status']}" + (f" with {last['error']}" if last["error"] else "")
        )
    if report["updates"] < updates:
        reasons.append(f"{report['updates']} of {updates} updates were published")
    return reasons


def training_report(root: Path) -> dict | None:
    """Aggregate one trial. Hours and GPU hours cover every launch, including failures."""
    return summarize_trial(load_trial(root))


def summarize_trial(trial: Trial | None) -> dict | None:
    """Use the same snapshot for statistics, timings and policy identities."""
    if trial is None:
        return None
    groups = Counter(event["reason"] or "informative" for event in trial.settled.values())
    errors: Counter = Counter()
    for event in trial.settled.values():
        errors.update(event["errors"])
    seconds = sum(e["seconds"] for e in trial.launches)
    gpu_hours = sum(e["seconds"] * e["allocated_gpus"] for e in trial.launches) / 3600
    updates = trial.updates
    trained = [token for update in updates for token in update.dispatches]
    phases = _phases(updates, trial.settled)
    report = dict(
        launches=[
            {k: v for k, v in e.items() if k in ("status", "error", "seconds", "allocated_gpus", "queue")}
            for e in trial.launches
        ],
        accounting=trial.accounting,
        verified=trial.accounting and not trial.problems,
        problems=dict(trial.problems),
        controller_hours=round(seconds / 3600, 6),
        allocated_gpu_hours=round(gpu_hours, 6),
        settled_groups=dict(
            total=len(trial.settled),
            informative=groups["informative"],
            **{reason: groups[reason] for reason in _REASONS},
        ),
        failure_types=dict(errors),
    )
    if not trial.accounting:
        return report
    if workload := _workload(updates):
        report["workload"] = workload
    measured = [u.completions for u in updates if u.completions is not None]
    if measured:
        report["rollout_completions"] = dict(
            measured_updates=len(measured),
            updates_with_completions_during_train=sum(train > 0 for train, _ in measured),
            during_train=sum(train for train, _ in measured),
            during_publish=sum(publish for _, publish in measured),
        )
    current = [u for u in updates if 0 in u.lags]
    if current and all(u.logp_error is not None for u in current):
        report["logp_error"] = dict(
            current_groups=sum(u.lags.count(0) for u in current),
            max_group_mean=max(u.logp_error[0] for u in current),
            max_group_p95=max(u.logp_error[1] for u in current),
        )
    return dict(
        report,
        updates=len(updates),
        revision=updates[-1].revision if updates else 0,
        superseded_updates=trial.superseded,
        unpublished_steps=trial.unpublished,
        initial_sha256=trial.initial_sha256,
        final_sha256=updates[-1].weight_sha256 if updates else trial.initial_sha256,
        trained_groups=len(trained),
        expired_in_queue=len(trial.expired),
        trained_episodes=sum(u.episodes for u in updates),
        trained_tokens=sum(u.tokens for u in updates),
        # Still queued, trained by a superseded update, or lost with a controller.
        informative_untrained=len(
            {t for t, e in trial.settled.items() if e["reason"] is None} - set(trained) - trial.expired.keys()
        ),
        policy_lag=dict(sorted(Counter(str(lag) for u in updates for lag in u.lags).items())),
        updates_per_hour=round(3600 * len(updates) / seconds, 6) if seconds and updates else None,
        gpu_hours_per_update=round(gpu_hours / len(updates), 6) if updates else None,
        phases=phases,
        loop_share=_bottleneck(phases),
    )
