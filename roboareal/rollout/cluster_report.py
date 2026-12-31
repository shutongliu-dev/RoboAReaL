"""Summarize episodes sampled and scored by AReaL workers.

Check the learner and controller ledgers for group acceptance and policy updates."""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from collections.abc import Collection
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from roboareal.metrics import percentiles, truncated_outcomes

from .training_report import Trial, load_trial, summarize_trial, work_fields

_NATIVE_ID = re.compile(r"[0-9a-f]{32}")
_AGENT_LABEL = re.compile(r"[A-Za-z][A-Za-z0-9_.-]{0,23}")
_LIMIT = 2**63


@dataclass(frozen=True)
class _Sample:
    """The allowlisted receipt fields. Unknown or invalid optional values are None."""

    worker: str
    agent: str
    reward: float
    slot: int | None
    revision: int | None
    digest: str | None
    dispatch: tuple[str, int, int] | None
    gpu: int | None
    stop: str | None
    transport_closed: bool
    rejected_tool_calls: int | None
    tool_calls: int | None
    invalid_programs: int | None
    physics_steps: int | None
    reused: bool | None
    success: bool | None
    truncated: bool
    span: tuple[int, int] | None
    tail_ns: int | None
    cache: Counter


def _natural(value: Any) -> int | None:
    return value if type(value) is int and 0 <= value < _LIMIT else None


def _dict(value: Any) -> dict:
    return value if isinstance(value, dict) else {}


def _ratio(part: float, whole: float) -> float | None:
    return round(part / whole, 6) if whole else None


def _timing(record: dict) -> tuple[tuple[int, int] | None, int | None]:
    """Return the agent process span and its tail after the terminal action.

    Without an earlier terminal action, the runtime marks the episode terminal just
    after process exit. That is a zero tail, not a negative one.
    """
    start, end, terminal = (_natural(record.get(k)) for k in ("start_ns", "end_ns", "terminal_ns"))
    if start is None or end is None or end < start:
        return None, None
    tail = max(0, end - terminal) if terminal is not None and terminal >= start else None
    return (start, end), tail


def _cache(metrics: dict) -> Counter:
    counts: Counter = Counter()
    if isinstance(reset := metrics.get("reset"), dict):
        counts["resets"] += 1
        counts["reset_camera_sets_reused"] += reset.get("images_reused") is True
    transitions = metrics.get("transitions")
    for item in transitions if isinstance(transitions, list) else ():
        if type(reused := _dict(item).get("reused")) is not bool:
            continue
        counts["transition_chunks"] += 1
        counts["transition_chunks_reused"] += reused
        controls, shared = _natural(item.get("controls")), _natural(item.get("reused_controls"))
        if controls is not None and shared is not None and shared <= controls:
            counts["controls"] += controls
            counts["controls_reused"] += shared
    return counts


def _load(path: Path, worker: str) -> _Sample | None:
    """Parse one receipt, or return None if it is unreadable or has no finite reward."""
    try:
        row = _dict(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, ValueError, RecursionError):
        return None
    reward = row.get("reward")
    if type(reward) not in (int, float) or not abs(reward) < _LIMIT:
        return None
    agent, reused, metrics = row.get("agent"), row.get("worker_reused"), _dict(row.get("metrics"))
    success = metrics.get("success")
    span, tail = _timing(_dict(row.get("timing")))
    ticket = _dict(row.get("dispatch"))
    dispatch = None
    if "dispatch" in row:
        token = ticket.get("id")
        size, index = _natural(ticket.get("size")), _natural(ticket.get("sample"))
        if (
            not isinstance(token, str)
            or not _NATIVE_ID.fullmatch(token)
            or not size
            or index is None
            or index >= size
        ):
            return None
        dispatch = (token, size, index)
    policy = _dict(row.get("policy"))
    digest = policy.get("weight_sha256")
    return _Sample(
        worker=worker,
        agent=agent if isinstance(agent, str) and _AGENT_LABEL.fullmatch(agent) else "other",
        reward=reward,
        slot=_natural(row.get("slot")),
        revision=_natural(policy.get("revision")),
        digest=digest if isinstance(digest, str) and re.fullmatch("[a-f0-9]{64}", digest) else None,
        dispatch=dispatch,
        gpu=_natural(row.get("render_gpu")),
        stop=metrics.get("ura_stop")
        if metrics.get("ura_stop") in ("environment_terminal", "agent_finished", "max_turns")
        else None,
        transport_closed=metrics.get("ura_transport_closed") is True,
        rejected_tool_calls=_natural(metrics.get("ura_rejected_tool_calls")),
        tool_calls=len(row["tool_calls"]) if isinstance(row.get("tool_calls"), list) else None,
        invalid_programs=_natural(metrics.get("invalid")),
        physics_steps=_natural(metrics.get("physics_steps")),
        reused=reused if type(reused) is bool else None,
        success=success if type(success) is bool else None,
        truncated=metrics.get("truncated") is True,
        span=span,
        tail_ns=tail,
        cache=_cache(metrics),
    )


def _folders(path: Path) -> list[Path]:
    try:
        return sorted(p for p in path.iterdir() if p.is_dir())
    except FileNotFoundError:
        return []


def _scan(folder: Path, worker: str) -> tuple[list[_Sample], Counter] | None:
    """Read one worker, or return None for a directory that is not a worker."""
    samples, issues, found = [], Counter(), False
    for episode in _folders(folder):
        receipt = episode / "episode.json"
        if receipt.exists():
            found = True
            sample = _load(receipt, worker)
            if sample is None:
                issues["malformed"] += 1
            else:
                samples.append(sample)
        elif _NATIVE_ID.fullmatch(episode.name):
            found = True
            issues["unfinished"] += 1
    return (samples, issues) if found or _NATIVE_ID.fullmatch(folder.name) else None


def _durations(samples: list[_Sample]) -> list[float]:
    return [(s.span[1] - s.span[0]) / 1e9 for s in samples if s.span]


def _program_activity(samples):
    """Distinguish invalid policy actions from process errors and reset work."""
    measured = [s for s in samples if s.invalid_programs is not None and s.physics_steps is not None]
    if not measured:
        return {}
    invalid = [s.invalid_programs for s in measured]
    stalled = [s for s in measured if s.physics_steps == 0 and s.invalid_programs]
    durations = _durations(stalled)
    return dict(
        program_activity=dict(
            reported_episodes=len(measured),
            physics_steps=sum(s.physics_steps for s in measured),
            invalid_programs=sum(invalid),
            episodes_with_invalid=sum(n > 0 for n in invalid),
            max_invalid_per_episode=max(invalid),
            zero_step_episodes=sum(s.physics_steps == 0 for s in measured),
            invalid_without_steps=dict(
                episodes=len(stalled),
                invalid_programs=sum(s.invalid_programs for s in stalled),
                timed_episodes=len(durations),
                total_s=round(sum(durations), 6) if durations else None,
            ),
        )
    )


def _policy_sampling(trial: Trial, complete: dict) -> dict:
    """Measure group filtering at the sampling policy, even for asynchronous updates."""
    weights = {0: trial.initial_sha256, **{u.revision: u.weight_sha256 for u in trial.updates}}
    trained = {token for u in trial.updates for token in u.dispatches}
    revisions = defaultdict(Counter)
    missing = 0
    for token, event in trial.settled.items():
        revision = _natural(event.get("revision"))
        digest = weights.get(revision)
        # After a rollback, the same revision number can identify different weights.
        if not digest or digest != event.get("weight_sha256"):
            missing += 1
            continue
        counts = revisions[revision]
        counts["settled"] += 1
        counts["trained"] += token in trained
        counts[event["reason"] or "informative"] += 1
        if event["reason"] != "equal_reward":
            continue
        rows = complete.get(token)
        if (
            not rows
            or len(rows) != event.get("size")
            or (rows[0].revision, rows[0].digest) != (revision, digest)
            or len({s.reward for s in rows}) != 1
        ):
            counts["unverified"] += 1
        else:
            counts[{0: "all_zero", 1: "all_one"}.get(rows[0].reward, "other_reward")] += 1
    return dict(
        unattributed_groups=missing,
        policies=[
            dict(
                revision=revision,
                settled=c["settled"],
                informative=c["informative"],
                informative_fraction=_ratio(c["informative"], c["settled"]),
                trained=c["trained"],
                failed=c["failed"],
                stale=c["stale"],
                cancelled=c["cancelled"],
                equal_reward=c["equal_reward"],
                all_zero=c["all_zero"],
                all_one=c["all_one"],
                other_reward=c["other_reward"],
                unverified=c["unverified"],
            )
            for revision, c in sorted(revisions.items())
        ],
    )


def _group_tail(complete):
    """The last active member's time after its peers finish, excluding dispatch gaps."""
    tails, spreads, spans = [], [], []
    for rows in complete.values():
        if len(rows) < 2 or any(r.span is None for r in rows):
            continue
        # Different workers need not share a host clock.
        if len({r.worker for r in rows}) != 1:
            continue
        intervals = sorted((r.span for r in rows), key=lambda span: span[1])
        start, end = intervals[-1]
        starts = [a for a, _ in intervals]
        tails.append((end - max(start, intervals[-2][1])) / 1e9)
        spreads.append((max(starts) - min(starts)) / 1e9)
        spans.append((end - min(starts)) / 1e9)
    return dict(
        measured=len(tails),
        excluded=len(complete) - len(tails),
        last_member_s=percentiles(tails),
        start_spread_s=percentiles(spreads),
        group_span_s=percentiles(spans),
        last_member_fraction=_ratio(sum(tails), sum(spans)),
    )


def _groups(samples: list[_Sample], trial: Trial | None):
    """Classify samples, then link intact receipts to published learner steps."""
    groups = defaultdict(list)
    counts = dict(complete=0, equal_reward=0, incomplete=0, inconsistent=0, ungrouped_episodes=0)
    complete = {}
    for sample in samples:
        if sample.dispatch is None:
            counts["ungrouped_episodes"] += 1
        else:
            groups[sample.dispatch[0]].append(sample)
    for token, rows in groups.items():
        sizes = {s.dispatch[1] for s in rows}
        indices = {s.dispatch[2] for s in rows}
        policies = {(s.revision, s.digest) for s in rows}
        if (
            len(sizes) != 1
            or len(indices) != len(rows)
            or len(policies) != 1
            or rows[0].revision is None
            or rows[0].digest is None
        ):
            counts["inconsistent"] += 1
        elif len(rows) < rows[0].dispatch[1]:
            counts["incomplete"] += 1
        else:
            counts["complete"] += 1
            counts["equal_reward"] += len({s.reward for s in rows}) == 1
            complete[token] = rows
    tail = _group_tail(complete)
    if trial is None or not trial.accounting or trial.problems:
        return counts, None, None, tail

    # A sampled group can be filtered, queued, expired or superseded during
    # recovery. Start from the updates that survived, never from sample counts.
    fields = work_fields(trial.updates)
    agents = {
        name: dict(groups=0, episodes=0, **dict.fromkeys(fields, 0))
        for name in sorted({s.agent for s in samples})
    }
    published = defaultdict(list)
    missing = 0
    for update in trial.updates:
        for token in update.dispatches:
            rows = complete.get(token)
            event = trial.settled[token]
            if (
                not rows
                or len(rows) != event.get("size")
                or len(rows) * len(update.dispatches) != update.episodes
                or len({s.agent for s in rows}) != 1
                or len({s.reward for s in rows}) == 1
                or (rows[0].revision, rows[0].digest) != (event["revision"], event["weight_sha256"])
            ):
                missing += 1
                continue
            owner = agents[rows[0].agent]
            published[rows[0].agent].extend(rows)
            owner["groups"] += 1
            owner["episodes"] += len(rows)
            for key in fields:
                owner[key] += update.work[token][key]
    for agent, rows in published.items():
        agents[agent].update(_program_activity(rows))
    return counts, dict(by_agent=agents, unattributed_groups=missing), _policy_sampling(trial, complete), tail


def _outcomes(samples: list[_Sample]) -> dict:
    """Rewards, simulator success and nearest-rank duration percentiles."""
    tailed = [s for s in samples if s.span and s.tail_ns is not None]
    tail = sum(s.tail_ns for s in tailed) / 1e9
    graded = [s.success for s in samples if s.success is not None]
    rejected = [s.rejected_tool_calls for s in samples if s.rejected_tool_calls is not None]
    tools = [s.tool_calls for s in samples if s.tool_calls is not None]
    return {
        "sampled_episodes": len(samples),
        "terminal_tail": {
            "episodes": len(tailed),
            "total_s": round(tail, 6) if tailed else None,
            "duration_fraction": _ratio(tail, sum(_durations(tailed))),
        },
        "tool_calls": dict(
            reported_episodes=len(tools),
            total=sum(tools),
            maximum=max(tools, default=None),
            **percentiles(tools),
        ),
        "ura_stops": dict(Counter(s.stop for s in samples if s.stop)),
        "ura_transport_closed": sum(s.transport_closed for s in samples),
        "ura_rejected_tool_calls": {
            "reported_episodes": len(rejected),
            "affected_episodes": sum(n > 0 for n in rejected),
            "calls": sum(rejected),
        },
        "mean_reward": _ratio(sum(s.reward for s in samples), len(samples)),
        "simulator_success": {
            "reported": len(graded),
            "successes": sum(graded),
            "rate": _ratio(sum(graded), len(graded)),
        },
        "truncated": sum(s.truncated for s in samples),
        "truncated_outcomes": truncated_outcomes(s.success for s in samples if s.truncated),
        **_program_activity(samples),
        "duration_s": percentiles(_durations(samples), points=(50, 95), digits=6),
    }


def _summary(samples: list[_Sample], issues: Counter) -> dict:
    timed = [s for s in samples if s.span]
    wall = (max(s.span[1] for s in timed) - min(s.span[0] for s in timed)) / 1e9 if timed else 0
    known = [s.reused for s in samples if s.reused is not None]
    cache: Counter = Counter()
    for sample in samples:
        cache.update(sample.cache)
    return {
        **_outcomes(samples),
        "unfinished_episodes": issues["unfinished"],
        "malformed_receipts": issues["malformed"],
        "timed_episodes": len(timed),
        "wall_s": round(wall, 6) if timed else None,
        "sampled_episodes_per_s": _ratio(len(timed), wall),
        "mean_concurrency": _ratio(sum(_durations(timed)), wall),
        "policy_revisions": dict(
            Counter("unrecorded" if s.revision is None else str(s.revision) for s in samples)
        ),
        "slot_reuse": {"reported": len(known), "reused": sum(known), "rate": _ratio(sum(known), len(known))},
        "cache": dict(cache) or None,
    }


def _imbalance(loads: Collection[float]) -> dict:
    """Peak over mean load. 1.0 is balanced, and None means there is no load."""
    return {"n": len(loads), "max_over_mean": _ratio(max(loads, default=0) * len(loads), sum(loads))}


def cluster_report(root: Path, *, rollout_timing=False) -> dict:
    """Summarize ``root/<worker-id>/<episode-id>/episode.json`` without modifying it.

    * Counts and rewards cover sampled episodes. ``accepted_groups`` and ``updates``
      count groups in published updates, from the trial's ledgers under ``training``.
      They are None for runs without ledgers and are never inferred from receipts.
    * ``training_mix`` attributes only published groups with matching episode receipts.
      It is None if the trial lacks reliable accounting. Missing or conflicting
      receipts cannot change the total number of trained groups.
    * ``sampling_by_policy`` counts settled groups by sampling revision and weight
      digest. Only intact, matching receipts explain an equal reward. The fraction
      uses all settled groups for that policy, including errors and cancellations.
    * Durations cover the agent process, excluding setup and slot waits. Wall time
      runs from the first start to the last end, including idle gaps, so overlapping
      workers are not summed. Clock skew between hosts affects the overall value.
    * Throughput is timed sampled episodes over wall time, not training throughput.
      Receipts without valid timing still count everywhere else.
    * ``unfinished_episodes`` are native episode directories without a receipt.
      They may be running or failed, which cannot be distinguished here.
    * The terminal tail is process time after the terminal action.
    * Render ordinals are host-local. Pools may share a device. Slot imbalance covers
      only slots seen in receipts. Equal-reward groups are a subset of complete groups.
    * ``cache`` holds raw counts, or None if no receipt reports cache metrics.
    * With ``rollout_timing``, intersect gateway activity with controller waits
      on one host. Overlapping phases do not add up to the elapsed time.

    Workers get ordinal labels in directory order, which can shift as workers join.
    Agent names that are not short plain labels are grouped under ``other``.
    """
    samples: list[_Sample] = []
    issues: Counter = Counter()
    workers, episodes, busy = {}, [], []
    for folder in _folders(Path(root)):
        label = f"worker-{len(workers)}"
        scanned = _scan(folder, label)
        if scanned is None:
            continue
        rows, problems = scanned
        workers[label] = _summary(rows, problems)
        workers[label]["render_gpus"] = sorted({s.gpu for s in rows if s.gpu is not None})
        episodes.append(len(rows))
        if seconds := _durations(rows):
            busy.append(sum(seconds))
        samples.extend(rows)
        issues.update(problems)
    agents = defaultdict(list)
    for sample in samples:
        agents[sample.agent].append(sample)
    slots = Counter((s.worker, s.slot) for s in samples if s.slot is not None)
    trial = load_trial(root)
    training = summarize_trial(trial)
    sampled_groups, training_mix, sampling_by_policy, tail = _groups(samples, trial)
    extra = {}
    if rollout_timing:
        from .trace_time import rollout_activity

        extra["rollout_timing"] = rollout_activity(Path(root), trial)
    return {
        "scope": "sampled_episodes",
        **extra,
        "accepted_groups": training.get("trained_groups") if training else None,
        "updates": training.get("updates") if training else None,
        "training": training,
        "overall": _summary(samples, issues),
        "sampled_groups": sampled_groups,
        "group_tail": tail,
        "sampling_by_policy": sampling_by_policy,
        "training_mix": training_mix,
        "workers": workers,
        "by_agent": {name: _outcomes(rows) for name, rows in sorted(agents.items())},
        "imbalance": {
            "gpu_recorded": any(s.gpu is not None for s in samples),
            "worker_episodes": _imbalance(episodes),
            "worker_busy_s": _imbalance(busy),
            "slot_episodes": _imbalance(slots.values()),
        },
    }
