"""Inspect saved panels and recover verified scores without running a model."""

from collections import Counter
import json
from pathlib import Path
import sys

from roboareal.backends.journal import RunJournal, read_json
from roboareal.backends.publication import store_json
from roboareal.inference.draws import schedule, validate as validate_draws
from .evaluate import case_record, summarize

_ERRORS = (AttributeError, KeyError, OSError, OverflowError, RecursionError, TypeError, ValueError)
_STATS = ("n", "hits", "mean_reward", "truncated", "calls", "images")


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _finite(value) -> bool:
    return type(value) in (int, float) and abs(value) <= sys.float_info.max


def _count(value) -> bool:
    return type(value) is int and value >= 0


def _text(value) -> bool:
    return isinstance(value, str) and bool(value)


def _flag(value) -> bool:
    return value is None or type(value) is bool


_FIELDS = dict(
    agent=_text,
    episode=_text,
    reward=_finite,
    success=_flag,
    truncated=_flag,
    calls=_count,
    images=_count,
    tools=lambda value: isinstance(value, list) and all(isinstance(t, str) for t in value),
)


def _load_plan(root: Path) -> dict:
    try:
        plan = read_json(root / "evaluation-plan.json")
        tasks, steps, digests = plan["tasks"], plan["steps"], plan["digests"]
        sampling = plan.get("sampling")
        valid = (
            all(isinstance(v, list) and v for v in (tasks, steps, digests))
            and all(map(_count, steps))
            and len(set(steps)) == len(steps) == len(digests)
            and _text(plan["source"])
            and all(map(_text, digests))
            and len(set(map(canonical, tasks))) == len(tasks)
            and (sampling is None or sampling == schedule(sampling["seed"]))
        )
    except _ERRORS:
        valid = False
    if not valid:  # Raised outside the handler so that no path is chained.
        raise ValueError("Missing or invalid evaluation plan")
    return plan


def _load_summaries(root: Path, steps: list[int]) -> tuple[str, dict[int, dict]]:
    """An interrupted evaluation stores a prefix of the planned steps."""
    path = root / "evaluation.json"
    if not path.exists():
        return "missing", {}
    try:
        entries = read_json(path)
        found = [entry["step"] for entry in entries]
    except _ERRORS:
        return "invalid", {}
    if not isinstance(entries, list) or not all(map(_count, found)):
        return "invalid", {}
    by_step = dict(zip(found, entries))
    if found != steps[: len(found)]:
        return "unexpected", by_step
    return ("complete" if len(found) == len(steps) else "partial"), by_step


def _row_error(row, task, digest: str, sampling: dict | None) -> str | None:
    if (
        not isinstance(row, dict)
        or any(k not in row or not valid(row[k]) for k, valid in _FIELDS.items())
        or not _finite(row.get("seconds", 0))
        or row.get("seconds", 0) < 0
    ):
        return "malformed"
    try:
        if canonical(row["task"]) != canonical(task):
            return "wrong_task"
    except _ERRORS:
        return "wrong_task"
    if row.get("digest") != digest:
        return "wrong_digest"
    try:
        validate_draws(row.get("sampling"), sampling, task)
    except _ERRORS:
        return "invalid_sampling"
    return None


def _load_cases(directory: Path, tasks: list, digest: str, sampling: dict | None) -> tuple[dict, list, dict]:
    rows, missing, invalid = {}, [], {}
    for i, task in enumerate(tasks):
        path = directory / f"case-{i:05}.json"
        try:
            row = read_json(path)
        except FileNotFoundError:
            missing.append(i)
            continue
        except _ERRORS:
            invalid[i] = "unreadable"
            continue
        error = _row_error(row, task, digest, sampling)
        if error:
            invalid[i] = error
        else:
            rows[i] = row
    return rows, missing, invalid


def _reject_duplicates(panels: list[tuple[dict, list, dict]]) -> None:
    """Mark every claimant, since the original owner of an episode is unknown."""
    episodes = Counter(row["episode"] for rows, _, _ in panels for row in rows.values())
    for rows, _, invalid in panels:
        for i in [i for i, row in rows.items() if episodes[row["episode"]] > 1]:
            del rows[i]
            invalid[i] = "duplicate_episode"


def _recoveries(folder, panel, tasks, digest, sampling):
    """Find scores committed by rollout workers before the evaluator wrote the case file."""
    rows, missing, _ = panel
    referenced = {row["episode"] for row in rows.values()}
    indexes = {canonical(task): i for i, task in enumerate(tasks)}
    candidates = {}
    conflicts = 0
    for path in folder.glob("*/episode.json"):
        sid = path.parent.name
        if sid in referenced:
            continue
        try:
            episode = read_json(path)
            index = indexes[canonical(json.loads(episode["case"]))]
            if index not in missing or index in candidates or episode["identity"] != sid:
                raise ValueError("Ambiguous episode")
            gateway = path.parent / "gateway"
            sessions = read_json(gateway / "sessions.json")["sessions"]
            (session,) = [s for s in sessions if s["session_id"] == sid]
            if (
                session["status"] != "closed"
                or session["kind"] != "agent"
                or session["policy"]["weight_sha256"] != digest
            ):
                raise ValueError("Unverified session")
            with (gateway / "resource-trace.jsonl").open(encoding="utf-8") as trace:
                (final,) = [
                    e
                    for e in map(json.loads, trace)
                    if e["kind"] == "session.finalize" and e["session_id"] == sid
                ]
            if not _finite(final["reward"]) or final["reward"] != episode["reward"]:
                raise ValueError("Conflicting reward")
            row = case_record(tasks[index], session["policy"], episode)
            if (
                _row_error(row, tasks[index], digest, sampling)
                or not row["calls"]
                or row["calls"] != len(episode["image_counts"])
            ):
                raise ValueError("Invalid scored episode")
            candidates[index] = dict(row, recovered_from_episode=True)
        except _ERRORS:
            conflicts += 1
    if conflicts:
        return {}, conflicts
    rows.update(candidates)
    missing[:] = [i for i in missing if i not in candidates]
    return candidates, 0


def _summarize(rows: dict[int, dict]) -> dict | None:
    try:
        stats = summarize([rows[i] for i in sorted(rows)])
    except (OverflowError, ValueError):
        return None
    return stats if all(_finite(s["mean_reward"]) for s in [stats, *stats["agents"].values()]) else None


def _summary_status(entry: dict | None, expected: dict | None) -> str:
    if entry is None:
        return "missing"
    if expected is None:
        return "unverified"
    try:
        known = {k: entry.get(k) for k in expected if k != "recovered_cases" or k in entry}
        return "match" if canonical(known) == canonical({k: expected[k] for k in known}) else "mismatch"
    except _ERRORS:
        return "mismatch"


def _inspect_step(directory: Path, step: int, digest: str, panel: tuple, entry: dict | None, sampled: bool):
    rows, missing, invalid = panel
    total = len(rows) + len(missing) + len(invalid)
    names = {f"case-{i:05}.json" for i in range(total)}
    extra = sum(p.name not in names for p in directory.glob("case-*.json"))
    failures = {p.name for p in directory.glob("attempt-failed-*.json")}
    failed = [i for i in range(total) if f"attempt-failed-{i:05}.json" in failures]
    stats = None if missing or invalid or extra else _summarize(rows)
    expected = (
        None
        if stats is None
        else dict(
            stats,
            step=step,
            digest=digest,
            recovered_cases=len(failures),
        )
    )
    timed = [i for i in rows if "seconds" in rows[i]]
    slowest = max(timed, key=lambda i: rows[i]["seconds"], default=None)
    receipts = [row["sampling"] for row in rows.values()] if sampled else []
    report = dict(
        step=step,
        digest=digest,
        complete=stats is not None,
        summary=_summary_status(entry, expected),
        stats=None if stats is None else {k: stats[k] for k in _STATS},
        valid_cases=len(rows),
        missing=missing,
        invalid=[dict(index=i, reason=invalid[i]) for i in sorted(invalid)],
        extra_case_files=extra,
        failures=dict(
            recovered=[i for i in failed if i in rows], unresolved=[i for i in failed if i not in rows]
        ),
        slowest=None if slowest is None else dict(index=slowest, seconds=rows[slowest]["seconds"]),
        draws=sum(len(r["draws"]) for r in receipts) if sampled else None,
        rejected_after_terminal=sum(len(r.get("rejected_after_terminal", [])) for r in receipts)
        if sampled
        else None,
    )
    return report, expected


def read_complete_panel(root: Path):
    """Read a comparison shard with the same checks as panel-status, without recovery."""
    plan = _load_plan(root)
    state, entries = _load_summaries(root, plan["steps"])
    if state != "complete":
        raise ValueError(f"Incomplete evaluation summaries in {root}: {state}")
    sampling = plan.get("sampling")
    checkpoints = []
    for step, digest in zip(plan["steps"], plan["digests"], strict=True):
        directory = root / f"step-{step}"
        panel = _load_cases(directory, plan["tasks"], digest, sampling)
        rows, missing, invalid = panel
        if invalid:
            index = min(invalid)
            raise ValueError(f"Invalid evaluation receipt in {directory}, case {index}: {invalid[index]}")
        report, _ = _inspect_step(directory, step, digest, panel, entries[step], sampling is not None)
        if missing or report["extra_case_files"]:
            raise ValueError(f"Missing or unexpected evaluation cases in {directory}")
        if report["summary"] != "match":
            raise ValueError(f"Evaluation summary disagrees with saved outcomes in {directory}")
        checkpoints.append((step, digest, rows.values()))
    return plan, checkpoints


def _inspect(path: Path):
    root = Path(path)
    plan = _load_plan(root)
    tasks, steps, digests, sampling = plan["tasks"], plan["steps"], plan["digests"], plan.get("sampling")
    state, entries = _load_summaries(root, steps)
    folders = [root / f"step-{step}" for step in steps]
    panels = [
        _load_cases(folder, tasks, digest, sampling) for folder, digest in zip(folders, digests, strict=True)
    ]
    recovery = [
        _recoveries(folder, panel, tasks, digest, sampling)
        for folder, panel, digest in zip(folders, panels, digests, strict=True)
    ]
    _reject_duplicates(panels)
    results, summaries = zip(
        *(
            _inspect_step(folder, step, digest, panel, entries.get(step), sampling is not None)
            for folder, step, digest, panel in zip(folders, steps, digests, panels, strict=True)
        )
    )
    pending = {}
    for result, folder, cases, (candidates, conflicts) in zip(
        results, folders, panels, recovery, strict=True
    ):
        result["recoverable_cases"] = sorted(candidates)
        result["restored_cases"] = sorted(
            i for i, row in cases[0].items() if row.get("recovered_from_episode") and i not in candidates
        )
        result["episode_conflicts"] = conflicts
        pending.update({folder / f"case-{i:05}.json": row for i, row in candidates.items()})
    rebuildable = all(r["complete"] and not r["episode_conflicts"] for r in results)
    safe = state in ("missing", "partial", "complete") and all(
        r["summary"] in ("match", "missing") for r in results
    )
    report = dict(
        complete=not pending and rebuildable and safe and state == "complete",
        rebuildable=rebuildable,
        can_finalize=rebuildable and safe,
        summaries=state,
        cases_per_step=len(tasks),
        steps=list(results),
    )
    return (
        report,
        [entries.get(step, expected) for step, expected in zip(steps, summaries, strict=True)],
        pending,
    )


def inspect_panel(path: Path) -> dict:
    """Read saved cases only. Timing and draw counts cover valid cases."""
    return _inspect(path)[0]


def resume_prefix(path: Path) -> list[dict]:
    """Check all persisted rows before sampling. The caller holds the evaluator lock."""
    report, entries, pending = _inspect(path)
    if report["summaries"] in ("invalid", "unexpected") or any(
        row["invalid"]
        or row["extra_case_files"]
        or row["episode_conflicts"]
        or row["summary"] in ("unverified", "mismatch")
        or (not row["complete"] and not row["missing"])
        for row in report["steps"]
    ):
        raise ValueError("Inconsistent evaluation data. Inspect the directory with panel-status")
    for case, record in pending.items():
        store_json(case, record, immutable=True)
    return entries[: entries.index(None)] if None in entries else entries


def finalize_panel(path: Path) -> dict:
    """Recover scored cases and append missing summaries under the evaluator lock."""
    with RunJournal(path).lock():
        report, summaries, pending = _inspect(path)
        if not report["can_finalize"]:
            raise ValueError("Cannot finalize incomplete cases or conflicting summaries")
        if not report["complete"]:
            for case, record in pending.items():
                store_json(case, record, immutable=True)
            if report["summaries"] != "complete":
                store_json(path / "evaluation.json", summaries)
            report = inspect_panel(path)
        return report
