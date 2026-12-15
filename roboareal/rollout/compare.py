"""Compare complete external policy panels across disjoint shards, without resampling."""

from collections import defaultdict
import hashlib
import json
import random
from statistics import mean

from roboareal.backends.journal import read_json
from .evaluate import summarize


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _panels(paths):
    """Validate all saved rows against the plan and summaries before aggregation."""
    source = None
    versions, results = {}, defaultdict(dict)
    episodes = set()
    for path in paths:
        plan = read_json(path / "evaluation-plan.json")
        if source is None:
            source = plan["source"]
        entries = read_json(path / "evaluation.json")
        if (not entries or not plan["tasks"] or plan["source"] != source
                or [entry["step"] for entry in entries] != plan["steps"]
                or [entry["digest"] for entry in entries] != plan["digests"]):
            raise ValueError("Incomplete plan or different source run")
        for entry in entries:
            step = entry["step"]
            if versions.setdefault(step, entry["digest"]) != entry["digest"]:
                raise ValueError("Conflicting policy digests at one step")
            directory = path / f"step-{step}"
            if len(list(directory.glob("case-*.json"))) != len(plan["tasks"]):
                raise ValueError("Missing or unexpected evaluation cases")
            rows = []
            for i, task in enumerate(plan["tasks"]):
                row = read_json(directory / f"case-{i:05}.json")
                key = _canonical(task)
                if (row["episode"] in episodes or versions[step] != row["digest"] or key in results[step]
                        or _canonical(row["task"]) != key):
                    raise ValueError("Duplicate, misaligned or mixed-policy evaluation case")
                rows.append(row)
                results[step][key] = row
                episodes.add(row["episode"])
            if any(entry.get(k) != v for k, v in summarize(rows).items()):
                raise ValueError("Evaluation summary disagrees with saved outcomes")
    if not versions:
        raise ValueError("No checkpoints found")
    return versions, results


def _paired(rows, reference, draws):
    """Pair by complete task. Resample whole seed clusters when tasks expose a seed."""
    rewards = [r["reward"] for r in rows]
    result = dict(n=len(rows), mean_reward=mean(rewards),
                  delta_reward=mean(r["reward"]-b["reward"] for r, b in zip(rows, reference, strict=True)),
                  truncated=sum(bool(r["truncated"]) for r in rows))
    if any(type(r["success"]) is not bool for r in rows + reference):
        return result
    diffs = [int(r["success"]) - int(b["success"]) for r, b in zip(rows, reference, strict=True)]
    result.update(hits=sum(r["success"] for r in rows), gained=diffs.count(1), lost=diffs.count(-1),
                  delta_pp=100*mean(diffs))
    if draws and all(r["task"].get("seed") is not None for r in rows):
        by_seed = defaultdict(list)
        for row, diff in zip(rows, diffs, strict=True):
            by_seed[_canonical(row["task"]["seed"])].append(diff)
        clusters = [(sum(v), len(v)) for v in by_seed.values()]
        result["seeds"] = len(clusters)
        if len(clusters) > 1:
            rng = random.Random(0)
            estimates = []
            for _ in range(draws):
                sums, lengths = zip(*rng.choices(clusters, k=len(clusters)))
                estimates.append(100*sum(sums)/sum(lengths))
            estimates.sort()
            result["paired_seed_bootstrap_95_pp"] = [estimates[int((draws-1)*p)] for p in (.025, .975)]
    return result


def compare(paths, baseline=0, draws=5000):
    if type(draws) is not int or draws < 0:
        raise ValueError("Specify a non-negative number of bootstrap draws")
    versions, panels = _panels(paths)
    if baseline not in versions:
        raise ValueError("No baseline in evaluation plans")
    keys = sorted(panels[baseline])
    reference = [panels[baseline][k] for k in keys]
    agents = sorted({r["agent"] for r in reference})
    rows = []
    for step in sorted(versions):
        panel = panels[step]
        if panel.keys() != panels[baseline].keys() or any(panel[k]["agent"] != panels[baseline][k]["agent"] for k in keys):
            raise ValueError("Require the same cases and agents at every step")
        samples = [panel[k] for k in keys]
        per_agent = {a: _paired([r for r in samples if r["agent"] == a],
                                [r for r in reference if r["agent"] == a], draws) for a in agents}
        rows.append(dict(step=step, digest=versions[step], agents=per_agent,
                         **_paired(samples, reference, draws)))
    return dict(baseline=baseline, bootstrap_draws=draws, steps=rows,
                panel_sha256=hashlib.sha256(_canonical(keys).encode()).hexdigest())
