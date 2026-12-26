"""Compare complete external policy panels across disjoint shards, without resampling."""

from collections import Counter, defaultdict
import hashlib
import json
import random
from statistics import mean

from roboareal.backends.journal import read_json
from .evaluate import summarize
from roboareal.inference.draws import validate as validate_draws
from roboareal.metrics import truncated_outcomes


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _panels(paths):
    """Validate all saved rows against the plan and summaries before aggregation."""
    source, sampling = None, None
    versions, results = {}, defaultdict(dict)
    episodes = set()
    for path in paths:
        plan = read_json(path / "evaluation-plan.json")
        if source is None:
            source, sampling = plan["source"], plan.get("sampling")
        if plan.get("sampling") != sampling:
            raise ValueError("Cannot combine different evaluation sampling plans")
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
                validate_draws(row.get("sampling"), sampling, task)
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
    return versions, results, sampling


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


def _checkpoint(rows, reference, draws):
    # Describes this checkpoint alone. Keep immutable cross-run results unchanged.
    stats = _paired(rows, reference, draws)
    stats["truncated_outcomes"] = truncated_outcomes(r["success"] for r in rows if r["truncated"])
    return stats


def _first_difference(row, ref):
    """Compare calls in admission order, without exposing any images or text."""
    a, b = row["sampling"]["draws"], ref["sampling"]["draws"]
    for i, (x, y) in enumerate(zip(a, b)):
        if x["seed"] != y["seed"]:
            raise ValueError("Unexpected difference in matched sampling seeds")
        if x.get("prompt") is None or y.get("prompt") is None:
            return "unknown_input", i
        if x["prompt"] != y["prompt"]:
            return "prompt", i
        if x["reply"] != y["reply"]:
            return "reply", i
    return ("identical" if len(a) == len(b) else "call_count"), min(len(a), len(b))


def _agreement(samples, reference):
    first = Counter()
    matched = common = reward = outcome = n = 0
    initial_inputs = initial_unknown = initial_replies = 0
    for row, other in zip(samples, reference, strict=True):
        kind, prefix = _first_difference(row, other)
        first[kind] += 1
        left, right = row["sampling"]["draws"][0], other["sampling"]["draws"][0]
        if left.get("prompt") is None or right.get("prompt") is None:
            initial_unknown += 1
        elif left["prompt"] == right["prompt"]:
            initial_inputs += 1
            initial_replies += left["reply"] == right["reply"]
        matched += prefix
        common += min(len(row["sampling"]["draws"]), len(other["sampling"]["draws"]))
        reward += row["reward"] == other["reward"]
        if type(row["success"]) is bool and type(other["success"]) is bool:
            n += 1
            outcome += row["success"] == other["success"]
    return dict(first_difference=dict(first), identical_prefix_calls=matched, shared_draws=common,
                equal_initial_inputs=initial_inputs, unknown_initial_inputs=initial_unknown,
                equal_initial_pairs=initial_replies,
                equal_rewards=reward, equal_success=outcome if n == len(samples) else None)


def compare(paths, baseline=0, draws=5000, *, against=None, step_pairs=()):
    """Compare checkpoints and optionally pair different (reference, candidate) steps."""
    if type(draws) is not int or draws < 0:
        raise ValueError("Specify a non-negative number of bootstrap draws")
    if step_pairs and not against:
        raise ValueError("Checkpoint pairs require reference panels")
    versions, panels, sampling = _panels(paths)
    if against:
        other_versions, other_panels, other_sampling = _panels(against)
        if other_versions.keys() != versions.keys():
            raise ValueError("Reference and evaluated panels require the same steps")
        if sampling is None or other_sampling != sampling:
            raise ValueError("Cross-run pairing requires the same explicit evaluation sampling plan")
        seen = {row["episode"] for panel in panels.values() for row in panel.values()}
        if any(row["episode"] in seen for panel in other_panels.values() for row in panel.values()):
            raise ValueError("Cannot compare a panel with its own episodes")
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
        per_agent = {a: _checkpoint([r for r in samples if r["agent"] == a],
                                    [r for r in reference if r["agent"] == a], draws) for a in agents}
        stats = dict(step=step, digest=versions[step], agents=per_agent, **_checkpoint(samples, reference, draws))
        if sampling:
            stats["paired_inputs"] = _agreement(samples, reference)
        if against:
            other = other_panels[step]
            if panel.keys() != other.keys() or any(panel[k]["agent"] != other[k]["agent"] for k in keys):
                raise ValueError("Require the same cases and agents across runs")
            controls = [other[k] for k in keys]
            by_agent = {a: _agreement([s for s in samples if s["agent"] == a],
                                      [c for c in controls if c["agent"] == a]) for a in agents}
            stats["against"] = dict(digest=other_versions[step], same_policy=versions[step] == other_versions[step],
                                    agents=by_agent,
                                    **_paired(samples, controls, draws), **_agreement(samples, controls))
        rows.append(stats)
    result = dict(baseline=baseline, bootstrap_draws=draws, steps=rows,
                  **({"sampling": sampling} if sampling is not None else {}),
                  panel_sha256=hashlib.sha256(_canonical(keys).encode()).hexdigest())
    if step_pairs:
        # Use the same validated cases and seed clusters as the equal-step comparisons.
        result["step_pairs"] = []
        for left, right in step_pairs:
            if left not in other_panels or right not in panels:
                raise ValueError("Cannot pair an unevaluated policy")
            stats = _paired([panels[right][k] for k in keys], [other_panels[left][k] for k in keys], draws)
            result["step_pairs"].append(dict(reference_step=left, candidate_step=right, **stats))
    return result
