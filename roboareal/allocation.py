"""Coverage-preserving state proposals and incremental, propensity-corrected GRPO."""

from dataclasses import asdict, dataclass
import math
import random

from .trajectory import group_advantages


@dataclass
class Statistics:
    groups: int = 0
    valid: int = 0
    mixed_success: int = 0
    samples: int = 0
    successes: int = 0
    mean: float = 0.0
    m2: float = 0.0
    seconds: float = 0.0

    recent: float = 0.0
    progress: float = 0.0

    def add(self, rewards, successes, seconds):
        outcome = sum(successes) / len(successes)
        if not self.groups:
            self.recent = outcome
        self.recent += 0.35 * (outcome - self.recent)
        self.progress = abs(self.recent - (self.successes + sum(successes)) / (self.samples + len(successes)))
        self.groups += 1
        self.mixed_success += int(any(successes) and not all(successes))
        self.valid += int(max(rewards) > min(rewards))
        self.seconds += seconds
        for r, success in zip(rewards, successes, strict=True):
            self.samples += 1
            self.successes += int(success)
            delta = r - self.mean
            self.mean += delta / self.samples
            self.m2 += delta * (r - self.mean)

    def report(self):
        return {
            **asdict(self),
            "success": self.successes / max(1, self.samples),
            "mixed_success_probability": self.mixed_success / max(1, self.groups),
            "reward_variance": self.m2 / max(1, self.samples - 1),
            "valid_probability": self.valid / max(1, self.groups),
            "cost_per_sample": self.seconds / max(1, self.samples),
        }


class Allocator:
    """Target: uniform tasks, uniform decision states within each task.

    Proposals use *past* outcomes only. Every state has support. The returned
    target/proposal ratio must scale the advantages, not the raw rewards.
    """

    def __init__(self, states, *, exploration=0.30, coverage=0.0):
        if not states or not 0 < exploration <= 1:
            raise ValueError("Need a nonempty state space and positive exploration")
        self.states = dict(states)
        self.exploration = exploration
        self.track_progress = False
        self.binary_focus = 0.0
        if not 0 <= coverage <= 1 - exploration:
            raise ValueError("Coverage must leave the exploration floor intact")
        self.coverage = coverage
        self.by_task = {t: Statistics() for t in states.values()}
        self.by_state = {s: Statistics() for s in states}
        self.target = {s: 1 / len(self.by_task) / list(states.values()).count(t) for s, t in states.items()}

    def observe(self, state, rewards, successes, seconds):
        if (
            len(rewards) < 2
            or len(rewards) != len(successes)
            or seconds <= 0
            or not all(map(math.isfinite, [seconds, *rewards]))
        ):
            raise ValueError("Bad allocation feedback")
        for summary in (self.by_state[state], self.by_task[self.states[state]]):
            summary.add(rewards, successes, seconds)

    def extension(self, plan, rewards, successes):
        return extension_probability(
            plan, successes if self.binary_focus else rewards, getattr(self, "incremental", True)
        )

    def forecast(self, key):
        s = self.by_state[key]
        t = self.by_task[self.states[key]]
        prior = (1 + t.valid) / (2 + t.groups)
        valid = (s.valid + 2 * prior) / (s.groups + 2)
        mixed_prior = (1 + t.mixed_success) / (2 + t.groups)
        mixed = (s.mixed_success + 2 * mixed_prior) / (s.groups + 2)
        valid = (1 - self.binary_focus) * valid + self.binary_focus * mixed
        cost = (s.seconds + 2 * (t.seconds / t.samples if t.samples else 1.0)) / (s.samples + 2)
        return valid, max(0.0001, cost)

    def propose(self, seed, adaptive=True):
        weights = {}
        for k, target in self.target.items():
            valid, cost = self.forecast(k)
            weights[k] = target * valid / cost
            if self.track_progress:
                weights[k] *= 1 + self.by_state[k].progress + self.by_task[self.states[k]].progress
        total = sum(weights.values())
        # Spend part of the adaptive mass on unseen states until the first pass is
        # complete. No deterministic forced draws with zero support for other states.
        unseen = {k for k in self.target if not self.by_state[k].samples}
        missing = math.fsum(self.target[k] for k in unseen)
        reserve = self.coverage if missing else 0.0
        q = {
            k: self.exploration * p
            + (1 - self.exploration - reserve) * weights[k] / total
            + (reserve * p / missing if k in unseen else 0.0)
            if adaptive
            else p
            for k, p in self.target.items()
        }
        state = random.Random(seed).choices(list(q), weights=list(q.values()))[0]
        return dict(
            state=state,
            task=self.states[state],
            proposal=q[state],
            target=self.target[state],
            correction=self.target[state] / q[state],
            probabilities=q,
            forecast=self.forecast(state)[0],
        )

    def report(self):
        return {
            k: {name: stats.report() for name, stats in entries.items()}
            for k, entries in (("states", self.by_state), ("tasks", self.by_task))
        }


def extension_probability(plan, first, adaptive=True):
    # Optional second, independent pair. Never stop part way through a pair.
    if not adaptive:
        return 1.0
    return 0.25 + 0.65 * plan["forecast"] if first[0] == first[1] else 0.25


def corrected_advantages(rows):
    """Unbiased for expected two-sample group advantages before optimizer/filtering.

    Two potential independent pairs per decision. The second pair is sampled
    with propensity p computed *before* seeing its two rewards. Actor averages
    all N episodes, hence multiply by N/4. Shared prefix gets no policy loss.
    """
    if len(rows) not in (2, 4):
        raise ValueError("Expected one or two complete pairs")
    keys = ("state_key", "policy_version", "proposal", "target")
    if any(any(r[k] != rows[0][k] for k in keys) for r in rows):
        raise ValueError("Mixed decision state, policy or sampling objective")
    q, target = rows[0]["proposal"], rows[0]["target"]
    if not 0 < q <= 1 or not 0 < target <= 1 or len({r["identity"] for r in rows}) != len(rows):
        raise ValueError("Invalid state sampling probabilities or duplicated identities")
    result = {}
    for offset in range(0, len(rows), 2):
        pair = rows[offset : offset + 2]
        p = pair[0]["inclusion"]
        if (
            not 0 < p <= 1
            or (offset == 0 and p != 1)
            or any(r["inclusion"] != p or r["pair"] != offset // 2 for r in pair)
        ):
            raise ValueError("Invalid incremental batch")
        for r, a in zip(pair, group_advantages([r["reward"] for r in pair]), strict=True):
            result[r["identity"]] = a * (target / q) * len(rows) / (4 * p)
    return result
