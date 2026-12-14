"""Optional sampling plugins. The runtime only needs a state choice and a budget."""

from collections import Counter
from importlib import import_module
from random import Random
from typing import Protocol


class SamplingStrategy(Protocol):
    def propose(self, seed, adaptive): ...
    def observe(self, state, rewards, successes, seconds): ...
    def extension(self, plan, rewards, successes): ...
    def report(self): ...


class Uniform:
    def __init__(self, states, options):
        self.states = dict(states)
        if not states:
            raise ValueError("Empty state bank")
        counts = Counter(states.values())
        self.target = {s: 1 / len(counts) / counts[task] for s, task in self.states.items()}
        self.draws = Counter()

    def propose(self, seed, adaptive=False):
        key = Random(seed).choices(list(self.states), weights=list(self.target.values()))[0]
        p = self.target[key]
        return dict(
            state=key,
            task=self.states[key],
            proposal=p,
            target=p,
            correction=1.0,
            probabilities=self.target,
        )

    def preview(self, seed):
        """Pure forecast. Sampling plugins that depend on feedback must not use this shortcut."""
        return self.propose(seed)["state"]

    def observe(self, state, rewards, successes, seconds):
        self.draws[state] += len(rewards)

    def extension(self, plan, rewards, successes):
        return 1.0

    def report(self):
        return dict(samples=dict(self.draws))


def strategy(states, options):
    mode = options.get("sampling_strategy")
    if mode is None:
        mode = (
            "learning"
            if any(
                options.get(k)
                for k in ("adaptive", "tree", "priority", "incremental", "coverage", "binary_focus")
            )
            else "uniform"
        )
    if mode == "learning":
        from .allocation import Allocator
        from .tree import TrajectoryTree

        tree = options.get("tree")
        cls = TrajectoryTree if tree else Allocator
        sampler = cls(states, coverage=options.get("coverage", 0.0), **(tree or {}))
        sampler.track_progress = bool(tree)
        sampler.binary_focus = options.get("binary_focus", 0.0)
        if not 0 <= sampler.binary_focus <= 1:
            raise ValueError("Invalid mixture weight")
        sampler.incremental = options.get("incremental", options.get("adaptive", True))
        return sampler
    if options.get("tree"):
        raise ValueError("The adaptive tree curriculum requires the learning plugin")
    if mode == "uniform":
        return Uniform(states, options)
    module, name = mode.split(":", 1)
    return getattr(import_module(module), name)(states, options)
