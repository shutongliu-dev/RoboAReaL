"""Online curriculum over reusable decisions. Root task weights stay fixed."""

from .allocation import Allocator, Statistics


class TrajectoryTree(Allocator):
    """Depth counts fork generations, not steps. Membership is frozen per draw.

    Each task retains its mass. Until a task has children, all its mass is
    on roots. Thereafter 'fraction' is an explicit auxiliary suffix objective.
    Sampling probabilities correct to that mixture, not to full-episode RL.
    """

    def __init__(self, states, *, fraction=0.35, depth=3, capacity=64, **kwargs):
        super().__init__(states, **kwargs)
        if not 0 < fraction < 1 or depth < 1 or capacity < 1:
            raise ValueError("Invalid trajectory tree bounds")
        self.roots = self.target.copy()
        self.depth = {s: 0 for s in states}
        self.parent = {}
        self.fraction, self.limit, self.capacity = fraction, depth, capacity
        self.active = {}
        self.evicted = 0

    def discover(self, state, rows):
        """One candidate per completed group. Prefer the last common action
        prefix before sibling divergence, then short, nonterminal prefixes.
        """
        if self.depth[state] >= self.limit:
            return None
        options = []
        for row in rows:
            for j, label in enumerate(row["decisions"]):
                if label in self.states:
                    continue
                similar = [other for other in rows if other["actions"][: j + 1] == row["actions"][: j + 1]]
                spread = max(x["reward"] for x in similar) - min(x["reward"] for x in similar)
                options.append((spread, len(similar), -j, label))
        if not options:
            return None
        spread, peers, _, label = max(options)
        return dict(label=label, parent=state, spread=spread, peers=peers)

    def expand(self, event):
        state, label = event["parent"], event["label"]
        if label in self.states or self.depth[state] >= self.limit:
            raise ValueError("Duplicate or too deep a fork")
        self.depth[label] = self.depth[state] + 1
        self.parent[label] = state
        self.states[label] = self.states[state]
        self.by_state[label] = Statistics()
        if len(self.active) >= self.capacity:

            def utility(k):
                valid, cost = self.forecast(k)
                return valid * (1 + self.by_state[k].progress) / cost

            del self.active[min(self.active, key=utility)]
            self.evicted += 1
        self.active[label] = event
        counts = {t: sum(self.states[s] == t for s in self.active) for t in self.by_task}
        self.target = {
            s: p * (1 - self.fraction if counts[self.states[s]] else 1.0) for s, p in self.roots.items()
        }
        for s in self.active:
            self.target[s] = self.fraction / len(self.by_task) / counts[self.states[s]]

    def report(self):
        return dict(
            **super().report(),
            tree=dict(
                active=self.active,
                depth=self.depth,
                parent=self.parent,
                evicted=self.evicted,
                target=self.target,
            ),
        )
