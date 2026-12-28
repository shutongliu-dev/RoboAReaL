"""Recover a lost isolated simulator without replaying the agent or its tools."""

from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
from time import monotonic_ns

from roboareal.capabilities import CapabilityError, CapabilityOffer
from roboareal.simulation.controls import RESET_VIEW, observe_view, requested_view
from roboareal.states import digest


@dataclass(frozen=True)
class Recovery:
    interval: int = 1
    max_restarts: int = 1

    def __post_init__(self):
        if any(type(x) is not int or x < 1 for x in (self.interval, self.max_restarts)):
            raise ValueError("Simulator recovery needs a positive checkpoint interval and restart limit")


def _isolated(worker):
    offer = worker.capabilities
    if callable(offer):
        offer = offer()
    if isinstance(offer, dict):
        offer = CapabilityOffer.from_dict(offer)
    if not offer.replay_safe:
        raise CapabilityError("Recovery requires a replay-safe, isolated simulator with complete snapshots")
    return offer


class SimulatorContinuation:
    """One synchronous, exclusively leased slot and a bounded action journal.

    Only the simulator is replaceable. Its owner (the agent and tool runtime)
    remains alive and blocked at one call. A transport failure retires the
    uncertain world before the action can be issued in a fresh, verified world.
    """

    def __init__(self, factory, config):
        self.factory = factory
        self.config = config
        self.generation = 0
        self._sink = None
        self.worker = factory(0)
        try:
            self.capabilities = _isolated(self.worker)
        except BaseException:
            self.close()
            raise
        self._clear()

    @property
    def contract(self):
        return getattr(self.worker, "contract", None)

    def _clear(self):
        self.anchor = None
        self.expected = None
        self.expected_view = "full"
        self.journal = []
        self.restarts = 0
        self.live = False

    @contextmanager
    def events(self, sink):
        self._sink = sink
        try:
            yield
        finally:
            self._sink = None
            self._clear()

    def _record(self, kind, start, **fields):
        if self._sink is not None:
            self._sink(
                dict(kind=kind, generation=self.generation, elapsed_ns=monotonic_ns() - start, **fields)
            )

    def reset(self, seed, options=None):
        self._clear()
        result = self.worker.reset(seed, options)
        self.expected = digest(result)
        if self.capabilities.metadata.get("control_chunks_v1"):
            self.expected_view = (options or {}).get(RESET_VIEW, "full")
        self.live = not result.get("terminated", False)
        return result

    def observe(self):
        return self.observe_view("full")

    def observe_view(self, view):
        obs = observe_view(self.worker, view)
        # A control-only prefix can be followed by a full decision observation.
        # Same-view reads cannot silently replace an established replay anchor.
        if self.expected is None or view != self.expected_view:
            self.expected, self.expected_view = digest(obs), view
        return obs

    def snapshot(self):
        return self.worker.snapshot()

    def restore(self, state):
        # A reused transition can advance the world in the middle of a session.
        # Only a reset or an episode boundary replenishes its failure budget.
        restarts = self.restarts
        self._clear()
        self.restarts = restarts
        base = deepcopy(state)
        receipt = self.worker.restore(state)
        if not isinstance(receipt, dict) or receipt.get("verified") is not True:
            raise ValueError("Unverified simulator restore")
        self.anchor = base
        self.live = True
        return receipt

    def restore_terminal(self, state):
        if self.capabilities.metadata.get("terminal_restore") is not True:
            raise CapabilityError("No terminal restore support")
        restarts = self.restarts
        self._clear()
        self.restarts = restarts
        receipt = self.worker.restore_terminal(deepcopy(state))
        if not isinstance(receipt, dict) or receipt.get("verified") is not True:
            raise ValueError("Unverified terminal restore")
        # Remain closed to actions. Never allow this endpoint as a replay root.
        return receipt

    def _checkpoint(self):
        if self.anchor is not None and len(self.journal) < self.config.interval:
            return
        start = monotonic_ns()
        self.anchor = deepcopy(self.snapshot())
        self.journal.clear()
        self._record("checkpoint", start)

    def _replace(self, failure):
        start = monotonic_ns()
        previous = self.worker
        self.close()
        self.generation += 1
        self.restarts += 1
        candidate = self.factory(self.generation)
        if candidate is previous:
            raise CapabilityError("Replacement must be a fresh simulator")
        try:
            if _isolated(candidate) != self.capabilities:
                raise CapabilityError("Replacement simulator has different capabilities")
            receipt = candidate.restore(deepcopy(self.anchor))
            if (
                not isinstance(receipt, dict)
                or receipt.get("verified") is not True
                or digest(candidate.snapshot()) != digest(self.anchor)
            ):
                raise ValueError("Replacement refused the confirmed checkpoint")
            for action, target in self.journal:
                if digest(candidate.step(deepcopy(action))) != target:
                    raise ValueError("Confirmed observation diverged during simulator replay")
            if digest(observe_view(candidate, self.expected_view)) != self.expected:
                raise ValueError("Observation changed after replacing a simulator")
        except BaseException:
            candidate.close()
            raise
        self.worker = candidate
        self._record("recovered", start, cause=type(failure).__name__, replayed=len(self.journal))

    def step(self, action):
        if not self.live:
            raise ValueError("No active simulator continuation")
        if self.expected is None:
            self.observe()
        saved = deepcopy(action)
        try:
            while True:
                try:
                    self._checkpoint()
                    result = self.worker.step(deepcopy(saved))
                    break
                except (ConnectionError, EOFError, TimeoutError) as failure:
                    if self.anchor is None or self.restarts >= self.config.max_restarts:
                        raise
                    self._replace(failure)
            self.expected = digest(result)
            self.live = not result.get("terminated", False)
            if self.capabilities.metadata.get("control_chunks_v1"):
                self.expected_view = requested_view(saved) if self.live else "full"
            if self.live:
                self.journal.append((saved, self.expected))
            else:
                self.journal.clear()
                self.anchor = None
            return result
        except BaseException:
            self.live = False
            raise

    def close(self):
        worker, self.worker = self.worker, None
        if worker is not None:
            worker.close()
