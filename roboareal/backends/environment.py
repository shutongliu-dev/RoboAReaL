"""A trusted environment factory running inside a replaceable local or SSH worker."""

from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import dataclass
from math import isfinite
import os
import sys
from threading import RLock
from time import perf_counter_ns
import traceback

from roboareal.capabilities import CapabilityOffer
from roboareal.hooks import reference, resolve
from roboareal.simulation.controls import check_view
from roboareal.simulation.profiling import SimulationTotals
from .wire import frame, json_line, lines, requests
from .worker import WorkerClient, worker_command

_BUNDLED = frozenset({"step", "restore", "restore_terminal"})


@dataclass(frozen=True)
class WorkerTarget:
    python: str
    root: str
    host: str | None = None
    gpu: int | None = None
    transport: str = "json"
    timeout: float = 120

    def __post_init__(self):
        if not all(isinstance(s, str) and s.strip() and "\x00" not in s for s in (self.python, self.root)):
            raise ValueError("A worker needs an interpreter and an import root on its host")
        if self.host is not None and (not isinstance(self.host, str) or not self.host
                                      or self.host.startswith("-") or any(c.isspace() or c == "\x00" for c in self.host)):
            raise ValueError("Expected an SSH host or alias")
        if self.gpu is not None and (type(self.gpu) is not int or self.gpu < 0):
            raise ValueError("Expected a nonnegative worker GPU")
        if self.transport not in ("json", "msgpack"):
            raise ValueError("Choose json or msgpack for worker transport")
        if type(self.timeout) not in (float, int) or not isfinite(self.timeout) or self.timeout <= 0:
            raise ValueError("Expected a positive finite worker timeout")


class WorkerMetrics:
    """Aggregate requests from all generations, without recording actions or images."""

    def __init__(self):
        self.lock = RLock()
        self.counters = defaultdict(Counter)
        self.simulation = SimulationTotals()
        self.reads = Counter()

    def record_read(self, operation):
        with self.lock:
            self.reads[operation] += 1

    def bundled_reads(self):
        with self.lock:
            return dict(self.reads)

    def record_simulation(self, operation, payload):
        with self.lock:
            self.simulation.record(operation, payload)

    def simulation_profile(self):
        with self.lock:
            return self.simulation.report()

    def clear(self):
        """Drop warmup measurements once every client has gone idle."""
        with self.lock:
            self.counters.clear()
            self.reads.clear()
            self.simulation = SimulationTotals()

    def record(self, operation, **fields):
        with self.lock:
            self.counters[operation].update(calls=1, **fields)

    def profile(self):
        with self.lock:
            return {op: dict(counts) for op, counts in self.counters.items()}


class EnvironmentWorker:
    """One process per leased simulator with a sequence-fenced synchronous pipe."""

    def __init__(self, factory, slot, gpu, target, log_path, *, kwargs=None, metrics=None):
        if target.gpu is not None:
            gpu = target.gpu
        command = worker_command(target.python, target.root, "roboareal.backends.environment",
                                 gpu=gpu, host=target.host,
                                 arguments=(reference(factory), slot, gpu, target.transport))
        self.metrics = metrics if metrics is not None else WorkerMetrics()
        self.sequence = 0
        self._reads = None
        self.contract = None
        self.client = WorkerClient(command, log_path, target.timeout, binary=target.transport == "msgpack")
        try:
            self.capabilities = CapabilityOffer.from_dict(self._call("open", **(kwargs or {})))
        except BaseException:
            self.close()
            raise

    def _call(self, op, /, **arguments):
        with self.client.lock:
            if op not in ("observe", "observe_view", "snapshot"):
                self._reads = None
            self.sequence += 1
            channel = self.client.worker
            before = channel.sent, channel.received
            start = perf_counter_ns()
            server = 0
            failed = True
            try:
                response = self.client.exchange(dict(seq=self.sequence, op=op, arguments=arguments))
                if response.get("seq") != self.sequence:
                    raise ValueError("Simulator response sequence mismatch")
                server = response["compute_ns"]
                if "simulation" in response:
                    self.metrics.record_simulation(op, response["simulation"])
                if "contract" in response:
                    self.contract = response["contract"]
                if op in _BUNDLED and self.capabilities.metadata.get("bundled_reads") is True:
                    reads = response.get("reads")
                    if (not isinstance(reads, dict) or "snapshot" not in reads
                            or (set(reads) != {"snapshot"} and
                                (set(reads) != {"snapshot", "view", "observation"}
                                 or reads["view"] not in ("state", "progress")))):
                        raise ValueError("Missing or malformed simulator readback")
                    self._reads = reads
                result = response["result"]
                failed = False
                return result
            except BaseException:
                self.close()
                raise
            finally:
                self.metrics.record(op, roundtrip_ns=perf_counter_ns()-start, compute_ns=server,
                                    sent_bytes=channel.sent-before[0], received_bytes=channel.received-before[1],
                                    failures=int(failed))

    def reset(self, seed, options=None):
        return self._call("reset", seed=seed, options=options or {})

    def observe(self):
        return self._call("observe")

    def observe_view(self, view):
        if check_view(view) == "full":
            return self.observe()
        with self.client.lock:
            if self._reads and self._reads.get("view") == view and not self.client.closed:
                self.metrics.record_read(view)
                return deepcopy(self._reads["observation"])
            return self._call("observe_view", view=view)

    def snapshot(self):
        with self.client.lock:
            if self._reads and not self.client.closed:
                self.metrics.record_read("snapshot")
                return deepcopy(self._reads["snapshot"])
            return self._call("snapshot")

    def restore(self, state):
        return self._call("restore", state=state)

    def restore_terminal(self, state):
        if self.capabilities.metadata.get("terminal_restore") is not True:
            raise ValueError("This simulator cannot install a read-only terminal result")
        return self._call("restore_terminal", state=state)

    def step(self, action):
        return self._call("step", action=action)

    def render_batch(self, states):
        if self.capabilities.metadata.get("render_batch") is not True:
            raise ValueError("Expected an isolated snapshot renderer")
        return self._call("render_batch", states=states)

    def close(self):
        with self.client.lock:
            self._reads = None
            self.client.close()


def _property(environment, name):
    value = getattr(environment, name, None)
    return value() if callable(value) else value


def serve(factory, slot, gpu, incoming, send):
    """Only the launcher chooses the factory. Never invoke methods supplied by tools."""
    env = None
    bundle_reads = False
    try:
        for seq, request in enumerate(incoming, 1):
            try:
                started = perf_counter_ns()
                op, arguments = request["op"], request["arguments"]
                if request["seq"] != seq:
                    raise ValueError("Simulator request sequence mismatch")
                if env is None:
                    if op != "open":
                        raise ValueError("Open the environment before issuing calls")
                    env = resolve(factory)(slot, gpu, **arguments)
                    offer = _property(env, "capabilities")
                    if offer is None:
                        offer = CapabilityOffer(level=1, contract="environment-proxy")
                    result = offer.to_dict() if isinstance(offer, CapabilityOffer) else offer
                    bundle_reads = result.get("metadata", {}).get("bundled_reads") is True
                elif op == "reset":
                    result = env.reset(arguments["seed"], arguments["options"])
                elif op == "step":
                    result = env.step(arguments["action"])
                elif op == "render_batch":
                    result = env.render_batch(arguments["states"])
                elif op == "observe":
                    result = env.observe()
                elif op == "observe_view":
                    result = env.observe_view(check_view(arguments["view"]))
                elif op == "snapshot":
                    result = env.snapshot()
                elif op == "restore":
                    result = env.restore(arguments["state"])
                elif op == "restore_terminal":
                    result = env.restore_terminal(arguments["state"])
                else:
                    raise ValueError("Unknown simulator request")
                # Read the installed world independently. Never echo a restore
                # request back as proof, or expose these bytes to the policy.
                reads = None
                if bundle_reads and op in _BUNDLED:
                    reads = dict(snapshot=env.snapshot())
                    if op != "step" and hasattr(env, "readback_view"):
                        view = env.readback_view()
                        if view not in ("state", "progress"):
                            raise ValueError("Only non-image projections can accompany restore receipts")
                        reads.update(view=view, observation=env.observe_view(view))
                response = dict(seq=seq, result=result, compute_ns=perf_counter_ns()-started)
                if reads is not None:
                    response["reads"] = reads
                if op in ("reset", "restore", "restore_terminal"):
                    response["contract"] = _property(env, "contract")
                drain = getattr(env, "drain_simulation_profile", None)
                if callable(drain):
                    profile = drain()
                    if profile:
                        response["simulation"] = profile
                send(response)
            except Exception as error:
                traceback.print_exc()
                send({"error": f"{type(error).__name__}: {error}"[:2048]})
                return
    finally:
        if env is not None:
            env.close()


def main():
    factory, slot, gpu, transport = sys.argv[1:]
    # Libraries can write to the stdout descriptor directly, including through C.
    with os.fdopen(os.dup(1), "wb") as out:
        os.dup2(2, 1)
        decode, encode = (requests, frame) if transport == "msgpack" else (lines, json_line)

        def send(payload):
            out.write(encode(payload))
            out.flush()

        serve(factory, int(slot), int(gpu), decode(sys.stdin.buffer), send)


if __name__ == "__main__":
    main()
