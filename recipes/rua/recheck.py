"""Paired recovery test under a stale latency prior. No synthetic model responses."""

from copy import copy
import asyncio
import time

from roboareal.inference.router import ReplicaPool
from roboareal.backends.publication import store_json


async def compare(arena, policy, cases, output, *, count, prior):
    ports = list(policy.router.services)
    if len(ports) != 2 or len(prior) != 2 or min(prior) <= 0 or count < 1:
        raise ValueError("Need two active endpoints, positive latencies and a test budget")
    reference = None
    runs = []
    for trial, active in enumerate([False, True, True, False]):
        probe = copy(policy)
        pool = probe.router = ReplicaPool(ports, probe_after_s=15 if active else None)
        for port, latency in zip(ports, prior, strict=True):
            pool.admit(port, probe.alias, probe.digest)
            # Recreate the scheduling state after a slow start, without sleeping,
            # slowing down a shared GPU or counting these priors as real queries.
            pool.samples[port] = [latency]
            pool.services[port]["latency"] = latency
            pool.last_completion[port] = time.monotonic() - 20
        begin = time.monotonic()
        rows = await asyncio.gather(
            *(
                arena.branch(
                    cases[i % len(cases)], f"recheck-{output.parent.name}-{trial}-{i}", 500 + i, probe
                )
                for i in range(count)
            )
        )
        await arena.graph.drain()
        elapsed = time.monotonic() - begin
        outcomes = [(r["case"], r["actions"], r["task_success"]) for r in rows]
        if reference is None:
            reference = outcomes
        mismatches = sum(a != b for a, b in zip(reference, outcomes, strict=True))
        if sum(v["calls"] for v in pool.services.values()) != sum(len(r["turns"]) for r in rows):
            raise RuntimeError("Request count mismatch")
        runs.append(
            dict(
                active=active,
                seconds=elapsed,
                episodes=len(rows),
                mismatches=mismatches,
                services=pool.services,
                prior=prior,
                policy=probe.digest,
            )
        )
        store_json(output, runs)
