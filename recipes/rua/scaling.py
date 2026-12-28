"""Fixed-policy concurrency sweep using exactly the same held-out scenes and seeds."""

import asyncio
from statistics import mean
import time

from roboareal.backends.publication import store_json


async def sweep(arena, policy, cases, identity):
    levels = [n for n in (1, 2, 4, 8, 16) if n <= len(arena.nodes) and n <= len(cases)]
    records = []
    reference = None
    for test, limit in enumerate(levels + levels[::-1]):
        gate = asyncio.Semaphore(limit)

        async def episode(i, state):
            async with gate:
                return await arena.branch(state, f"{identity}-{test}-{i}", 80 + i, policy)

        start = time.monotonic()
        rows = await asyncio.gather(*(episode(i, state) for i, state in enumerate(cases)))
        await arena.graph.drain()
        elapsed = time.monotonic() - start
        series = [(r["case"], r["actions"], r["task_success"]) for r in rows]
        if reference is None:
            reference = series
        records.append(
            dict(
                concurrency=limit,
                seconds=elapsed,
                episodes=len(rows),
                calls=sum(len(r["turns"]) for r in rows),
                successes=sum(r["task_success"] for r in rows),
                changed=sum(a != b for a, b in zip(reference, series, strict=True)),
                series=series,
            )
        )
        store_json(arena.root / "scaling-trials.json", records)
    throughput = {
        n: mean(row["episodes"] / row["seconds"] for row in records if row["concurrency"] == n)
        for n in levels
    }
    summary = {
        n: dict(
            episodes_h=3600 * rate,
            speedup=rate / throughput[1],
            concurrency_efficiency=rate / throughput[1] / n,
        )
        for n, rate in throughput.items()
    }
    store_json(arena.root / "scaling.json", summary)
