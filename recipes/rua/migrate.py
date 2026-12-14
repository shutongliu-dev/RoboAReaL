"""Exercise cross-host continuation, failure recovery and control chunk batching."""

import argparse
import asyncio
from contextlib import AsyncExitStack
import json
import math
from pathlib import Path
import statistics
import time

from roboareal.backends.worker import SimulatorWorker, worker_command
from roboareal.elastic import ElasticFleet, RecoverableSimulator
from roboareal.states import StateStore


def delta(a, b):
    return max(abs(x - y) for x, y in zip(a["physical"]["state"], b["physical"]["state"], strict=True))


async def main(out, placements, burst=False):
    if len(placements) < 2:
        raise ValueError("Need at least two placements")
    out.mkdir(parents=True)
    store = StateStore(out / "states")
    async with AsyncExitStack() as stack:

        async def spawn(i):
            p = placements[i]
            cmd = worker_command(
                p["python"], p["root"], "recipes.rua.mj_worker", gpu="", host=p.get("host")
            )
            return await stack.enter_async_context(
                RecoverableSimulator(SimulatorWorker(cmd, out / f"{i}.log", 30, binary=True))
            )

        workers = [await spawn(i) for i in range(len(placements))]
        fleet = ElasticFleet(workers)
        a, b = workers[:2]
        await asyncio.gather(*(x.worker.exchange(dict(op="reset")) for x in workers))
        controls = [[0.85, -0.12]] * 110
        first = await a.worker.exchange(dict(op="step", controls=controls))
        key = store.save(
            contract=first["contract"],
            node="contact",
            physical=first["physical"],
            context=[{"tool": "reach"}],
            tools=dict(phase=1),
            rng=dict(seed=17),
        )
        suffix = [[0.14 * math.sin(i / 40), 0.18] for i in range(160)]
        reference = await a.worker.exchange(dict(op="step", controls=suffix))

        async def execute(wrapper, key, actions, chunk=160, inject=False):
            async def attempt(worker, generation):
                state, ack = await store.restore(worker, key)
                if state["tools"]["phase"] != 1 or state["context"] != [{"tool": "reach"}]:
                    raise ValueError("Lost agent checkpoint")
                if inject and generation == 0:
                    await worker.exchange(dict(op="step", controls=actions[:5]))
                    # Fault injection is restricted to this benchmark's child.
                    worker.process.kill()
                    await worker.process.wait()
                for j in range(0, len(actions), chunk):
                    receipt = await worker.exchange(dict(op="step", controls=actions[j : j + chunk]))
                return receipt

            return await wrapper.attempt(attempt)

        remote = await execute(b, key, suffix)
        err = delta(reference, remote)
        if err > 1e-8 or first["qpos"][2] <= 0:
            raise ValueError(f"Unverified physical continuation {err}, load {first['qpos'][2]}")
        second = store.save(
            contract=remote["contract"],
            node="transfer",
            physical=remote["physical"],
            context=[{"tool": "reach"}],
            tools=dict(phase=1),
            rng=dict(seed=18),
            parent=key,
        )
        back = await execute(a, second, suffix)
        same = await execute(b, second, suffix)
        t = time.monotonic()
        recovered = await execute(a, key, suffix, inject=True)
        duration = time.monotonic() - t
        if delta(back, same) > 1e-8 or delta(recovered, reference) > 1e-8 or a.generation != 1:
            raise ValueError("Migration/failover mismatch")

        async def sample(index, limit, chunk):
            async with fleet.lease(key, required=index) as (_, w):
                start = time.monotonic()
                for k in range(limit):
                    result = await execute(w, key, suffix, chunk)
                    if delta(reference, result) > 1e-8:
                        raise ValueError("Batching changed physical result")
                return time.monotonic() - start

        times = []
        for n in (1, 2, 4, 8):
            if n > len(workers):
                continue
            start = time.monotonic()
            latencies = await asyncio.gather(*(sample(i, 6, 160) for i in range(n)))
            wall = time.monotonic() - start
            times.append(dict(workers=n, seconds=wall, episodes_s=n * 6 / wall, workers_s=latencies))
        remote_times = []
        for n in (1, 2, 4, 8, 8, 4, 2, 1):
            if n >= len(workers):
                continue
            starts = [w.worker.sent + w.worker.received for w in workers[1 : n + 1]]
            start = time.monotonic()
            serviced = await asyncio.gather(*(sample(i, 12, 160) for i in range(1, n + 1)))
            wall = time.monotonic() - start
            traffic = sum(w.worker.sent + w.worker.received - x for w, x in zip(workers[1 : n + 1], starts))
            remote_times.append(
                dict(workers=n, seconds=wall, episodes_s=n * 12 / wall, workers_s=serviced, bytes=traffic)
            )
        await fleet.drain_slot(1)
        await b.__aexit__(None, None, None)
        replacement = await spawn(1)
        index = await fleet.add(replacement)
        await sample(index, 1, 160)
        batching = {}
        for chunk in (10, 160, 160, 10):
            batching.setdefault(chunk, []).append(await sample(index, 3, chunk))
        elastic = []
        if burst:

            async def close(worker):
                await worker.__aexit__(None, None, None)

            # Remote continuations only. Controller slot zero remains available.
            for count in (0, 2, 8, 16, 2, 0):
                start = time.monotonic()
                size = await fleet.reconcile(
                    count + 1, spawn, close, minimum=1, maximum=len(workers), per_worker=1, preserve=(0,)
                )
                admitted = time.monotonic()

                async def job():
                    async with fleet.lease(key, migration_s=0.03) as (i, slot):
                        receipt = await execute(slot, key, suffix)
                        if delta(reference, receipt) > 1e-8:
                            raise ValueError("Elastic worker restored the wrong prefix")
                        fleet.resident[i] = key
                        return i

                async with fleet.lease(None, required=0):
                    slots = await asyncio.gather(*(job() for _ in range(count)))
                elastic.append(
                    dict(
                        queued=count,
                        workers=size - 1,
                        resize_s=admitted - start,
                        work_s=time.monotonic() - admitted,
                        slots=slots,
                    )
                )
        report = dict(
            elastic=elastic,
            cross_host=first["host"] != remote["host"],
            version=first["contract"]["version"],
            displacement_m=first["qpos"][2],
            forward_error=err,
            return_error=delta(back, same),
            retry_error=delta(recovered, reference),
            recovery_s=duration,
            events=a.events,
            fleet=fleet.records,
            throughput=times,
            remote=remote_times,
            batching_s=batching,
            remote_chunk_speedup=statistics.mean(batching[10]) / statistics.mean(batching[160]),
        )
        (out / "migration.json").write_text(json.dumps(report, indent=2))
        print(json.dumps(report), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--placements", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--burst", action="store_true")
    cli = p.parse_args()
    asyncio.run(main(cli.output, json.loads(cli.placements.read_text()), cli.burst))
