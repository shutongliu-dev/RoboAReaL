import asyncio
from pathlib import Path
import tempfile
import unittest

from roboareal.allocation import Allocator, corrected_advantages, extension_probability
from roboareal.conformance import certify, enforce
from roboareal.execution import ExecutionDAG, Fleet
from roboareal.states import StateStore


class StateTests(unittest.IsolatedAsyncioTestCase):
    async def test_immutable_branch_manifest_and_training_split(self):
        from recipes.rua.branches import attach
        from roboareal.states import digest
        from types import SimpleNamespace
        import json

        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            source = StateStore(path / "states")
            target = StateStore(path / "target")
            data = dict(contract={"task": "push"}, context=[], tools={}, physical={}, rng={})
            root = target.save(node="start", **data)
            child = source.save(node="next", **data)
            arena = SimpleNamespace(store=target, indices={"push/17/start": root})
            label = "push/17/" + child
            manifest = path / "bank.json"
            bank = dict(eligible=[label], selected={label: dict(root="push/17/start")})
            manifest.write_text(json.dumps(bank))
            attach(arena, manifest, digest(bank))
            self.assertEqual(arena.store.load(arena.indices[label]), source.load(child))
            with self.assertRaises(ValueError):
                attach(arena, manifest, "0" * 64)
            bank["selected"][label]["root"] = "push/101/start"
            manifest.write_text(json.dumps(bank))
            with self.assertRaises(ValueError):
                attach(arena, manifest, digest(bank))

    async def test_portable_state_independent_context_and_seed(self):
        with tempfile.TemporaryDirectory() as temp:
            a, b = [StateStore(Path(temp) / n) for n in ("a", "b")]
            key = a.save(
                contract={"task": "push"},
                node="n",
                context=[{"message": "move"}],
                tools={"pending": False},
                physical={"q": [1]},
                rng={"policy_seed": 7},
            )
            b.ingest(key, a.export(key))
            with self.assertRaises(ValueError):
                b.ingest("0" * 64, a.export(key))

            class Worker:
                async def exchange(self, job):
                    return dict(key=job["key"], contract=job["state"]["contract"], verified=True)

            branch, _ = await b.restore(Worker(), key, branch_seed=88)
            branch["context"].clear()
            self.assertEqual(branch["rng"]["policy_seed"], 88)
            self.assertEqual(b.load(key), a.load(key))
            b.quarantine(key, "drift")
            with self.assertRaises(ValueError):
                await b.restore(Worker(), key)
            self.assertTrue(a.allowed(key))

    def test_no_checkpoint_mid_tool_or_after_done(self):
        with tempfile.TemporaryDirectory() as temp:
            for tools, state in [({"pending": True}, {}), ({}, {"terminal": True})]:
                with self.assertRaises(ValueError):
                    StateStore(temp).save(
                        contract={"task": "a"}, node="n", context=[], tools=tools, physical=state, rng={}
                    )

    def test_replay_instability_and_migration_drift(self):
        rows = [
            dict(case=s, script_id=0, task_success=ok) for s, ok in [("a", True), ("a", False), ("b", True)]
        ]
        evidence = certify(dict(replay=rows, fork=rows[:2] + [dict(rows[2], task_success=False)]))
        self.assertTrue(evidence["a"]["unstable_replay"])
        self.assertFalse(evidence["b"]["eligible"])
        with tempfile.TemporaryDirectory() as temp:
            store = StateStore(temp)
            bank = {
                s: store.save(contract={"task": s}, node="n", context=[], tools={}, physical={}, rng={})
                for s in "abc"
            }
            self.assertEqual(enforce(store, bank, evidence), list("abc"))


class ExecutionTests(unittest.IsolatedAsyncioTestCase):
    async def test_resource_overlap_and_dependencies(self):
        graph = ExecutionDAG({"gpu": 1, "cpu": 1})
        entered = asyncio.Event()
        release = asyncio.Event()

        async def primary():
            entered.set()
            await release.wait()
            return 3

        async def independent():
            await entered.wait()
            release.set()

        async def child(x):
            return x + 1

        graph.submit("a", "gpu", primary)
        graph.submit("b", "cpu", independent)
        result = graph.submit("c", "gpu", child, depends=["a"], resources={"gpu": 1, "cpu": 1})
        self.assertEqual(await asyncio.wait_for(result, 2), 4)
        await graph.drain()
        self.assertEqual(graph.free, {"gpu": 1, "cpu": 1})
        with self.assertRaises(ValueError):
            graph.submit("a", "gpu", primary, depends=["absent"])

    async def test_failure_propagates_without_leaking_lease(self):
        graph = ExecutionDAG({"vla": 1})

        async def fail():
            raise RuntimeError("failed")

        graph.submit("a", "vla", fail)
        graph.submit("b", "vla", fail, depends=["a"])
        with self.assertRaises(RuntimeError):
            await graph.drain()
        self.assertEqual(graph.free["vla"], 1)

    async def test_affinity_and_straggler(self):
        f = Fleet(["x", "y"])
        f.resident[1] = "key"
        async with f.lease("key", migration_s=1) as (i, _):
            self.assertEqual(i, 1)
        f.times[1].append(5)
        async with f.lease("key", migration_s=1) as (i, _):
            self.assertEqual(i, 0)


class AllocationTests(unittest.TestCase):
    def test_unseen_bonus_preserves_support_and_expires(self):
        a = Allocator({"x": "A", "y": "A", "z": "B"}, coverage=0.6)
        b = Allocator(a.states)
        with self.assertRaises(ValueError):
            Allocator(a.states, coverage=0.9)
        for key in a.states:
            for alloc in (a, b):
                alloc.observe(key, [0, 1], [False, True], 1.0)
            q = a.propose(34)["probabilities"]
            self.assertAlmostEqual(sum(q.values()), 1.0)
            self.assertTrue(all(q[k] >= 0.3 * p for k, p in a.target.items()))
            if key == "y":
                self.assertGreater(q["z"], 0.75)
        self.assertEqual(a.propose(34), b.propose(34))

    def test_training_descendants_never_enter_eval(self):
        from recipes.rua.runtime import TASKS
        from recipes.rua.learning import held_states

        bank = {
            f"{t}/{s}/{k}": None
            for t in TASKS
            for s in (17, 18, 101, 102)
            for k in ("hover", "contact_ready", "captured-child")
        }
        self.assertEqual(len(held_states(bank)), 8)
        self.assertFalse(any("child" in k or "/17/" in k for k in held_states(bank)))

    def test_support_even_for_low_reward_and_expensive_cases(self):
        a = Allocator({"s": "A", "t": "A", "u": "B"})
        for _ in range(10):
            a.observe("s", [1, 1], [True, True], 9)
            a.observe("t", [0, 1], [False, True], 1)
        q = a.propose(1)["probabilities"]
        self.assertAlmostEqual(sum(q.values()), 1)
        self.assertGreater(q["t"], q["s"])
        self.assertTrue(all(q[k] >= 0.30 * p for k, p in a.target.items()))
        self.assertEqual(a.report()["tasks"]["A"]["success"], 0.75)
        self.assertEqual(a.propose(2, False)["probabilities"], a.target)

    def test_conditional_inclusion_correction_in_expectation(self):
        # Average of per-episode contributions. The second pair can be
        # omitted, but the first pair must keep its original expectation.
        def loss(p, n):
            rows = [
                dict(
                    identity=i,
                    state_key="s",
                    policy_version="v",
                    target=0.25,
                    proposal=0.5,
                    reward=float(i % 2),
                    pair=i // 2,
                    inclusion=1 if i < 2 else p,
                )
                for i in range(n)
            ]
            a = corrected_advantages(rows)
            return sum(a[i] * i * i for i in range(n)) / n

        p = extension_probability({"forecast": 0.5}, [1, 0])
        self.assertAlmostEqual(p * loss(p, 4) + (1 - p) * loss(p, 2), loss(1, 4))
        with self.assertRaises(ValueError):
            loss(0, 4)
