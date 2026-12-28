import asyncio
import importlib.util
import io
import tempfile
import unittest

from recipes.rua.harness import parse_program
from roboareal.execution import ExecutionDAG
from roboareal.inference.router import ReplicaPool
from roboareal.states import StateStore
from roboareal.timeline import overlap
from roboareal.tree import TrajectoryTree


class OnlineTests(unittest.TestCase):
    def test_recursive_proposals_and_replay(self):
        tree = TrajectoryTree({"a": "A", "b": "B", "c": "B"}, fraction=0.4, depth=2, capacity=1)
        rows = [
            dict(actions=["lower", "push"], decisions=["x"], reward=1.0),
            dict(actions=["lower", "pull"], decisions=["y"], reward=0.0),
        ]
        event = tree.discover("a", rows)
        self.assertEqual(event["spread"], 1.0)
        tree.expand(event)
        key = event["label"]
        self.assertAlmostEqual(tree.target["a"], 0.30)
        self.assertAlmostEqual(tree.target[key], 0.20)
        tree.expand(dict(label="xx", parent=key))
        self.assertNotIn(key, tree.target)
        self.assertIsNone(tree.discover("xx", rows))
        self.assertEqual(tree.evicted, 1)
        tree.observe(key, [1.0, 0.0], [True, False], 1.0)  # completed after eviction
        q = tree.propose(2)["probabilities"]
        self.assertAlmostEqual(sum(q.values()), 1)
        self.assertTrue(all(q[k] >= 0.30 * p for k, p in tree.target.items()))
        self.assertEqual(tree.depth["xx"], 2)
        with self.assertRaises(ValueError):
            tree.expand(dict(label="xxx", parent="xx"))

    def test_changing_the_priority_does_not_change_target_mass(self):
        tree = TrajectoryTree({"a": "A", "b": "B"})
        for _ in range(6):
            tree.observe("a", [0.0, 1.0], [False, True], 1.0)
            tree.observe("b", [0.0, 0.03], [False, False], 1.0)
        tree.binary_focus = 0.8
        self.assertGreater(tree.propose(3)["probabilities"]["a"], 0.5)
        self.assertEqual(tree.target, {"a": 0.5, "b": 0.5})

    @unittest.skipUnless(importlib.util.find_spec("msgpack"), "requires msgpack")
    def test_framed_transport(self):
        from roboareal.backends.wire import requests, frame, length

        payloads = [{"seed": 12, "raw": bytes(range(256))}, {"op": "stop"}]
        stream = io.BytesIO(b"".join(map(frame, payloads)))
        self.assertEqual(list(requests(stream)), payloads)
        for n in (0, 8 * 1024 * 1024 + 1):
            with self.assertRaises(ValueError):
                length(n.to_bytes(4, "big"))

    @unittest.skipUnless(importlib.util.find_spec("uni_robot_agent"), "requires upstream SDK")
    def test_sdk_session_mcp_call(self):
        from recipes.rua.session import run_session
        from uni_robot_agent.events import EventBus
        from uni_robot_agent.tools.toolkit import ToolDef, Toolkit, ToolOutput
        from uni_robot_agent.execution.serial import SerialToolExecutor
        from uni_robot_agent.agents.contracts import AgentResult

        toolkit = Toolkit()
        calls = []

        def handler():
            calls.append("lower")
            return ToolOutput()

        toolkit.register_tools(
            [
                ToolDef(
                    "lower",
                    dict(name="lower", description="lower", input_schema=dict(type="object", properties={})),
                    handler,
                )
            ]
        )
        toolkit.set_solved_fn(lambda: bool(calls))

        async def drive(invoke):
            self.assertTrue(await asyncio.to_thread(invoke, "lower"))
            return AgentResult(success=bool(calls), turns_used=1, tool_calls=1)

        with tempfile.TemporaryDirectory() as temp:
            executor = SerialToolExecutor(toolkit)
            try:
                result = asyncio.run(
                    run_session(temp + "/s", "push", "test", toolkit, executor, EventBus(), drive, 1)
                )
            finally:
                executor.close()
                toolkit.close()
            self.assertTrue(result.success)
            self.assertEqual(calls, ["lower"])

    def test_program_subset(self):
        allowed = {"lower", "push"}
        self.assertEqual(parse_program("python\nlower()\npush()", allowed), ["lower", "push"])
        for text in [
            None,
            ["push()"],
            "push(3)",
            "lower(); actor()",
            "push();push();push()",
            "obj.push()",
            "while True: push()",
            "push(**{})",
            "lower()\nimport os",
            "push",
        ]:
            self.assertFalse(parse_program(text, allowed))

    def test_cache_budget_isolation(self):
        with tempfile.TemporaryDirectory() as temp:
            store = StateStore(temp, cache_bytes=500)
            keys = [
                store.save(
                    contract={"task": "task"}, node=str(i), physical={"x": i}, context=[], tools={}, rng={}
                )
                for i in range(9)
            ]
            for k in keys:
                store.load(k)["context"].append(1)
            self.assertEqual(store.load(keys[-1])["context"], [])
            self.assertGreater(store.evictions, 0)
            self.assertLessEqual(store.used, store.limit)
            self.assertEqual(store.hits, 1)
            store.path(keys[-1]).write_text("{}")
            with self.assertRaises(ValueError):
                store.load(keys[-1])

    def test_router_releases_on_error(self):
        pool = ReplicaPool([1, 2])
        with self.assertRaises(RuntimeError):
            with pool.lease() as a, pool.lease() as b:
                self.assertNotEqual(a, b)
                raise RuntimeError()
        for stats in pool.services.values():
            self.assertEqual(stats["pending"], 0)
            self.assertEqual(stats["failures"], 1)

    def test_overlap_union(self):
        self.assertEqual(overlap([(1, 10)], [(0, 6), (4, 8)]), 7)

    def test_cross_group_drain(self):
        async def run():
            graph = ExecutionDAG({"vlm": 2})
            gate = asyncio.Event()
            graph.submit("g-1/a", "vlm", gate.wait)
            graph.submit("g-11/a", "vlm", lambda: asyncio.sleep(0))
            await asyncio.wait_for(graph.drain("g-11/"), 1.0)
            self.assertEqual(list(graph.tasks), ["g-1/a"])
            gate.set()
            await graph.drain()

        asyncio.run(run())
