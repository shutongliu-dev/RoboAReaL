"""Camera requests and policy-visible receipts across RUA training paths."""

import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from examples.blackbox_agent.manipulation import Cube
from recipes.rua.runtime import Arena, restored_view_key
from roboareal.inference.router import ReplicaPool
from roboareal.rollout.external import Episode


class CameraTests(unittest.IsolatedAsyncioTestCase):
    @patch("recipes.rua.env_adapter.WorkerClient")
    def test_program_receipt_keeps_reward_and_early_terminal_frame(self, client):
        with TemporaryDirectory() as tmp:
            args = SimpleNamespace(output=Path(tmp), maniskill_python="python", episode_timeout=10)
            cube = Cube(args, {})
            env = cube.environment(0, 0)
            tools = {}
            gateway = SimpleNamespace(
                tools=SimpleNamespace(register_local=lambda name, fn, **kw: tools.update({name: fn})),
                environments=SimpleNamespace(
                    observe=lambda _: env.observe(), step=lambda _, action: env.step(action)
                ),
            )
            tick = 0
            frames = []
            tcp = [0.1, 0.2, 0.3]

            def exchange(cmd):
                nonlocal tick
                if cmd["op"] == "reset":
                    tick = 0
                    return dict(contract={}, fixture=tcp, tcp=tcp)
                if cmd["op"] == "render":
                    frames.append((cmd["view"], tick))
                    return dict(tcp=tcp, image=str(tick))
                self.assertEqual(cmd["op"], "execute")
                tick += 1
                return dict(tcp=tcp, elapsed=tick, last_reward=0.8, terminal=tick == stop)

            client.return_value.exchange.side_effect = exchange
            for stop in (3, 4):
                frames.clear()
                ep = Episode(args.output, "s", cube.task(2), gateway, "env", env.reset(17))
                cube.setup(ep)
                self.assertFalse(frames)
                self.assertEqual(tools["observe_robot"]({}, None)["image"], "2")
                self.assertEqual(env.observe()["image"], "2")
                receipt = tools["run_program"]({"code": "lower()\npush()"}, None)
                self.assertTrue(receipt["terminated"])
                self.assertEqual(receipt["image"], str(stop))
                self.assertEqual(ep.observation["last_reward"], 0.8)
                self.assertEqual(frames, [("agent", 2), ("agent", stop)])

    @patch("recipes.rua.env_adapter.WorkerClient")
    def test_external_workers_share_frames_only_for_matching_physical_state(self, client):
        with TemporaryDirectory() as tmp:
            cube = Cube(SimpleNamespace(output=Path(tmp), maniskill_python="python", episode_timeout=10), {})
            left, right = [cube.environment(i, i) for i in range(2)]
            tcp = [0.1, 0.2, 0.3]
            start = dict(contract={}, fixture=tcp, tcp=tcp, view_key="one")
            client.return_value.exchange.side_effect = [
                start,
                start,
                dict(tcp=tcp, image="first"),
                dict(tcp=tcp, view_key="two", last_reward=0.5),
                dict(tcp=tcp, image="second"),
            ]
            for worker in left, right:
                worker.reset(17)
            left.observe()["tcp"][0] = 123
            self.assertEqual(right.observe()["image"], "first")
            self.assertEqual(right.observe()["tcp"], tcp)
            right.step(dict(target=tcp))
            self.assertEqual(right.observe()["image"], "second")
            self.assertEqual(cube.visual_cache.stats()["hits"], 1)

    def test_restore_tolerance_does_not_imply_pixel_identity(self):
        self.assertEqual(restored_view_key("saved", dict(max_abs=0)), "saved")
        self.assertIsNone(restored_view_key("saved", dict(max_abs=1e-7)))
        self.assertEqual(restored_view_key("saved", dict(max_abs=1e-7, view_key="actual")), "actual")

    async def test_pose_forks_share_agent_frames_but_never_borrow_another_slot(self):
        with TemporaryDirectory() as tmp:
            args = SimpleNamespace(nodes=[dict(gpu=0)], pose=True, shared_rgb=True, visual_cache=4096)
            arena = Arena(tmp, args)
            one = SimpleNamespace(exchange=AsyncMock(return_value=dict(image="image", tcp=[1])))
            two = SimpleNamespace(exchange=AsyncMock(return_value=dict(rgb_slot=2)))
            (await arena.observe(one, "key", True))["tcp"][0] = 2
            self.assertEqual((await arena.observe(two, "key", True))["tcp"], [1])
            self.assertEqual(await arena.observe(two, "key", True, view="native"), dict(rgb_slot=2))
            two.exchange.assert_awaited_once_with(dict(op="render", view="native"))
            await arena.observe(one, "key", False)
            self.assertEqual(one.exchange.await_count, 2)

    async def test_inline_native_and_agent_cameras_have_distinct_cache_entries(self):
        with TemporaryDirectory() as tmp:
            arena = Arena(tmp, SimpleNamespace(nodes=[dict(gpu=0)], pose=True, visual_cache=4096))
            worker = SimpleNamespace(
                exchange=AsyncMock(side_effect=[dict(image="jpeg"), dict(base="rgb", qpos=[1])])
            )
            self.assertEqual((await arena.observe(worker, "state", True))["image"], "jpeg")
            native = await arena.observe(worker, "state", True, view="native")
            native["qpos"][0] = 99
            fresh = await arena.observe(worker, "state", True, view="native")
            self.assertEqual(fresh, dict(base="rgb", qpos=[1]))
            self.assertEqual(worker.exchange.await_count, 2)

    @patch("roboareal.inference.router.time.monotonic", return_value=1.0)
    def test_visual_affinity_respects_load_and_weight_binding(self, clock):
        pool = ReplicaPool([1, 2])
        for p in (1, 2):
            pool.admit(p, "a", "sha")
        with pool.lease("a", "sha", visual_key="im") as first:
            self.assertEqual(first, 1)
            clock.return_value = 1.1
        with pool.lease("a", "sha", visual_key="im") as warm:
            self.assertEqual(warm, 1)
            with pool.lease("a", "sha", visual_key="im") as other:
                self.assertEqual(other, 2)
        pool.admit(2, "b", "new")
        with pool.lease("b", "new", visual_key="im") as port:
            self.assertEqual(port, 2)
        self.assertEqual(pool.services[1]["visual_routes"], 1)
        self.assertNotIn("visual_routes", pool.services[2])

    async def test_native_view_only_on_delegation(self):
        for state_only in (False, True):
            with TemporaryDirectory() as tmp:
                arena = Arena(tmp, SimpleNamespace(nodes=[dict(gpu=0)], pose=True))
                arena.fleet = SimpleNamespace(resident={})
                arena.store.restore = AsyncMock(
                    return_value=(dict(context=[], tools={}), dict(host="local", pid=1, pci="gpu"))
                )
                arena.vla = SimpleNamespace(exchange=AsyncMock(return_value=dict(op="chunk")))
                views = []

                async def exchange(cmd):
                    if cmd["op"] == "render":
                        views.append(cmd["view"])
                        if cmd["view"] == "native":
                            return dict(base="rgb")
                        return dict(image="jpeg", tcp=[0.0, 0.0, 0.0])
                    if cmd["op"] == "observe_state":
                        return dict(tcp=[0.0, 0.0, 0.0])
                    return dict(tcp=[0.0, 0.0, 0.0], terminal=False, reward=0.0, success=False, elapsed=1)

                async def policy(identity, seed, turn, obs, context):
                    self.assertEqual("image" in obs, not state_only)
                    self.assertNotIn("base", obs)
                    return "AD"[turn], None

                policy.state_only = state_only
                result = await arena._execute(
                    "state",
                    "ep",
                    17,
                    policy,
                    2,
                    False,
                    0,
                    SimpleNamespace(exchange=exchange),
                    "key",
                    "PushCube-v1",
                    17,
                    "hover",
                    True,
                    time.monotonic(),
                )
                await arena.graph.drain()
                self.assertEqual(result["actions"], ["A", "D"])
                self.assertEqual(views, ["native"] if state_only else ["agent", "agent", "native"])
                arena.vla.exchange.assert_awaited_once_with(
                    dict(op="infer", seed=18, observation=dict(base="rgb"))
                )
