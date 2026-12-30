"""Camera requests and policy-visible receipts across RUA training paths."""

import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from examples.blackbox_agent.manipulation import Cube
from recipes.rua.runtime import Arena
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
