"""The trainer never imports the simulator project, including during failover."""

import io
import os
import sys
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from roboareal import RoboAReaL
from roboareal.backends.continuation import Recovery
from roboareal.backends.environment import EnvironmentWorker, WorkerTarget, serve
from roboareal.backends.wire import lines, requests
from roboareal.rollout.command import CommandAgent
from roboareal.rollout.external import _Slot

# This project exists only on the child import path.
PROJECT = """
import os
os.write(1, b"native library output\\n")

class World:
    capabilities = dict(level=2, features=["snapshot", "restore", "migrate", "rng", "pending_ops",
                                            "controller_state"], metadata={"isolated_replay": True})
    contract = {"simulator": "counter-1"}

    def __init__(self, slot, gpu, offset=0):
        print("slot", slot, "device", gpu)
        assert "MASTER_ADDR" not in os.environ and "OPENAI_API_KEY" not in os.environ
        assert os.environ["CUDA_VISIBLE_DEVICES"] == str(gpu)
        self.gpu = gpu
        self.offset = offset
        self.position = 0

    def reset(self, seed, options):
        self.position = seed + self.offset
        return self.observe()

    def observe(self):
        return {"position": self.position, "terminated": False}

    def snapshot(self):
        return dict(position=self.position, contract=self.contract)

    def restore(self, state):
        self.position = state["position"]
        return {"verified": True}

    def step(self, action):
        self.position += action["delta"]
        if action.get("exit_gpu") == self.gpu:
            os._exit(17)
        return self.observe()

    def close(self):
        print("reaped")

class Bundled(World):
    capabilities = dict(World.capabilities, metadata={"isolated_replay": True, "bundled_reads": True})

    def readback_view(self):
        return "state"

    def observe_view(self, view):
        return dict(self.observe(), view=view)

    def restore(self, state):
        # A receipt alone cannot establish that a restored position is correct.
        self.position = state["position"] + state.get("drift", 0)
        return {"verified": True}
"""


class WorkerTests(unittest.TestCase):
    def setUp(self):
        project = tempfile.TemporaryDirectory(prefix="factory project ")
        self.addCleanup(project.cleanup)
        self.root = Path(project.name)
        (self.root / "only_in_child.py").write_text(PROJECT, encoding="utf-8")
        self.factory = "only_in_child:World"
        self.target = {"python": sys.executable, "root": project.name}
        self.env = self.enterContext(patch.dict(os.environ, MASTER_ADDR="trainer", OPENAI_API_KEY="trainer"))

    def test_json_process_survives_reset_and_fences_stale_responses(self):
        log = self.root / "worker.log"
        w = EnvironmentWorker(self.factory, 5, 3, WorkerTarget(**self.target), log, kwargs={"offset": 4})
        self.addCleanup(w.close)
        self.assertEqual(w.reset(4)["position"], 8)
        self.assertEqual(w.contract, {"simulator": "counter-1"})
        saved = w.snapshot()
        self.assertEqual(w.step({"delta": -1})["position"], 7)
        self.assertEqual(w.reset(6)["position"], 10)
        self.assertTrue(w.restore(saved)["verified"])
        self.assertEqual(w.observe()["position"], 8)
        self.assertEqual(w.metrics.profile()["reset"]["calls"], 2)
        self.assertGreater(w.metrics.profile()["step"]["received_bytes"], 0)
        self.assertNotIn("only_in_child", sys.modules)
        with patch.object(w.client, "exchange", return_value={"seq": 1}):
            with self.assertRaisesRegex(ValueError, "sequence"):
                w.observe()
        self.assertTrue(w.client.closed)
        self.assertIn("native library output", log.read_text())
        self.assertIn("slot 5 device 3", log.read_text())
        self.assertIn("reaped", log.read_text())

    def test_process_exit_json(self):
        self.failover("json")

    def test_bundled_reads_are_independent_isolated_and_invalidated(self):
        w = EnvironmentWorker(
            "only_in_child:Bundled", 0, 0, WorkerTarget(**self.target), self.root / "worker.log"
        )
        self.addCleanup(w.close)
        w.reset(4)
        self.assertEqual(w.step({"delta": 3}), {"position": 7, "terminated": False})
        seq = w.sequence
        state = w.snapshot()
        state["position"] = 0
        state["contract"]["simulator"] = "changed"
        self.assertEqual(w.snapshot(), {"position": 7, "contract": {"simulator": "counter-1"}})
        self.assertEqual(w.sequence, seq)
        self.assertEqual(w.step({"delta": 5})["position"], 12)
        self.assertEqual(w.snapshot()["position"], 12)
        self.assertTrue(w.restore({"position": 8, "drift": 2})["verified"])
        seq = w.sequence
        self.assertEqual(w.snapshot()["position"], 10)
        w.observe_view("state")["position"] = -1
        self.assertEqual(w.observe_view("state")["position"], 10)
        self.assertEqual(w.sequence, seq)
        self.assertEqual(w.metrics.bundled_reads(), {"snapshot": 4, "state": 2})
        self.assertEqual(w.observe_view("progress")["view"], "progress")
        self.assertNotIn("view", w.observe())
        self.assertEqual(w.sequence, seq + 2)
        w.reset(9)
        self.assertEqual(w.snapshot()["position"], 9)
        self.assertEqual(w.observe_view("state")["position"], 9)
        self.assertEqual(w.metrics.profile()["snapshot"]["calls"], 1)
        w.metrics.clear()
        self.assertEqual(w.metrics.bundled_reads(), {})
        w.step({"delta": 2})
        w.close()
        with self.assertRaisesRegex(RuntimeError, "closed"):
            w.snapshot()

    def test_malformed_bundle_closes_channel_without_reusing_a_previous_snapshot(self):
        w = EnvironmentWorker(
            "only_in_child:Bundled", 0, 0, WorkerTarget(**self.target), self.root / "worker.log"
        )
        self.addCleanup(w.close)
        w.reset(4)
        w.step({"delta": 1})
        self.assertEqual(w.snapshot()["position"], 5)
        bad = {
            "seq": w.sequence + 1,
            "result": {},
            "compute_ns": 0,
            "reads": {"snapshot": {}, "view": "full", "observation": {}},
        }
        with patch.object(w.client, "exchange", return_value=bad):
            with self.assertRaisesRegex(ValueError, "readback"):
                w.step({"delta": 3})
        self.assertTrue(w.client.closed)
        with self.assertRaisesRegex(RuntimeError, "closed"):
            w.snapshot()

    @unittest.skipUnless(find_spec("msgpack"), "requires the workers extra")
    def test_process_exit_binary(self):
        self.failover("msgpack")

    def failover(self, transport):
        options = dict(
            command=["agent"],
            reward=f"{__name__}:WorkerTests",
            tasks=[{"seed": 2}],
            environment=self.factory,
            workers=[dict(self.target, transport=transport, standby={"gpu": 7})],
        )
        args = SimpleNamespace(episode_timeout=20, render_gpus=[0, 4], output=self.root)
        adapter = CommandAgent(args, options)
        slot = _Slot(2, 0, SimpleNamespace(adapter=adapter, recovery=Recovery(interval=3)))
        self.addCleanup(slot.stop)
        slot.prepare()
        simulator = slot.env
        simulator.reset(2)
        simulator.step({"delta": 3})
        first = simulator.worker
        self.assertEqual(simulator.step({"delta": 4, "exit_gpu": 0})["position"], 9)
        self.assertEqual(first.client.worker.process.returncode, 17)
        self.assertEqual(simulator.worker.observe()["position"], 9)
        self.assertEqual(simulator.generation, 1)
        self.assertIn("slot 2 device 7", (self.root / "simulators" / "slot-2-1.log").read_text())
        counts = adapter.worker_metrics.profile()
        self.assertEqual(counts["step"]["failures"], 1)
        self.assertEqual(counts["step"]["calls"], 4)
        self.assertEqual(counts["open"]["calls"], 2)
        self.assertEqual(counts["restore"]["calls"], 1)
        self.assertGreater(counts["restore"]["compute_ns"], 0)

    def test_adapter_error_is_terminal_and_not_retried(self):
        w = EnvironmentWorker(self.factory, 0, 0, WorkerTarget(**self.target), self.root / "worker.log")
        self.addCleanup(w.close)
        w.reset(0)
        with self.assertRaisesRegex(RuntimeError, "KeyError"):
            w.step({})
        self.assertTrue(w.client.closed)
        self.assertEqual(w.metrics.profile()["step"]["failures"], 1)

    def test_reject_bad_worker_configuration_at_plan(self):
        config = dict(
            model=str(self.root),
            output=str(self.root / "training"),
            actor_gpus=[2],
            inference_gpus=[0],
            render_gpus=[0, 1],
        )

        def plan(workers, factory=self.factory):
            return RoboAReaL(
                config,
                agent=["agent"],
                reward="project:grade",
                tasks=[{"seed": 0}],
                environment=factory,
                workers=workers,
            ).plan()

        self.assertEqual(plan([self.target])["render_gpus"], [0, 1])
        plan([self.target, dict(self.target, host="worker-a")])
        self.assertFalse((self.root / "training").exists())
        with self.assertRaises(ValueError):
            plan([self.target], factory=None)
        for invalid in (
            [],
            "a",
            [self.target] * 3,
            [{}],
            [dict(self.target, standby="bad")],
            [dict(self.target, host="-invalid")],
            [dict(self.target, timeout=0)],
            [dict(self.target, gpu=True)],
            [dict(self.target, transport="pickle")],
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                plan(invalid)

    def test_reject_invalid_frames_and_request_sequence(self):
        for data in (b"\x00", b"\x00\x00\x00\x03ab"):
            with self.assertRaises(EOFError):
                list(requests(io.BytesIO(data)))
        with self.assertRaises(ValueError):
            list(lines(io.BytesIO(b"{}")))
        received = []
        with patch("traceback.print_exc"):
            serve(self.factory, 0, 0, [dict(op="open", seq=2, arguments={})], received.append)
        self.assertIn("sequence mismatch", received[0]["error"])
