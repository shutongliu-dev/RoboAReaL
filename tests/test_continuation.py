"""Failure boundaries for isolated, disposable simulator slots."""
from types import SimpleNamespace
import unittest

from roboareal.backends.continuation import Recovery, SimulatorContinuation
from roboareal.capabilities import CapabilityOffer, CapabilityError
from roboareal.rollout.external import _Slot


class CounterWorld:
    capabilities = CapabilityOffer(2, frozenset({"snapshot", "restore", "migrate", "controller_state",
                                                 "rng", "pending_ops"}), metadata={"isolated_replay": True})
    contract = "sim"
    closed = False
    fail = False
    drift = False

    def reset(self, seed, options=None):
        self.position = seed
        return self.observe()

    def step(self, action):
        if self.closed:
            raise AssertionError("step after close")
        self.position += action.pop("delta") + int(self.drift)
        if self.fail:
            raise EOFError("lost reply")
        return self.observe()

    def observe(self):
        return {"position": self.position, "terminated": self.position >= 100}

    def snapshot(self):
        return {"contract": self.contract, "position": self.position}

    def restore(self, state):
        self.position = state["position"]
        return {"verified": True}

    def close(self):
        self.closed = True


class ContinuationTests(unittest.TestCase):
    def create(self, count=3, fail=False):
        self.worlds = []
        self.records = []
        def launch(generation):
            world = CounterWorld()
            world.fail = fail
            self.worlds.append(world)
            return world
        sim = SimulatorContinuation(launch, Recovery(interval=count))
        self.addCleanup(sim.close)
        self.enterContext(sim.events(self.records.append))
        sim.reset(0)
        return sim

    def test_acknowledged_suffix_and_lost_action_delivered_once(self):
        sim = self.create()
        action = {"delta": 3}
        for _ in range(5):
            sim.step(action)
        sim.worker.fail = True
        self.assertEqual(sim.step(action)["position"], 18)
        self.assertTrue(self.worlds[0].closed)
        self.assertEqual(action, {"delta": 3})
        self.assertEqual(self.records[-1]["replayed"], 2)
        self.assertEqual(self.records[-1]["cause"], "EOFError")
        self.assertEqual(len(self.worlds), 2)

    def test_rejects_hardware_or_incomplete_worker_before_reset(self):
        world = CounterWorld()
        world.capabilities = CapabilityOffer(2, world.capabilities.features)
        with self.assertRaises(CapabilityError):
            SimulatorContinuation(lambda _: world, Recovery())
        self.assertTrue(world.closed)
        for options in (dict(interval=0), dict(max_restarts=True), dict(interval=-1)):
            with self.assertRaises(ValueError):
                Recovery(**options)

    def test_fresh_restore_verifies_state_and_observation(self):
        for invalid in ("state", "observation", "receipt", "suffix"):
            with self.subTest(invalid=invalid):
                sim = self.create()
                sim.step({"delta": 1})
                sim.worker.fail = True
                peer = CounterWorld()
                if invalid == "state":
                    peer.snapshot = lambda: {}
                elif invalid == "observation":
                    peer.observe = lambda: {"position": 999}
                elif invalid == "receipt":
                    peer.restore = lambda s: {"verified": False}
                else:
                    peer.drift = True
                sim.factory = lambda _: peer
                with self.assertRaises(ValueError):
                    sim.step({"delta": 1})
                self.assertTrue(peer.closed)
                with self.assertRaisesRegex(ValueError, "active"):
                    sim.step({"delta": 1})

    def test_ambiguous_failure_exhausts_budget_and_semantic_errors_never_retry(self):
        sim = self.create(fail=True)
        with self.assertRaises(EOFError):
            sim.step({"delta": 1})
        self.assertEqual(len(self.worlds), 2)
        sim = self.create()
        with self.assertRaises(KeyError):
            sim.step({"invalid": 2})
        self.assertEqual(len(self.worlds), 1)

    def test_local_os_failure_is_not_a_transport_timeout(self):
        sim = self.create()
        def broken(action):
            raise FileNotFoundError("missing model")
        sim.worker.step = broken
        with self.assertRaises(FileNotFoundError):
            sim.step({"delta": 1})
        self.assertEqual(len(self.worlds), 1)

    def test_slot_can_move_between_worker_devices_after_transport_loss(self):
        routes = []
        class Project:
            def environment(self, slot, gpu):
                routes.append((slot, gpu))
                return CounterWorld()

            def replacement_environment(self, slot, gpu, generation):
                return self.environment(slot, gpu + generation)
        slot = _Slot(3, 4, SimpleNamespace(adapter=Project(), recovery=Recovery()))
        self.addCleanup(slot.stop)
        slot.prepare()
        slot.env.restore({"contract": "sim", "position": 17})
        slot.env.observe()
        slot.env.worker.fail = True
        self.assertEqual(slot.env.step({"delta": 2})["position"], 19)
        self.assertEqual(routes, [(3, 4), (3, 5)])
        self.assertTrue(slot.env.step({"delta": 99})["terminated"])
        with self.assertRaises(ValueError):
            slot.env.step({"delta": 1})
        slot.env.reset(2)
        self.assertEqual(len(slot.env.journal), 0)
        self.assertEqual(slot.env.restarts, 0)
