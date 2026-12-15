"""Independent sessions can share deterministic physics while executing their own tools."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest

from roboareal.backends.continuation import Recovery, SimulatorContinuation
from roboareal.capabilities import CapabilityOffer, CapabilityError
from roboareal.resource_plane import ResourceGateway
from roboareal.transitions import TransitionCache


class World:
    capabilities = CapabilityOffer(2, {"snapshot", "restore", "migrate", "rng", "pending_ops", "controller_state"},
                                   metadata={"isolated_replay": True, "deterministic_transitions": True})
    contract = {"world": 42}

    def __init__(self):
        self.position = self.executions = self.bias = 0

    def reset(self, seed, options):
        self.position = seed
        return self.observe()

    def observe(self):
        return {"pixel": [self.position], "reward": self.position / 10, "terminated": self.position >= 10}

    def step(self, action):
        self.executions += 1
        self.position += action.pop("delta") + self.bias
        return self.observe()

    def snapshot(self):
        return {"position": self.position, "controller": self.bias}

    def restore(self, state):
        self.position, self.bias = state["position"], state["controller"]
        return {"verified": True}

    def close(self):
        pass


class TransitionTests(unittest.TestCase):
    def setUp(self):
        self.cache = TransitionCache(4096, timeout=10)
        self.left, self.right = World(), World()

    def run_step(self, world, change):
        action = {"delta": change}
        result = self.cache.step(world, action)
        self.assertEqual(action, {"delta": change})
        return result

    def test_diverge_after_common_prefix_with_independent_rewards_and_actions(self):
        a, first = self.run_step(self.left, 2)
        a["pixel"][0] = 99
        b, second = self.run_step(self.right, 2)
        self.assertEqual(first["source"], "miss")
        self.assertTrue(second["reused"])
        self.assertEqual(b["pixel"], [2])
        self.assertEqual(self.right.executions, 0)
        self.run_step(self.left, 4)
        self.run_step(self.right, 1)
        self.assertEqual(self.left.observe()["reward"], .6)
        self.assertEqual(self.right.observe()["reward"], .3)
        self.assertEqual(self.cache.entries.stats()["misses"], 3)

    def test_controller_and_contract_and_terminal_and_eviction(self):
        self.run_step(self.left, 4)
        self.right.bias = 2
        self.assertFalse(self.run_step(self.right, 4)[1]["reused"])
        other = World()
        other.contract = {"world": 43}
        self.assertFalse(self.run_step(other, 4)[1]["reused"])
        for w in (World(), World()):
            receipt = self.run_step(w, 10)[1]
            self.assertFalse(receipt["reused"])
            self.assertTrue(receipt["terminal"])
            self.assertEqual(w.executions, 1)
        self.cache = TransitionCache(250)
        for n in (2, 3, 2):
            self.assertFalse(self.run_step(World(), n)[1]["reused"])
        self.assertGreater(self.cache.entries.stats()["evicted"], 0)

    def test_parallel_attempts_execute_physics_once(self):
        entered, resume = Event(), Event()
        original = self.left.step
        def block(action):
            entered.set()
            if not resume.wait(5):
                raise TimeoutError()
            return original(action)
        self.left.step = block
        with ThreadPoolExecutor(2) as pool:
            a = pool.submit(self.run_step, self.left, 5)
            self.assertTrue(entered.wait(3))
            b = pool.submit(self.run_step, self.right, 5)
            resume.set()
            self.assertEqual(a.result()[0], b.result()[0])
            self.assertTrue(b.result()[1]["reused"])
        self.assertEqual(self.left.executions + self.right.executions, 1)

    def test_restore_and_observation_mismatch_abort_without_second_attempt(self):
        self.run_step(self.left, 3)
        for mode in ("receipt", "state", "pixels"):
            w = World()
            if mode == "receipt":
                w.restore = lambda s: {"verified": False}
            elif mode == "state":
                w.restore = lambda s: {"verified": True}
            else:
                w.observe = lambda: {"pixel": [1]}
            with self.assertRaises(ValueError):
                self.run_step(w, 3)
            self.assertEqual(w.executions, 0)

    def test_unsafe_projects_rejected_before_any_motion(self):
        for offer in (None, CapabilityOffer(1), CapabilityOffer(2, World.capabilities.features,
                                                               metadata={"isolated_replay": True})):
            w = World()
            w.capabilities = offer
            with self.assertRaises(CapabilityError):
                self.run_step(w, 3)
            self.assertEqual(w.executions, 0)

    def test_cache_does_not_renew_failure_budget(self):
        self.run_step(self.left, 3)
        sim = SimulatorContinuation(lambda _: World(), Recovery())
        self.addCleanup(sim.close)
        sim.reset(0, {})
        sim.restarts = 1
        self.assertTrue(self.run_step(sim, 3)[1]["reused"])
        self.assertEqual(sim.restarts, 1)
        sim.reset(2, {})
        self.assertEqual(sim.restarts, 0)

    def test_gateway_opt_in_is_per_session_and_calls_remain_visible(self):
        prefix = self.enterContext(TemporaryDirectory())
        gateway = ResourceGateway(Path(prefix))
        self.addCleanup(gateway.close)
        gateway.environments.register("env", World)
        for i in range(3):
            name = f"agent-{i}"
            gateway.open_agent_session("owner", session_id=name)
            sid, _ = gateway.open_environment("env", "owner", seed=0, parent_agent=name)
            world = gateway.environments.adapters[sid]
            if i < 2:
                gateway.environments.share_transitions(sid, self.cache)
            else:
                world.capabilities = deepcopy(world.capabilities)
                world.capabilities.metadata.clear()
                with self.assertRaises(CapabilityError):
                    gateway.environments.share_transitions(sid, self.cache)
            gateway.environments.step(sid, {"delta": 3})
            self.assertEqual(world.executions, 0 if i == 1 else 1)
            step, = [e for e in gateway.trajectory(name)["events"] if e["kind"] == "environment.step"]
            self.assertEqual(bool(step.get("transition")), i < 2)
            gateway.environments.close(sid)
            self.assertNotIn(sid, gateway.environments.transition_caches)
