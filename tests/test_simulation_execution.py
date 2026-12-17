"""Control boundaries, physical reuse, continuation recovery and timing."""

import json
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from roboareal.backends.continuation import Recovery, SimulatorContinuation
from roboareal.backends.environment import WorkerMetrics
from roboareal.capabilities import CapabilityError, CapabilityOffer
from roboareal.resource_plane import ResourceGateway
from roboareal.reuse import PrefixCache
from roboareal.rollout.external import Episode, ExternalRollouts
from roboareal.rollout.reset import ResetPlan, ResetPrefetch, prepare_environment
from roboareal.simulation.controls import (
    RESET_VIEW,
    control_chunk,
    requested_view,
    split_controls,
)
from roboareal.simulation.profiling import Latency, StageMeter
from roboareal.states import digest
from roboareal.transitions import TransitionCache


class Grid:
    contract = {"fixture": 3}
    capabilities = CapabilityOffer(
        2,
        {"snapshot", "restore", "migrate", "controller_state", "rng", "pending_ops"},
        metadata=dict(
            isolated_replay=True,
            deterministic_transitions=True,
            control_chunks_v1=True,
            max_controls=8,
            control_width=1,
            control_bound=10,
            terminal_restore=True,
            deterministic_images=True,
            state_projection_v1=True,
        ),
    )

    def __init__(self):
        self.moves = self.installs = self.frames = 0
        self.position = self.clock = 0
        self.partial = self.done = self.closed = False

    def reset(self, seed, options=None):
        self.position = seed
        self.clock = 0
        self.partial = self.done = False
        return self.observe_view((options or {}).get(RESET_VIEW, "full"))

    def snapshot(self):
        return dict(
            contract=self.contract,
            physical=dict(
                position=self.position, step=self.clock, terminal=self.done, inside_chunk=self.partial
            ),
        )

    def _load(self, state, terminal):
        self.installs += 1
        s = state["physical"]
        if s["terminal"] is not terminal:
            raise ValueError("Wrong endpoint")
        self.position, self.clock, self.done = s["position"], s["step"], terminal
        self.partial = s["inside_chunk"]
        return {"verified": True, "digest": digest(state)}

    def restore(self, state):
        return self._load(state, False)

    def restore_terminal(self, state):
        return self._load(state, True)

    def observe(self):
        return self.observe_view("full")

    def observe_view(self, view):
        if view != "progress" and self.partial:
            raise ValueError("Interior state")
        result = dict(terminated=self.done, step=self.clock, reward=int(self.done))
        if view != "progress":
            result["x"] = self.position
        if view == "full":
            self.frames += 1
            result["images"] = {"camera": [self.position]}
        return result

    def step(self, action):
        if self.done or self.closed:
            raise ValueError("Closed")
        view = requested_view(action)
        for row in action["controls"]:
            self.position += row[0]
            self.clock += 1
            self.moves += 1
            self.done = self.position >= 10
            if self.done:
                view = "full"
                break
        self.partial = view == "progress"
        return self.observe_view(view)

    def close(self):
        self.closed = True


def command(*deltas, view="full"):
    return control_chunk([[v] for v in deltas], view=view)


class ControlTests(unittest.TestCase):
    def setUp(self):
        self.cache = TransitionCache(1 << 16, options=dict(segment_controls=2, images=True, terminal=True))

    def test_late_camera_requests_share_one_render_without_redoing_physics(self):
        cache = TransitionCache(1 << 16, options=dict(images=True, share_views=True))
        first = Grid()
        state, origin = cache.step(first, command(2, 3, view="state"))
        self.assertNotIn("images", state)
        self.assertEqual(first.frames, 0)
        peers = [Grid() for _ in range(6)]
        barrier = threading.Barrier(len(peers))

        def read(world):
            barrier.wait(timeout=5)
            return cache.step(world, [[2], [3]])

        with ThreadPoolExecutor(max_workers=len(peers)) as pool:
            results = list(pool.map(read, peers))
        for obs, receipt in results:
            self.assertEqual(obs, dict(state, images={"camera": [5]}))
            self.assertEqual(receipt["cross_view_hits"], 1)
            self.assertEqual(receipt["key"], origin["key"])
            self.assertEqual(receipt["reused_controls"], 2)
        self.assertEqual(sum(world.moves for world in peers), 0)
        self.assertEqual(sum(world.frames for world in peers), 1)
        self.assertEqual(sum(r["images_reused"] for _, r in results), 5)
        self.assertEqual(sum(r["camera_fills"] for _, r in results), 1)
        self.assertEqual(cache.entries.stats()["misses"], 2)
        results[0][0]["images"]["camera"].clear()
        self.assertEqual(cache.step(Grid(), command(2, 3))[0]["images"]["camera"], [5])

    def test_visible_to_hidden_shares_the_checkpoint_but_keeps_terminal_cameras(self):
        cache = TransitionCache(1 << 16, options=dict(images=True, share_views=True, terminal=True))
        full, _ = cache.step(Grid(), command(2))
        hidden = Grid()
        state, receipt = cache.step(hidden, command(2, view="state"))
        self.assertEqual(state, {k: v for k, v in full.items() if k != "images"})
        self.assertTrue(receipt["reused"])
        self.assertFalse(receipt["images_reused"])
        self.assertEqual((hidden.moves, hidden.frames), (0, 0))
        final, _ = cache.step(Grid(), command(10))
        repeated, receipt = cache.step(Grid(), command(10, view="state"))
        self.assertEqual(final, repeated)
        self.assertIn("images", repeated)
        self.assertTrue(receipt["terminal"] and receipt["images_reused"])
        inside = Grid()
        _, receipt = cache.step(inside, command(2, view="progress"))
        self.assertFalse(receipt["reused"])
        self.assertTrue(inside.partial)

    def test_late_render_checks_state_and_never_publishes_failed_images(self):
        cache = TransitionCache(1 << 16, options=dict(images=True, share_views=True))
        cache.step(Grid(), command(3, view="state"))
        before = cache.entries.stats()["bytes"]
        peer = Grid()
        peer.observe = lambda: dict(peer.observe_view("full"), x=-1)
        with self.assertRaisesRegex(ValueError, "diverged"):
            cache.step(peer, command(3))
        self.assertEqual(cache.entries.stats()["bytes"], before)
        obs, receipt = cache.step(Grid(), command(3))
        self.assertEqual(obs["x"], 3)
        self.assertEqual(receipt["camera_fills"], 1)
        meta = dict(peer.capabilities.metadata)
        del meta["state_projection_v1"]
        peer.capabilities = replace(peer.capabilities, metadata=meta)
        with self.assertRaisesRegex(CapabilityError, "state_projection_v1"):
            cache.step(peer, command(3))

    def test_common_prefix_diverging_suffix_and_exact_hits(self):
        first, second, exact = Grid(), Grid(), Grid()
        a = command(1, 2, 1, 2, 1)
        result, _ = self.cache.step(first, a)
        result["images"]["camera"].clear()
        outcome, receipt = self.cache.step(second, command(1, 2, 1, 2, -3))
        self.assertEqual(outcome["x"], 3)
        self.assertEqual(receipt["reused_segments"], 2)
        self.assertEqual(receipt["reused_controls"], 4)
        self.assertEqual(receipt["controls"], 5)
        self.assertFalse(receipt["reused"])
        self.assertEqual((second.moves, second.frames), (1, 1))
        repeated, receipt = self.cache.step(exact, a)
        self.assertEqual(repeated["images"]["camera"], [7])
        self.assertTrue(receipt["images_reused"])
        self.assertEqual((exact.installs, exact.moves, exact.frames), (1, 0, 0))

    def test_terminal_inside_segment_seals_without_later_actions(self):
        sim = SimulatorContinuation(lambda _: Grid(), Recovery())
        self.addCleanup(sim.close)
        sim.reset(0)
        sim.restarts = 1
        first, receipt = self.cache.step(Grid(), command(6, 4, -10, -9, view="state"))
        self.assertEqual(receipt["controls"], 2)
        self.assertIn("images", first)
        replay, receipt = self.cache.step(sim, command(6, 4, 2))
        self.assertEqual(replay, first)
        self.assertTrue(receipt["terminal"])
        self.assertEqual(receipt["reused_controls"], 2)
        self.assertEqual(sim.worker.moves, 0)
        self.assertEqual(sim.restarts, 1)
        with self.assertRaises(ValueError):
            sim.step(command(-2))
        sim.reset(0)
        self.assertFalse(sim.step(command(1))["terminated"])

    def test_projection_recovery_preserves_interior_boundary(self):
        slot = SimulatorContinuation(lambda _: Grid(), Recovery(interval=4))
        self.addCleanup(slot.close)
        self.assertNotIn("images", slot.reset(0, {RESET_VIEW: "state"}))
        slot.step(command(1, view="state"))
        slot.step(command(2, view="progress"))
        previous = slot.worker

        def lose(action):
            Grid.step(previous, action)
            raise EOFError()

        previous.step = lose
        result = slot.step(command(1))
        self.assertEqual(result["x"], 4)
        self.assertEqual(slot.worker.frames, 1)
        self.assertTrue(previous.closed)
        self.assertEqual(slot.restarts, 1)

    def test_recovery_rechecks_final_visible_image_after_state_prefix(self):
        slot = SimulatorContinuation(lambda _: Grid(), Recovery())
        self.addCleanup(slot.close)
        slot.reset(0, {RESET_VIEW: "state"})
        slot.observe()

        def changed_view(generation):
            world = Grid()
            world.observe = lambda: {"images": {"camera": [-1]}}
            return world

        slot.factory = changed_view
        with patch.object(slot.worker, "step", side_effect=EOFError()):
            with self.assertRaisesRegex(ValueError, "Observation changed"):
                slot.step(command(2))

    def test_partial_bad_input_never_advances_and_capabilities_are_explicit(self):
        for bad in (
            [[1], [1], []],
            [[1], [2], [3, 4]],
            [[0]] * 9,
            [[1], [2], [11]],
            [[0], [2], [float("nan")]],
            [[0], [0], [False]],
            [[], 0],
            {"x": "y"},
        ):
            world = Grid()
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.cache.step(world, bad)
            self.assertEqual(world.moves, 0)
        for feature in ("control_chunks_v1", "terminal_restore", "deterministic_images", "control_bound"):
            world = Grid()
            meta = dict(world.capabilities.metadata)
            del meta[feature]
            world.capabilities = replace(world.capabilities, metadata=meta)
            with self.assertRaises(CapabilityError):
                self.cache.step(world, [[1]])
            self.assertEqual(world.moves, 0)

    def test_segmentation_of_one_row_and_byte_eviction(self):
        self.assertEqual(self.cache.step(Grid(), [2])[0]["x"], 2)
        self.assertTrue(self.cache.step(Grid(), [[2]])[1]["reused"])
        tiny = TransitionCache(1, options=dict(segment_controls=1, images=True))
        for _ in range(2):
            result, receipt = tiny.step(Grid(), command(1, 1, 1, view="state"))
            self.assertFalse(receipt["reused"])
            self.assertNotIn("images", result)
            self.assertLessEqual(tiny.entries.stats()["bytes"], 1)

    def test_cache_cannot_mask_wrong_proprioception(self):
        self.cache.step(Grid(), command(2))
        peer = Grid()
        peer.observe_view = lambda view: {"step": 1, "x": 7, "reward": 0, "terminated": False}
        with self.assertRaisesRegex(ValueError, "diverged"):
            self.cache.step(peer, command(2))
        self.assertEqual(peer.moves, 0)

    def test_prefetched_reset_images_still_verify_the_physical_state(self):
        cache = PrefixCache(8192)
        plan = ResetPlan("grid", 1, {RESET_VIEW: "state"}, (command(1, view="state"),))
        preview = ResetPrefetch(Grid, cache, images=True)
        preview.submit(lambda: plan)
        self.assertEqual(preview.close()["miss"], 1)
        for index in range(3):
            root = Path(self.enterContext(TemporaryDirectory()))
            gateway = ResourceGateway(root)
            self.addCleanup(gateway.close)
            world = Grid()
            gateway.open_agent_session("agent", session_id="owner")
            gateway.environments.register("world", lambda world=world: world)
            sid, _ = gateway.open_environment("world", "agent", parent_agent="owner")
            ep = Episode(root, "owner", {}, gateway, sid)
            if index == 2:
                world.snapshot = lambda: {"physical": {"corrupt": True}}
                with self.assertRaisesRegex(ValueError, "checkpoint changed"):
                    prepare_environment(ep, plan, cache, timeout=1, images=True)
                continue
            record = prepare_environment(ep, plan, cache, timeout=1, images=True)
            self.assertTrue(record["images_reused"])
            self.assertEqual((world.moves, world.frames, world.installs), (0, 0, 1))
            self.assertEqual(ep.observation["images"]["camera"], [2])
            ep.observation["images"]["camera"].clear()

    def test_view_is_part_of_the_transition_key(self):
        self.cache.step(Grid(), command(2))
        out, result = self.cache.step(Grid(), command(2, view="state"))
        self.assertNotIn("images", out)
        self.assertFalse(result["reused"])
        for stride in (0, False, -1, 1.5):
            with self.assertRaises(ValueError):
                list(split_controls(command(1), stride))
        with self.assertRaises(ValueError):
            requested_view(dict(command(1), unknown=True))


class GridAdapter:
    def __init__(self, args, options):
        self.worker_metrics = WorkerMetrics()

    def environment(self, slot, gpu):
        return Grid()

    def reset_plan(self, task):
        return ResetPlan("test", task["seed"], options={RESET_VIEW: "state"})


class ManagedSimulationTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        options = dict(
            adapter=f"{__name__}:GridAdapter",
            reset_cache_bytes=1 << 16,
            reset_cache_images=True,
            transition_cache_bytes=1 << 16,
            transition_options=dict(images=True, terminal=True),
            simulator_recovery=dict(interval=2),
        )
        args = SimpleNamespace(render_gpus=[0], output=self.root, backend_options=options, episode_timeout=2)
        self.backend = ExternalRollouts(args, None, self.root)

    def test_two_independent_sessions_can_share_a_terminal_transition(self):
        backend = self.backend
        try:
            backend.slots.request(2, more=False)
            for index in range(2):
                with backend.slots.lease() as slot, ExitStack() as stack:
                    folder = self.root / str(index)
                    gateway = ResourceGateway(folder)
                    stack.callback(gateway.close)
                    gateway.share_scheduler(backend.resources)
                    gateway.open_agent_session("external", session_id="agent")
                    episode = Episode(folder, "agent", dict(seed=9), gateway)
                    backend._attach_environment(episode, slot.env, stack)
                    self.assertEqual(episode.observation["images"], {"camera": [9]})
                    self.assertTrue(episode.step(command(1))["terminated"])
                    self.assertEqual(slot.env.worker.moves, 1)
                    self.assertFalse(slot.env.live)
                    if index:
                        self.assertTrue(episode.metrics["reset"]["images_reused"])
        finally:
            backend.close()
        profile = json.loads((self.root / "resource-profile.json").read_bytes())
        self.assertEqual(profile["reset_cache"]["hits"], 1)
        self.assertEqual(profile["transition_cache"]["hits"], 1)

    def test_a_prefetch_shutdown_error_still_releases_the_lease_pool_and_services(self):
        backend = self.backend
        backend.slots.request(1, more=False)
        with backend.slots.lease() as slot:
            world = slot.env.worker
        released = []
        backend.resources.on_close(lambda: released.append(world.closed))

        def fail():
            raise RuntimeError("prefetch shutdown failed")

        backend.prefetch = SimpleNamespace(close=fail)
        with self.assertRaisesRegex(RuntimeError, "prefetch shutdown failed"):
            backend.close()
        self.assertEqual(released, [True])


class ProfilingTests(unittest.TestCase):
    def test_bounded_metrics_transactions(self):
        meter = StageMeter()
        self.assertEqual(meter.call("step", int, "22"), 22)
        self.assertIsNone(meter.drain())
        meter = StageMeter(True)
        with self.assertRaises(ValueError):
            meter.call("step", int, "bad")
        with meter.span("render"):
            meter.count("frames", 2)
        metrics = WorkerMetrics()
        metrics.record_simulation("step", meter.drain())
        self.assertIsNone(meter.drain())
        record = metrics.simulation_profile()
        self.assertEqual(record["step"]["counts"], dict(step_calls=1, render_calls=1, frames=2))
        for payload in (
            dict(counts={}, ns={"x": -1}),
            dict(ns={"x": 2}, counts={"bad key": True}),
            dict(counts={}, ns={str(i): 1 for i in range(257)}),
        ):
            with self.assertRaises(ValueError):
                metrics.record_simulation("step", payload)
            self.assertEqual(metrics.simulation_profile(), record)
        metrics.clear()
        self.assertEqual(metrics.simulation_profile(), {})
        timings = Latency()
        for i in range(1, 101):
            timings.record(i)
        report = timings.report()
        for n in (50, 95, 99):
            self.assertTrue(n <= report[f"p{n}_ns"] <= n * 1.063)
        self.assertEqual(report["total_ns"], 5050)
