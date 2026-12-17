"""Protocol and simulator invariants without importing NumPy, LIBERO or MuJoCo."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
import shlex
from tempfile import TemporaryDirectory
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from xml.etree import ElementTree as ET

from recipes.libero.assets import physics_xml
from recipes.libero.dynamics_bench import probe_data, run_case
from examples.blackbox_agent.libero_transfer import BowlTransfer
from recipes.libero.env_adapter import LiberoAdapter, worker_target
from recipes.libero.execution import Execution
from recipes.libero.execution_bench import compare, programs
from recipes.libero.execution_study import job_templates, summarize
from recipes.libero.rendering import RenderPool
from roboareal.backends.continuation import Recovery, SimulatorContinuation
from roboareal.backends.environment import WorkerMetrics
from roboareal.backends.worker import worker_command
from roboareal.capabilities import CapabilityError, CapabilityOffer
from roboareal.resource_plane import ResourceGateway
from roboareal.reuse import PrefixCache
from roboareal.rollout.external import Episode, validate_cache_options
from roboareal.rollout.reset import ResetPlan, ResetPrefetch, prepare_environment
from roboareal.simulation.controls import RESET_VIEW, control_chunk, requested_view, split_controls
from roboareal.simulation.profiling import Latency, StageMeter
from roboareal.states import digest
from roboareal.transitions import TransitionCache, TransitionOptions


class Grid:
    contract = {"fixture": 3}
    capabilities = CapabilityOffer(2, {"snapshot", "restore", "migrate", "controller_state", "rng", "pending_ops"},
                                   metadata=dict(isolated_replay=True, deterministic_transitions=True,
                                                 control_chunks_v1=True, max_controls=8, control_width=1,
                                                 control_bound=10, terminal_restore=True, deterministic_images=True,
                                                 state_projection_v1=True))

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
        return dict(contract=self.contract, physical=dict(position=self.position, step=self.clock,
                                                           terminal=self.done, inside_chunk=self.partial))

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

    def test_midpoint_probe_does_not_require_a_grasp_or_skip_early_termination(self):
        class Probe(Grid):
            def snapshot(self):
                state = super().snapshot()
                state['physical']['gripper_contacts'] = 0
                return state

            def step(self, action):
                return super().step(control_chunk(action))

            def observe_view(self, view):
                return dict(super().observe_view(view), success=self.done)

        with patch("recipes.libero.dynamics_bench.load_demo", return_value=([0], [[1], [1], [8], [3]])):
            data = probe_data(".", "libero_goal/test", 0)
        self.assertEqual(len(data[1]), 2)
        row = run_case(Probe(), 0, data, 2, grasp=False)
        self.assertIn("midpoint", row)
        self.assertNotIn("grasp", row)
        self.assertEqual(row["controls"], 3)
        self.assertTrue(row["success"])
        with self.assertRaisesRegex(ValueError, "gripper contact"):
            run_case(Probe(), 0, data, 2, grasp=True)
        with self.assertRaisesRegex(ValueError, "before its comparison"):
            run_case(Probe(), 9, data, 2, grasp=False)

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
        for bad in ([[1], [1], []], [[1], [2], [3, 4]], [[0]] * 9, [[1], [2], [11]],
                    [[0], [2], [float("nan")]], [[0], [0], [False]], [[], 0], {"x": "y"}):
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
        for i in range(2):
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
            gateway.environments.register("world", lambda: world)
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


class ExecutionTests(unittest.TestCase):
    def test_remote_paths_use_the_existing_ssh_worker_protocol(self):
        for host, root in (("gpu", None), ("gpu", "relative"), ("-F", "/srv/repo"), ("two hosts", "/srv/repo")):
            with self.assertRaises(ValueError):
                worker_target("python", host=host, root=root)
        opts = dict(python="/srv/sim env/bin/python", host="lab-gpu", worker_root="/srv/Robo AReaL", data="data")
        workload = BowlTransfer(SimpleNamespace(output=Path("runs")), opts)
        target = workload.target
        args = worker_command(target.python, target.root, "roboareal.backends.environment", gpu=3, host=target.host)
        self.assertIn("BatchMode=yes", args)
        self.assertEqual(args[-2], "lab-gpu")
        self.assertIn(opts["python"], shlex.split(args[-1]))
        self.assertIn("PYTHONPATH=/srv/Robo AReaL", shlex.split(args[-1]))
        with patch("examples.blackbox_agent.libero_transfer.LiberoAdapter") as launch:
            workload.environment(2, 3)
            self.assertEqual(launch.call_args.kwargs["host"], opts["host"])
            self.assertEqual(launch.call_args.kwargs["root"], opts["worker_root"])

    def test_visual_compilation_keeps_inertial_and_referenced_geometry(self):
        xml = """<mujoco>
          <compiler inertiagrouprange="0 0"/>
          <asset><texture name="t"/><material name="m" texture="t"/>
            <mesh name="shared"/><mesh name="unused"/><mesh name="pinned"/></asset>
          <worldbody>
            <geom name="visual" mesh="unused" group="1" type="mesh" contype="0" conaffinity="0"/>
            <geom name="also_visual" mesh="shared" group="1" type="mesh" contype="0" conaffinity="0"/>
            <geom name="inertia" mesh="shared" group="0" type="mesh" contype="0" conaffinity="0"/>
            <geom name="explicit" mesh="pinned" group="1" type="mesh" contype="0" conaffinity="0"/>
            <geom name="active" mesh="pinned" group="1" type="mesh" contype="1" conaffinity="0"/>
          </worldbody>
          <contact><pair geom1="explicit" geom2="active"/></contact>
        </mujoco>"""
        light = ET.fromstring(physics_xml(xml))
        self.assertEqual([e.get("name") for e in light.iter("mesh")], ["shared", "pinned"])
        self.assertEqual([e.get("type") for e in light.iter("geom")], ["sphere", "sphere", "mesh", "mesh", "mesh"])
        self.assertIsNone(light.find("asset/texture"))
        self.assertIsNone(light.find("asset/material").get("texture"))
        for bad in (xml.replace("0 0", "0 5"), xml.replace("<worldbody>", "<default/><worldbody>")):
            with self.assertRaises(ValueError):
                physics_xml(bad)

    def test_ablation_jobs_hold_policy_and_training_budget_fixed(self):
        jobs = job_templates(profile=True)
        for name, job in jobs.items():
            with self.subTest(name=name):
                self.assertEqual({k: v for k, v in job.items() if k != "options"},
                                 {k: v for k, v in jobs["reference"].items() if k != "options"})
                options = job["options"]
                self.assertTrue(Execution.parse(options["adapter_options"]["execution"]).profile)
                self.assertEqual(Execution.parse(options["adapter_options"]["execution"]).bundle_reads,
                                 name == "bundled")
                self.assertEqual(Execution.parse(options["adapter_options"]["execution"]).native_actuation,
                                 name == "actuation")
                validate_cache_options(options)
                if "transition_cache_bytes" in options:
                    self.assertEqual(options["transition_cache_bytes"], 16 << 20)
                self.assertEqual(options.get("transition_options", {}).get("share_views", False),
                                 name == "projected")
        self.assertNotIn("transition_cache_bytes", jobs["physics"]["options"])
        self.assertNotIn("execution", job_templates()["reference"]["options"]["adapter_options"])
        sample = dict(seconds=3, episodes=3, group_seconds=[3], totals={"executed_controls": 4})
        report = summarize({"reference": [sample], "physics": [dict(sample, seconds=1), sample]})
        self.assertEqual(report["physics"]["throughput_ratio"], 1.5)
        sample["transport"] = dict(calls=2, bundled_reads=3)
        report = summarize({"reference": [sample, sample]})
        self.assertEqual(report["reference"]["transport"], dict(calls=4, bundled_reads=6))

    def test_bad_combinations_fail_closed(self):
        for options in (dict(reset_cache_images=True), dict(reset_cache_bytes=False),
                        dict(transition_options={"images": True}), dict(transition_cache_bytes=-1),
                        dict(transition_cache_bytes=1, transition_options={"images": 1})):
            with self.subTest(options=options), self.assertRaises(ValueError):
                validate_cache_options(options)
        for opts in ({"backend": "wrong"}, {"unknown": False}, {"profile": 1}, {"engine_timers": True},
                     {"direct_controller": True}, {"backend": "lean", "disable_sensors": True},
                     {"backend": "native", "native_actuation": True},
                     {"backend": "lean", "native_actuation": True, "direct_controller": True},
                     {"backend": "lean", "direct_controller": True, "coalesce_forward": True},
                     {"backend": "native_osc", "direct_controller": True}, {"backend": "native", "split_step": True},
                     {"backend": "native", "rigid_pipeline": True}):
            with self.subTest(opts=opts), self.assertRaises(ValueError):
                Execution.parse(opts)
        for opts in (dict(terminal=1), dict(images="no"), dict(segment_controls=True), dict(segment_controls=-1),
                     dict(share_views=True), dict(share_views=1, images=True),
                     dict(extra=2)):
            with self.assertRaises(ValueError):
                TransitionOptions.parse(opts)
        self.assertEqual(Execution(profile=True, lazy_render=True).physics_contract(), {})
        self.assertNotEqual(Execution(backend="lean").physics_contract(), {})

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
        for payload in (dict(counts={}, ns={"x": -1}), dict(ns={"x": 2}, counts={"bad key": True}),
                        dict(counts={}, ns={str(i): 1 for i in range(257)})):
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

    def test_tool_boundaries_and_comparison(self):
        task = dict(actions=["lift", "transfer", "release"], program_lengths=[1, 2])
        self.assertEqual(programs(task, "recorded"), ["lift()", "transfer()\nrelease()"])
        self.assertEqual(programs(task, "pairs"), ["lift()\ntransfer()", "release()"])
        with self.assertRaises(ValueError):
            programs(dict(task, program_lengths=[2]), "recorded")
        row = dict(physical="a", observations="b", controls=1, success=True, commands=1, decisions=2)
        a = dict(workload="h", contract={}, episodes=1, rows=[row], episodes_s=1)
        b = dict(a, rows=[dict(row, physical="c")], episodes_s=2)
        self.assertEqual(compare(b, a)["mismatches"]["physical"], [0])
        self.assertFalse(compare(b, a)["exact"])
        with self.assertRaises(ValueError):
            compare(b, dict(a, workload="other"))


class RenderTests(unittest.TestCase):
    def test_decision_render_validation_and_owner_copy(self):
        w = object.__new__(LiberoAdapter)
        w.execution, w._images = Execution(cache_render=True), None
        w.contract = {"scene": 1}
        w.snapshot = lambda: {"contract": w.contract, "physical": 3}
        obs = dict(step=3)
        results = []
        def render(state, key):
            self.assertEqual(key, digest(w.contract))
            results.append(state)
            return dict(digest=digest(state), observation=dict(obs, images={"cam": "frame"}))
        w.renderer = render
        self.assertEqual(w._complete(obs, "state"), obs)
        self.assertFalse(results)
        w._complete(obs, "full")["images"]["cam"] = None
        self.assertEqual(w._complete(obs, "full")["images"]["cam"], "frame")
        self.assertEqual(len(results), 1)
        w._images = None
        with self.assertRaisesRegex(ValueError, "different"):
            w._complete({"step": 4}, "full")
        w.contract["cameras"] = ["cam", "wrist"]
        with self.assertRaisesRegex(ValueError, "different"):
            w._complete(obs, "full")

    def test_service_transport_retry_singleflight_and_digest_rejection(self):
        tmp = Path(self.enterContext(TemporaryDirectory()))
        owner = ResourceGateway(tmp)
        self.addCleanup(owner.close)
        owner.attach_scheduler(dict(render=1))
        calls, closed = [], []
        states = [{"i": i} for i in range(2)]
        entered, proceed = threading.Event(), threading.Event()
        class Renderer:
            def __init__(self, **kwargs):
                self.id = len(calls)

            def render_batch(self, batch):
                calls.append(batch)
                if self.id == 0:
                    raise EOFError()
                entered.set()
                if not proceed.wait(5):
                    raise TimeoutError()
                return [dict(digest=digest(s) if not s["i"] else "wrong", observation={}) for s in batch]

            def close(self):
                closed.append(self.id)
        with patch("recipes.libero.rendering.LiberoAdapter", Renderer):
            pool = RenderPool(owner, {"cache_bytes": 4096}, python="", task="", size=64, execution=Execution(),
                              output=tmp, devices=[0], metrics=None)
            with ThreadPoolExecutor(2) as workers:
                a = workers.submit(pool, states[0], key="a")
                self.assertTrue(entered.wait(5))
                b = workers.submit(pool, states[0], key="a")
                proceed.set()
                self.assertEqual(a.result(), b.result())
            self.assertEqual(len(calls), 2)
            self.assertEqual(closed, [0])
            with self.assertRaisesRegex(ValueError, "mixed up"):
                pool(states[1], key="a")
            self.assertEqual(len(calls), 3)
            self.assertEqual(closed, [0, 1])

    def test_camera_outage_is_not_an_ambiguous_physics_step(self):
        w = object.__new__(LiberoAdapter)
        w.execution, w._images = Execution(), None
        w.contract = {"scene": 1}
        w.snapshot = lambda: {"physical": 2}
        def offline(state, key):
            raise ConnectionError("renderer disconnected")
        w.renderer = offline
        with self.assertRaisesRegex(RuntimeError, "Camera service"):
            w._complete({"step": 3}, "full")


if __name__ == "__main__":
    unittest.main()
