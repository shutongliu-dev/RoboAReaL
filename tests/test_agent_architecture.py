import asyncio
import importlib.util
import json
import threading
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen

from roboareal.backends.publication import binding_path, make_binding, store_json
from roboareal.capabilities import CapabilityLevel, CapabilityOffer, negotiate_capabilities
from roboareal.inference.router import ReplicaPool, StalePolicyError
from roboareal.physical_state import PhysicalStateVirtualizer, StateBundle
from roboareal.resource_http import serve_gateway
from roboareal.resource_plane import ResourceGateway
from roboareal.scheduling import BackpressureError, DynamicBatcher, PhysicalAwareScheduler
from roboareal.sessions import SessionError, SessionManager
from roboareal.states import StateStore


class GatewayCleanupTests(unittest.TestCase):
    def test_close_releases_siblings_scheduler_and_anonymous_state_on_failure(self):
        gateway = ResourceGateway()
        scratch = Path(gateway._scratch.name)
        self.addCleanup(gateway.close)
        with self.assertRaises(ValueError):
            gateway.attach_scheduler({"env": 0})
        self.assertIsNone(gateway._scheduler_thread)
        gateway.attach_scheduler({"env": 2})
        thread = gateway._scheduler_thread
        closed = []

        class Environment:
            def close(self):
                closed.append(self)
                if len(closed) == 1:
                    raise OSError("broken simulator")

        gateway.environments.register("local", Environment)
        for _ in range(2):
            gateway.open_environment("local", "test")
        self.assertTrue(scratch.exists())
        with self.assertRaisesRegex(OSError, "broken simulator"):
            gateway.close()
        self.assertFalse(thread.is_alive())
        self.assertEqual(len(closed), 2)
        self.assertFalse(scratch.exists())

    def test_failed_environment_negotiation_returns_owned_worker(self):
        gateway = ResourceGateway()
        self.addCleanup(gateway.close)
        closed = []

        class BadOffer:
            def capabilities(self):
                raise RuntimeError("invalid capabilities")

            def close(self):
                closed.append(self)

        for borrowed in (False, True):
            name = str(borrowed)
            gateway.environments.register(name, BadOffer, borrowed=borrowed)
            with self.assertRaisesRegex(RuntimeError, "invalid capabilities"):
                gateway.open_environment(name, "test")
            self.assertEqual(gateway.environments.adapters, {})
        self.assertEqual(len(closed), 1)


class CapabilityTests(unittest.TestCase):
    def test_manifest_levels_are_not_truncated_or_coerced_from_flags(self):
        for value in (True, False, 2.5, "unknown"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                CapabilityOffer.from_dict({"level": value})
        self.assertEqual(CapabilityOffer.resolve(lambda: {"level": "2"}), CapabilityOffer(2))

    def test_level2_requires_every_recoverable_layer(self):
        env = CapabilityOffer(
            level=2,
            features=frozenset(
                {
                    "snapshot",
                    "restore",
                    "fork",
                    "migrate",
                    "tool_state",
                    "controller_state",
                    "rng",
                    "pending_ops",
                }
            ),
        )
        agent = CapabilityOffer(level=2, features=frozenset({"agent_context"}))
        result = negotiate_capabilities(agent, env, {}, requested_level=2)
        self.assertEqual(result.level, 2)
        self.assertTrue(result.supports("fork"))
        self.assertTrue(result.supports("migration"))
        # A simulator snapshot alone is not an agent checkpoint.
        opaque_agent = CapabilityOffer(level=2)
        downgraded = negotiate_capabilities(opaque_agent, env, {}, requested_level=2)
        self.assertEqual(downgraded.level, 1)
        self.assertIn("agent context is not serializable", downgraded.reasons)
        self.assertFalse(downgraded.supports("fork"))
        # A stateful tool without tool_state also blocks Level 2.
        tool = CapabilityOffer(level=2, features=frozenset())
        blocked = negotiate_capabilities(
            agent, env, {"vla": tool}, requested_level=2, stateful_tools=("vla",)
        )
        self.assertEqual(blocked.level, 1)

    def test_opaque_level0_is_episode_parallel_only(self):
        result = negotiate_capabilities(CapabilityOffer(), CapabilityOffer(), {}, requested_level=0)
        self.assertEqual(result.level, 0)
        self.assertEqual(result.optimizations, ("episode-parallelism",))
        manifest = CapabilityOffer.from_dict({"level": "resource_observable"})
        self.assertEqual(manifest.level, CapabilityLevel.RESOURCE_OBSERVABLE)


class StateBundleTests(unittest.TestCase):
    def test_save_uses_store_key_without_reading_the_snapshot_back(self):
        from roboareal.states import digest

        with TemporaryDirectory() as tmp:
            for mode in (False, True, "pages"):
                store = StateStore(Path(tmp) / str(mode), dedup=mode, cache_bytes=0)
                bundle = StateBundle("s", "env", {"camera": "image" * 1000})
                handle = PhysicalStateVirtualizer(store).save(bundle)
                self.assertEqual(store.misses, 0)
                frame = store.load(handle.key)
                self.assertEqual(handle.digest, digest(frame))
                self.assertEqual(
                    frame,
                    {
                        "schema": 1,
                        "node": "s",
                        "contract": "env",
                        "physical": bundle.environment,
                        "tools": {},
                        "context": None,
                        "rng": {},
                        "parent": None,
                        "metadata": {},
                        "observations": [],
                        "pending_ops": [],
                    },
                )

    def test_save_load_fork_and_migrate_complete_bundle(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = StateStore(root / "a")
            virt = PhysicalStateVirtualizer(store)
            bundle = StateBundle(
                session_id="ag-1",
                contract={"env": "fake", "version": 1},
                environment={"value": 7},
                agent_context={"messages": ["m1"]},
                tool_state={"pending": [], "cursor": 2},
                controller_state={"turn": 1},
                rng={"seed": 9},
                observations=[{"image": "hash"}],
                policy_revision=3,
                trajectory_ref="trace.jsonl",
            )
            handle = virt.save(bundle, complete=True)
            loaded = virt.load(handle.key)
            self.assertEqual(loaded.environment, {"value": 7})
            self.assertEqual(loaded.agent_context, {"messages": ["m1"]})
            child_handle = virt.fork(handle.key, "ag-2", rng={"seed": 10}, complete=True)
            child = virt.load(child_handle.key)
            self.assertEqual(child.rng, {"seed": 10})
            self.assertEqual(child.parent, handle.key)
            self.assertEqual(virt.load(handle.key).rng, {"seed": 9})
            payload = virt.migrate_export(handle.key)
            target = PhysicalStateVirtualizer(StateStore(root / "b"))
            target.migrate_ingest(handle.key, payload)
            self.assertEqual(target.load(handle.key).controller_state, {"turn": 1})

    def test_complete_restore_rejects_missing_agent_layers(self):
        with TemporaryDirectory() as tmp:
            virt = PhysicalStateVirtualizer(StateStore(Path(tmp) / "a"))
            partial = StateBundle(session_id="ag", contract={"env": "fake"}, environment={"value": 1})
            with self.assertRaises(ValueError):
                virt.save(partial, complete=True)
            handle = virt.save(partial)
            self.assertIsNotNone(handle.key)


class SessionTests(unittest.TestCase):
    def test_ownership_lineage_persistence_and_recovery(self):
        with TemporaryDirectory() as tmp:
            manager = SessionManager(Path(tmp) / "sessions")
            manager.create(
                "agent", "alice", session_id="ag-1", policy={"weight_sha256": "a" * 64, "revision": 1}
            )
            env = manager.create("environment", "alice", parent="ag-1")
            manager.bind_state("ag-1", "state-key")
            self.assertEqual(
                [s.session_id for s in manager.lineage(env.session_id)], ["ag-1", env.session_id]
            )
            with self.assertRaises(SessionError):
                manager.close("ag-1")
            manager.close(env.session_id)
            manager.close("ag-1")
            reloaded = SessionManager(Path(tmp) / "sessions")
            self.assertTrue(reloaded.recovered)
            self.assertEqual(reloaded.get("ag-1").status, "closed")
            reloaded.create("agent", "bob", session_id="ag-2")
            reloaded.update("ag-2", heartbeat_ns=1)
            self.assertEqual(reloaded.recover_stale(timeout_s=0.001), ["ag-2"])
            self.assertEqual(reloaded.get("ag-2").status, "recovering")


class FakeEnv:
    contract = {"env": "fake", "version": 1}
    capabilities = CapabilityOffer(
        level=2,
        features=frozenset(
            {"snapshot", "restore", "fork", "migrate", "tool_state", "controller_state", "rng", "pending_ops"}
        ),
    )

    def __init__(self):
        self.value = 0
        self.closed = False

    def reset(self, seed, options=None):
        self.value = int(seed) + int((options or {}).get("offset", 0))
        return {"value": self.value, "terminated": False}

    def observe(self):
        return {"value": self.value, "terminated": False}

    def step(self, action):
        self.value += int(action.get("delta", 1))
        return {"value": self.value, "terminated": False, "reward": 0.0}

    def snapshot(self):
        return {"value": self.value}

    def restore(self, state):
        self.value = state["value"]
        return {"max_abs": 0}

    def close(self):
        self.closed = True


class ResourceGatewayTests(unittest.TestCase):
    def _gateway(self, root):
        gw = ResourceGateway(root)
        gw.environments.register("fake", FakeEnv)
        gw.tools.register_local(
            "echo", lambda args, context: {"echo": args["x"]}, kind="motion", resources={"motion": 1}
        )
        return gw

    def test_inflight_robot_command_blocks_snapshot_even_after_a_client_timeout(self):
        with TemporaryDirectory() as tmp:
            gw = self._gateway(Path(tmp))
            gw.open_agent_session("alice", session_id="job")
            gw.open_environment("fake", "alice", seed=5, parent_agent="job")
            entered, release = threading.Event(), threading.Event()

            def slow(args, context):
                entered.set()
                self.assertTrue(release.wait(5))

            gw.attach_scheduler({"motion": 1})
            gw.tools.register_local("slow", slow, kind="motion")
            try:
                with self.assertRaises(TimeoutError):
                    gw.call_tool("slow", {}, session_id="job", timeout=0.05)
                self.assertTrue(entered.wait(2))
                for run in (gw.snapshot, gw.finalize_session):
                    with self.assertRaisesRegex(SessionError, "pending operations"):
                        run("job")
                release.set()
                gw.sessions.drain(2)
                self.assertIsNotNone(gw.snapshot("job").key)
                with self.assertRaisesRegex(ValueError, "pending operations"):
                    gw.snapshot("job", pending_ops=["remote-planner"])
            finally:
                release.set()
                gw.close()

    def test_recursive_fork_restores_tool_history_and_does_not_duplicate_prefix_rewards(self):
        with TemporaryDirectory() as tmp:
            gw = self._gateway(Path(tmp))
            policy = {"revision": 2, "weight_sha256": "a" * 64}
            gw.open_agent_session("alice", session_id="root", policy=policy)
            env, _ = gw.open_environment("fake", "alice", seed=3, parent_agent="root")
            tools = {"root": 1}
            gw.tools.register_local(
                "cursor",
                lambda args, context: None,
                snapshot_state=tools.__getitem__,
                restore_state=tools.__setitem__,
            )
            gw.reward("root", 0.5)
            args = dict(
                agent_context={"memory": [2]},
                controller_state={"step": 3},
                tool_state={"pending": []},
                observations=["rgb"],
                rng={"seed": 3},
                complete=True,
            )
            k = gw.snapshot("root", **args).key
            tools["root"] = 9
            gw.reward("root", 4)
            gw.environments.step(env, {"delta": 7})
            gw.restore("root", k)
            self.assertEqual(tools["root"], 1)
            self.assertEqual(gw.environments.observe(env)["value"], 3)
            c, obs = gw.fork("root", "new", rng={"seed": 10}, complete=True)
            self.assertEqual(obs["value"], 3)
            saved = gw.virtualizer.load(c.state_key)
            self.assertEqual((saved.parent, saved.observations, saved.rng), (k, ["rgb"], {"seed": 10}))
            self.assertEqual(gw.trajectory("new")["rewards"], [])
            with self.assertRaisesRegex(ValueError, "another session"):
                gw.restore("new", k)
            old = c.state_key
            tools["new"] = 3
            gw.snapshot("new", **args)
            grandchild, _ = gw.fork("new", "leaf", complete=True)
            self.assertEqual(tools, {"root": 1, "new": 3, "leaf": 3})
            self.assertEqual(gw.virtualizer.load(c.state_key).parent, old)
            self.assertEqual(gw.virtualizer.load(grandchild.state_key).parent, c.state_key)
            self.assertEqual(gw.finalize_session("root")["reward"], 0.5)
            self.assertEqual(gw.environments.adapters, {})
            gw.close()

    def test_migration_requires_same_owner_policy_and_environment_profile(self):
        with TemporaryDirectory() as tmp:
            source = self._gateway(Path(tmp) / "a")
            policy = {"revision": 9, "weight_sha256": "a" * 64}
            source.open_agent_session("owner", session_id="sid", policy=policy)
            source.open_environment("fake", "owner", seed=12, parent_agent="sid")
            key = source.snapshot(
                "sid",
                agent_context=[1],
                controller_state={"step": 1},
                rng={"seed": 12},
                tool_state={"pending": []},
                complete=True,
            ).key
            transfer = source.virtualizer.migrate_export(key)
            for attempt, (user, weight) in enumerate([("another", "a"), ("owner", "b"), ("owner", "a")]):
                other = ResourceGateway(Path(tmp) / f"b-{attempt}")
                other.environments.register("unrelated", lambda: self.fail("wrong profile"))
                other.environments.register("fake", FakeEnv)
                other.virtualizer.migrate_ingest(key, transfer)
                other.open_agent_session(
                    user, session_id="sid", policy=dict(policy, weight_sha256=weight * 64)
                )
                if attempt != 2:
                    with self.assertRaisesRegex(ValueError, "owner|behavior policy"):
                        other.restore("sid", key)
                    self.assertFalse(other.environments.adapters)
                else:
                    self.assertEqual(other.restore("sid", key).environment, {"value": 12})
                    with self.assertRaisesRegex(SessionError, "switch"):
                        other.sessions.bind_policy("sid", dict(policy, revision=10))
                    other.virtualizer.store.quarantine(key, "invalid solver state")
                    with self.assertRaisesRegex(ValueError, "quarantined"):
                        other.fork("sid", "second")
                other.close()
            source.close()

    def test_unknown_tool_state_is_not_checkpointable(self):
        with TemporaryDirectory() as tmp:
            gw = self._gateway(Path(tmp))
            gw.open_agent_session("owner", session_id="ag")
            env, _ = gw.open_environment("fake", "owner", seed=1, parent_agent="ag")
            gw.tools.register_local("plan", lambda args, context: None, stateful=True)
            agent = CapabilityOffer(2, frozenset({"agent_context"}))
            self.assertEqual(gw.negotiate(agent, environment_session=env).level, 1)
            with self.assertRaisesRegex(ValueError, "no checkpoint callbacks"):
                gw.snapshot("ag", complete=True)
            with self.assertRaisesRegex(ValueError, "finite"):
                gw.reward("ag", float("nan"))
            gw.close()

    def test_proxy_lifecycle_tool_reward_snapshot_restore_fork(self):
        with TemporaryDirectory() as tmp:
            gw = self._gateway(Path(tmp))
            agent = gw.open_agent_session("alice", session_id="ag-1")
            env_id, obs = gw.open_environment("fake", "alice", seed=7, parent_agent=agent.session_id)
            self.assertEqual(obs["value"], 7)
            self.assertEqual(gw.sessions.get("ag-1").metadata["environment_session"], env_id)
            self.assertEqual(gw.call_tool("echo", {"x": 5}, session_id="ag-1"), {"echo": 5})
            self.assertEqual(gw.environments.step(env_id, {"delta": 3})["value"], 10)
            self.assertEqual(gw.reward("ag-1", 1.0, breakdown={"task": 1.0})["value"], 1.0)
            ctx = {"messages": ["m"]}
            handle = gw.snapshot(
                "ag-1",
                agent_context=ctx,
                controller_state={"turn": 2},
                rng={"seed": 4},
                tool_state={"pending": []},
                complete=True,
            )
            gw.environments.step(env_id, {"delta": 5})
            bundle = gw.restore("ag-1", handle.key, require_complete=True)
            self.assertEqual(bundle.environment, {"value": 10})
            self.assertEqual(gw.environments.observe(env_id)["value"], 10)
            child, observation = gw.fork("ag-1", "ag-2", complete=True)
            self.assertEqual(observation["value"], 10)
            self.assertEqual(gw.sessions.get("ag-2").parent, "ag-1")
            events = gw.trajectory("ag-1")["events"]
            kinds = {e["kind"] for e in events}
            self.assertTrue({"environment.step", "tool.call", "reward", "state.snapshot"} <= kinds)
            outcome = gw.finalize_session("ag-1")
            self.assertEqual(outcome["reward"], 1.0)
            self.assertEqual(gw.sessions.get("ag-1").status, "closed")

    def test_http_gateway_and_mcp_jsonrpc(self):
        from urllib.error import HTTPError

        with TemporaryDirectory() as tmp:
            gw = self._gateway(Path(tmp))
            with serve_gateway(gw, api_key="secret") as (_, url):

                def call(method, path, payload=None, token="secret"):
                    headers = {"Authorization": f"Bearer {token}"} if token else {}
                    data = json.dumps(payload).encode() if payload is not None else None
                    request = Request(
                        url + path,
                        data=data,
                        headers={"Content-Type": "application/json", **headers},
                        method=method,
                    )
                    with urlopen(request, timeout=10) as response:
                        return json.load(response)

                self.assertEqual(call("GET", "/health")["status"], "ok")
                session = call("POST", "/v1/sessions", {"owner": "bob", "session_id": "ag-http"})
                self.assertEqual(session["session"]["session_id"], "ag-http")
                result = call("POST", "/v1/tools/echo/call", {"arguments": {"x": 3}, "session_id": "ag-http"})
                self.assertEqual(result["result"], {"echo": 3})
                env = call("POST", "/v1/sessions/ag-http/environment/open", {"profile": "fake", "seed": 4})
                self.assertEqual(env["observation"]["value"], 4)
                endpoint = "/v1/sessions/ag-http/state/"
                payload = dict(
                    agent_context={"x": 4},
                    controller_state={"turn": 2},
                    tool_state={"pending": []},
                    rng={"seed": 3},
                    observations=["img"],
                    complete=True,
                )
                saved = call("POST", endpoint + "snapshot", payload)["handle"]
                self.assertEqual(call("POST", endpoint + "restore", saved)["observations"], ["img"])
                forked = call("POST", endpoint + "fork", {"session_id": "child"})
                self.assertEqual(forked["observation"]["value"], 4)
                call("POST", "/v1/sessions/ag-http/reward", {"value": 0.5})
                imported = call("POST", "/mcp", {"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
                self.assertEqual(imported["result"]["tools"][0]["name"], "echo")
                computed = call(
                    "POST",
                    "/mcp",
                    {
                        "jsonrpc": "2.0",
                        "id": 2,
                        "method": "tools/call",
                        "params": {"name": "echo", "arguments": {"x": 8}},
                    },
                )
                self.assertIn("8", computed["result"]["content"][0]["text"])
                gw.tools.register_local(
                    "views",
                    lambda args, context: dict(step=3, images={"wrist": "d3Jpc3Q=", "base": "YmFzZQ=="}),
                )
                views = call(
                    "POST",
                    "/mcp",
                    {
                        "jsonrpc": "2.0",
                        "id": 3,
                        "method": "tools/call",
                        "params": {"name": "views", "arguments": {}},
                    },
                )["result"]
                self.assertEqual(views["structuredContent"], dict(step=3, view_order=["wrist", "base"]))
                self.assertEqual(json.loads(views["content"][0]["text"]), views["structuredContent"])
                self.assertEqual([part["data"] for part in views["content"][1:]], ["d3Jpc3Q=", "YmFzZQ=="])
                finished = call("POST", "/v1/sessions/ag-http/finalize", {})
                self.assertEqual(finished["reward"], 0.5)
                with self.assertRaises(HTTPError) as denied:
                    call("GET", "/health", token="wrong")
                self.assertEqual(denied.exception.code, 401)

    def test_tool_sessions_borrow_one_pool_but_cannot_reward_themselves(self):
        from urllib.error import HTTPError

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            owner = ResourceGateway(root / "shared")
            scheduler = owner.attach_scheduler({"motion": 1})
            try:
                for sid in ("session-a", "session-b"):
                    gw = self._gateway(root / sid)
                    gw.share_scheduler(owner)
                    gw.open_agent_session("user", session_id=sid)
                    with serve_gateway(gw, default_session_id=sid, api_key=sid, tools_only=True) as (_, url):

                        def call(path, body):
                            request = Request(
                                url + path,
                                data=json.dumps(body).encode(),
                                headers={"Authorization": "Bearer " + sid},
                            )
                            with urlopen(request, timeout=5) as response:
                                return json.load(response)

                        with self.assertRaises(HTTPError):
                            call(f"/v1/sessions/{sid}/reward", {"value": 123})
                        result = call("/v1/tools/echo/call", {"session_id": "foreign", "arguments": {"x": 2}})
                        self.assertEqual(result["result"]["echo"], 2)
                        self.assertEqual(scheduler.events[-1].session_id, sid)
                        self.assertEqual(scheduler.tasks, {})
                        self.assertEqual(gw.finalize_session(sid)["reward"], 0)
                    gw.close()
                self.assertEqual(scheduler.profile()["n"], 2)
            finally:
                owner.close()

    def test_gateway_call_tool_uses_attached_scheduler(self):
        with TemporaryDirectory() as tmp:
            gw = self._gateway(Path(tmp))
            scheduler = gw.attach_scheduler({"motion": 1})
            try:
                gw.open_agent_session("alice", session_id="ag-sched")
                self.assertEqual(gw.call_tool("echo", {"x": 4}, session_id="ag-sched"), {"echo": 4})
                self.assertEqual(len(scheduler.events), 1)
                self.assertEqual(scheduler.events[0].session_id, "ag-sched")
                self.assertTrue(scheduler.events[0].ok)
            finally:
                gw.close()


class RouterBarrierTests(unittest.TestCase):
    def test_full_alias_retirement_fences_new_leases_and_waits_for_active(self):
        pool = ReplicaPool([1, 2])
        pool.admit(1, "v0", "a" * 64)
        pool.admit(1, "v1", "b" * 64)
        entered = threading.Event()
        errors = []
        context = pool.lease("v0", "a" * 64)
        port = context.__enter__()
        self.assertEqual(port, 1)

        def retire():
            try:
                pool.retire("v0", "a" * 64, timeout=5)
            except Exception as exc:
                errors.append(exc)
            entered.set()

        worker = threading.Thread(target=retire)
        worker.start()
        time.sleep(0.05)
        self.assertTrue(worker.is_alive())
        with self.assertRaises(StalePolicyError):
            with pool.lease("v0", "a" * 64):
                pass
        context.__exit__(None, None, None)
        worker.join(timeout=5)
        self.assertEqual(errors, [])
        with self.assertRaises(StalePolicyError):
            with pool.lease("v0", "a" * 64):
                pass
        with pool.lease("v1", "b" * 64) as current:
            self.assertEqual(current, 1)
        with self.assertRaises(StalePolicyError):
            pool.admit(2, "v0", "a" * 64)


class SchedulerTests(unittest.IsolatedAsyncioTestCase):
    async def test_dag_affinity_and_backpressure(self):
        sched = PhysicalAwareScheduler({"gpu": 2}, max_queue=2)

        async def work(slots, delay=0.01):
            await asyncio.sleep(delay)
            return tuple(slots["gpu"])

        first = await sched.submit(work, request_id="a", demands={"gpu": 1}, state_key="S", pin_state=True)
        await first
        second = await sched.submit(work, request_id="b", demands={"gpu": 1}, state_key="S", pin_state=True)
        await second
        third = await sched.submit(work, request_id="c", demands={"gpu": 1}, state_key="T", pin_state=True)
        await third
        self.assertEqual(sched.done["b"].resources["gpu"], [0])
        self.assertEqual(sched.done["c"].resources["gpu"], [1])
        dep = await sched.submit(work, request_id="dep", demands={"gpu": 1}, depends=("a",))
        await dep
        self.assertGreaterEqual(sched.done["dep"].started_ns, sched.done["a"].ended_ns)

    async def test_backpressure_and_batcher(self):
        sched = PhysicalAwareScheduler({"gpu": 1}, max_queue=1)
        gate = asyncio.Event()

        async def block(slots):
            await gate.wait()

        task = await sched.submit(block, request_id="one", demands={"gpu": 1})
        with self.assertRaises(BackpressureError):
            await sched.submit(block, request_id="two", demands={"gpu": 1})
        gate.set()
        await task
        self.assertEqual(sched.done["one"].request_id, "one")
        calls = []

        def batch_fn(values):
            calls.append(list(values))
            return [v * 2 for v in values]

        batcher = DynamicBatcher(batch_fn, max_batch=2, window_s=0.01)
        results = await asyncio.gather(*(batcher.submit("k", i) for i in range(4)))
        self.assertEqual(results, [0, 2, 4, 6])
        self.assertEqual(sorted(r["size"] for r in batcher.records), [2, 2])
        self.assertEqual(len(calls), 2)


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires torch")
class RecorderFenceTests(unittest.TestCase):
    def test_stale_full_alias_and_updating_marker_are_rejected(self):
        from types import SimpleNamespace as NS
        from roboareal.inference.recorder import install

        class Chat:
            async def render_chat_request(self, req):
                return [], [{"prompt_token_ids": [1, 2]}]

            async def create_chat_completion(self, req, raw_request):
                _, inputs = await self.render_chat_request(req)
                item = NS(token_ids=[3], logprobs=NS(content=[NS(logprob=-0.1)]), finish_reason="stop")
                return NS(
                    model="first-served-name", choices=[item], prompt_token_ids=inputs[0]["prompt_token_ids"]
                )

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = root / "model"
            model.mkdir()
            v0 = make_binding("v0", 0, "a" * 64, model, kind="full")
            v1 = make_binding("v1", 1, "b" * 64, model, kind="full")
            store_json(binding_path(root, "v0"), v0)
            store_json(binding_path(root, "v1"), v1)
            store_json(root / "active.json", {"alias": "v1"})
            install(Chat, root, root)
            chat = Chat()

            async def request(alias, rid):
                return await chat.create_chat_completion(
                    NS(
                        model=alias,
                        request_id=rid,
                        stream=False,
                        return_token_ids=True,
                        logprobs=True,
                        top_logprobs=0,
                    ),
                    None,
                )

            with self.assertRaisesRegex(ValueError, "Stale full-weight"):
                asyncio.run(request("v0", "stale"))
            self.assertFalse((root / "stale.pt").exists())
            (root / "updating.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "publication in progress"):
                asyncio.run(request("v1", "gated"))
            (root / "updating.json").unlink()
            asyncio.run(request("v1", "fresh"))
            self.assertTrue((root / "fresh.pt").exists())


if __name__ == "__main__":
    unittest.main()
