"""Agent-agnostic resource proxy: environments, tools, sessions, rewards, traces.

The proxy exposes homogeneous operations (reset/observe/step/snapshot, tool call,
reward callback, trajectory query) while adapters hide simulator, MCP, HTTP or
local-callable implementation details. The scheduler uses only descriptors,
requirements and session/state handles; it never inspects tool semantics.
"""

from __future__ import annotations

import json
import math
import threading
import time
from collections import defaultdict
from contextlib import ExitStack
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen

from .capabilities import CapabilityError, CapabilityOffer, negotiate_capabilities
from .physical_state import PhysicalStateVirtualizer, StateBundle
from .sessions import SessionManager
from .simulation.controls import observe_view
from .states import StateStore


class ResourceError(ValueError):
    pass


@dataclass(frozen=True)
class ResourceDescriptor:
    name: str
    kind: str
    transport: str = "local"
    endpoint: str | None = None
    capacity: int = 1
    stateful: bool = True
    capabilities: dict = field(default_factory=dict)
    metadata: dict = field(default_factory=dict)

    def to_dict(self):
        return asdict(self)


class ResourceRegistry:
    def __init__(self):
        self.lock = threading.RLock()
        self._resources: dict[str, ResourceDescriptor] = {}

    def register(self, descriptor):
        if not descriptor.name or not descriptor.kind or descriptor.capacity < 1:
            raise ResourceError("Resources need a name, kind and positive capacity")
        with self.lock:
            if descriptor.name in self._resources:
                raise ResourceError(f"Duplicate resource: {descriptor.name}")
            self._resources[descriptor.name] = descriptor
            return descriptor

    def get(self, name):
        with self.lock:
            if name not in self._resources:
                raise ResourceError(f"Unknown resource: {name}")
            return self._resources[name]

    def unregister(self, name):
        with self.lock:
            return self._resources.pop(name, None)

    def list(self, kind=None):
        with self.lock:
            return [r for r in self._resources.values() if kind is None or r.kind == kind]


class TraceLog:
    """Append-only, thread-safe JSONL trace for resource access observation."""

    def __init__(self, path=None):
        self.path = Path(path) if path is not None else None
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self.events = []
        self.lock = threading.Lock()
        self._counter = 0

    def append(self, event_kind, **fields):
        with self.lock:
            self._counter += 1
            event = {"seq": self._counter, "kind": event_kind, "time_ns": time.time_ns(), **fields}
            self.events.append(event)
            if self.path is not None:
                with self.path.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(event, default=str) + "\n")
            return event

    def list(self, session_id=None):
        with self.lock:
            return [e for e in self.events if session_id is None or e.get("session_id") == session_id]


class ToolSpec:
    def __init__(
        self,
        name,
        handler,
        *,
        kind="generic",
        resources=None,
        description="",
        stateful=False,
        transport="local",
        endpoint=None,
        input_schema=None,
        capabilities=None,
        snapshot_state=None,
        restore_state=None,
    ):
        if not name or not callable(handler):
            raise ResourceError("A tool needs a name and callable handler")
        self.name = name
        self.handler = handler
        self.kind = kind
        self.resources = dict(resources or {kind: 1})
        self.description = description
        if (snapshot_state is None) != (restore_state is None):
            raise ResourceError("Stateful tools need both checkpoint callbacks")
        if snapshot_state is not None and not all(callable(fn) for fn in (snapshot_state, restore_state)):
            raise ResourceError("Invalid tool checkpoint callbacks")
        self.snapshot_state = snapshot_state
        self.restore_state = restore_state
        self.stateful = stateful or snapshot_state is not None
        self.transport = transport
        self.endpoint = endpoint
        self.input_schema = input_schema or {"type": "object"}
        if self.stateful and self.snapshot_state is None:
            self.capabilities = CapabilityOffer(level=1)
        else:
            self.capabilities = capabilities or CapabilityOffer(
                level=2 if self.stateful else 1,
                features=frozenset({"tool_state"} if self.stateful else set()),
            )

    def descriptor(self):
        return ResourceDescriptor(
            self.name,
            self.kind,
            self.transport,
            self.endpoint,
            1,
            self.stateful,
            self.capabilities.to_dict(),
            {"description": self.description, "resources": self.resources, "input_schema": self.input_schema},
        )


class EnvironmentProxy:
    """Environment sessions over local or remote-compatible adapters."""

    def __init__(self, sessions: SessionManager, trace: TraceLog, registry: ResourceRegistry):
        self.sessions, self.trace, self.registry = sessions, trace, registry
        self.factories = {}
        self.adapters = {}
        self.borrowed = set()
        self.transition_caches = {}
        self.locks = defaultdict(threading.Lock)

    def register(self, profile, factory, *, descriptor=None, borrowed=False):
        if not callable(factory):
            raise ResourceError("Environment factory must be callable")
        if profile in self.factories:
            raise ResourceError(f"Duplicate environment profile: {profile}")
        self.factories[profile] = factory
        if borrowed:
            self.borrowed.add(profile)
        if descriptor is not None:
            self.registry.register(descriptor)
        return profile

    def _adapter(self, session_id, *, lock=False):
        session = self.sessions.require_open(session_id)
        if session.kind != "environment":
            raise ResourceError(f"Session {session_id} is not an environment session")
        adapter = self.adapters.get(session_id)
        if adapter is None:
            raise ResourceError(f"Environment adapter missing for {session_id}")
        if lock:
            return session, adapter, self.locks[session_id]
        return session, adapter

    def capabilities(self, adapter):
        offer = getattr(adapter, "capabilities", None)
        if callable(offer):
            offer = offer()
        if offer is None:
            offer = CapabilityOffer(
                level=1, features=frozenset({"snapshot", "restore"}), contract="environment-proxy"
            )
        return offer if isinstance(offer, CapabilityOffer) else CapabilityOffer.from_dict(offer)

    def open(self, profile, owner, *, seed=None, options=None, metadata=None):
        if profile not in self.factories:
            raise ResourceError(f"Unknown environment profile: {profile}")
        adapter = self.factories[profile]()
        session = None
        try:
            offer = self.capabilities(adapter)
            session = self.sessions.create(
                "environment",
                owner,
                capabilities=offer.to_dict(),
                metadata={**(metadata or {}), "profile": profile},
            )
            self.adapters[session.session_id] = adapter
            if seed is not None:
                with self.locks[session.session_id]:
                    observation = adapter.reset(seed, options or {})
            else:
                observation = None
            self.trace.append(
                "environment.open",
                session_id=session.session_id,
                profile=profile,
                seed=seed,
                capabilities=offer.to_dict(),
            )
            return session, observation
        except Exception:
            if session is not None:
                self.adapters.pop(session.session_id, None)
                self.locks.pop(session.session_id, None)
                self.sessions.fail(session.session_id)
            try:
                if profile not in self.borrowed:
                    adapter.close()
            except Exception:
                pass
            raise

    def reset(self, session_id, seed, options=None):
        _, adapter, lock = self._adapter(session_id, lock=True)
        with self.sessions.operation(session_id), lock:
            result = adapter.reset(seed, options or {})
        self.trace.append("environment.reset", session_id=session_id, seed=seed)
        return result

    def observe(self, session_id, *, view="full"):
        session, adapter, lock = self._adapter(session_id, lock=True)
        with self.sessions.operation(session_id), lock:
            result = observe_view(adapter, view)
        return result

    def share_transitions(self, session_id, cache):
        _, adapter, lock = self._adapter(session_id, lock=True)
        with self.sessions.operation(session_id), lock:
            cache.check(self.capabilities(adapter))
            self.transition_caches[session_id] = cache

    def step(self, session_id, action):
        session, adapter, lock = self._adapter(session_id, lock=True)
        started = time.time_ns()
        transition = None
        with self.sessions.operation(session_id), lock:
            cache = self.transition_caches.get(session_id)
            if cache is None:
                result = adapter.step(action)
            else:
                result, transition = cache.step(adapter, action)
        self.trace.append(
            "environment.step",
            session_id=session_id,
            started_ns=started,
            ended_ns=time.time_ns(),
            action=action,
            transition=transition,
            terminal=bool(result.get("terminated")) if isinstance(result, dict) else None,
            reward=result.get("reward") if isinstance(result, dict) else None,
        )
        return result

    def snapshot(self, session_id):
        session, adapter = self._adapter(session_id)
        if not hasattr(adapter, "snapshot"):
            raise CapabilityError("Environment adapter does not support snapshot")
        with self.sessions.operation(session_id), self.locks[session_id]:
            state = adapter.snapshot()
        self.trace.append("environment.snapshot", session_id=session_id)
        return state

    def restore(self, session_id, state):
        session, adapter = self._adapter(session_id)
        if not hasattr(adapter, "restore"):
            raise CapabilityError("Environment adapter does not support restore")
        with self.sessions.operation(session_id), self.locks[session_id]:
            result = adapter.restore(state)
            if isinstance(result, dict) and result.get("verified") is False:
                raise ResourceError("Environment refused to verify restore")
        self.sessions.bind_state(session_id, None)
        self.trace.append("environment.restore", session_id=session_id)
        return result

    def close(self, session_id):
        session, adapter = self._adapter(session_id)
        with self.sessions.boundary(session_id), self.locks[session_id]:
            try:
                if session.metadata["profile"] not in self.borrowed:
                    adapter.close()
            finally:
                self.adapters.pop(session_id, None)
                self.locks.pop(session_id, None)
                self.transition_caches.pop(session_id, None)
                self.sessions.close(session_id)
                self.trace.append("environment.close", session_id=session_id)


class ToolProxy:
    def __init__(self, sessions: SessionManager, trace: TraceLog, registry: ResourceRegistry):
        self.sessions, self.trace, self.registry = sessions, trace, registry
        self.tools = {}

    def register(self, tool: ToolSpec):
        if tool.name in self.tools:
            raise ResourceError(f"Duplicate tool: {tool.name}")
        self.tools[tool.name] = tool
        self.registry.register(tool.descriptor())
        return tool

    def register_local(self, name, handler, **kwargs):
        return self.register(ToolSpec(name, handler, **kwargs))

    def stateful(self):
        return {name: spec for name, spec in self.tools.items() if spec.stateful}

    def snapshot(self, session_id):
        state = {}
        for name, spec in self.stateful().items():
            if spec.snapshot_state is None:
                raise CapabilityError(f"Tool {name} has no checkpoint callbacks")
            state[name] = spec.snapshot_state(session_id)
        return state

    def check_restore(self, state):
        tools = self.stateful()
        if tools.keys() != state.keys() or any(tool.restore_state is None for tool in tools.values()):
            raise CapabilityError("Destination stateful tools do not match checkpoint")

    def restore(self, session_id, state):
        self.check_restore(state)
        for name, value in state.items():
            self.tools[name].restore_state(session_id, value)

    def register_http(self, name, url, *, method="POST", headers=None, timeout=120, **kwargs):
        def call(args, *, context=None):
            body = json.dumps(args).encode("utf-8")
            request = Request(
                url,
                data=body if method == "POST" else None,
                headers={"Content-Type": "application/json", **(headers or {})},
                method=method,
            )
            with urlopen(request, timeout=timeout) as response:
                return json.load(response)

        return self.register(ToolSpec(name, call, transport="http", endpoint=url, **kwargs))

    def describe(self):
        rows = []
        for tool in self.tools.values():
            row = tool.descriptor().to_dict()
            row.update(
                description=tool.description, inputSchema=tool.input_schema, resources=dict(tool.resources)
            )
            rows.append(row)
        return rows

    def call(self, name, args, *, session_id=None, deadline_s=None, metadata=None):
        if name not in self.tools:
            raise ResourceError(f"Unknown tool: {name}")
        with self.sessions.operation(session_id):
            return self._invoke(name, args, session_id, metadata)

    def _invoke(self, name, args, session_id, metadata):
        tool = self.tools[name]
        started = time.time_ns()
        try:
            result = tool.handler(args, context={"session_id": session_id, "metadata": metadata or {}})
            ok = True
            error = None
        except Exception as exc:  # preserve tool failures in the trace, then re-raise
            ok, error = False, f"{type(exc).__name__}: {exc}"
            raise
        finally:
            ended = time.time_ns()
            self.trace.append(
                "tool.call",
                session_id=session_id,
                tool=name,
                tool_kind=tool.kind,
                resources=dict(tool.resources),
                ok=ok if "ok" in locals() else False,
                started_ns=started,
                ended_ns=ended,
                error=error if "error" in locals() else None,
            )
        return result


class ResourceGateway:
    """Single resource plane for models' tool/environment/reward side effects.

    LLM inference itself stays with AReaL's OpenAI proxy; this gateway supplies
    the robotics-specific resources plus the agent-agnostic lifecycle around it.
    """

    def __init__(self, root=None, *, registry=None, state_store=None, clock=time.time_ns):
        self.root = Path(root) if root is not None else None
        self.sessions = SessionManager(self.root)
        self.registry = registry or ResourceRegistry()
        self.trace = TraceLog(self.root / "resource-trace.jsonl" if self.root is not None else None)
        self._scratch = None
        if state_store is None:
            if self.root is not None:
                state_store = StateStore(self.root / "states")
            else:
                self._scratch = TemporaryDirectory(prefix="roboareal-states-")
                state_store = StateStore(Path(self._scratch.name))
        self.virtualizer = PhysicalStateVirtualizer(state_store)
        self.environments = EnvironmentProxy(self.sessions, self.trace, self.registry)
        self.tools = ToolProxy(self.sessions, self.trace, self.registry)
        self.rewards = defaultdict(list)
        self._clock = clock
        self._scheduler = None
        self._scheduler_loop = None
        self._scheduler_thread = None
        self._direct_tool_call = None
        self._cleanup = ExitStack()
        self.services = {}

    def on_close(self, callback, *args, **kwargs):
        """Release an adapter-owned resource after the last simulator exits."""
        return self._cleanup.callback(callback, *args, **kwargs)

    def batch_service(self, name, resource, handler, **limits):
        """Create a blocking batched subcall on a distinct pool of replicas."""
        from .services import BatchedService

        if self._scheduler_thread is None or not name or name in self.services:
            raise ResourceError("Register a unique service on the scheduler owner")
        service = BatchedService(self._scheduler, self._scheduler_loop, resource, handler, **limits)
        self.services[name] = service
        self.on_close(service.close)
        return service

    @property
    def scheduler(self):
        if self._scheduler is None:
            raise ResourceError("Attach a scheduler before binding services")
        return self._scheduler

    def attach_scheduler(self, capacity, *, max_queue=512, max_inflight=128):
        """Optional background scheduler for tool calls; keeps resource semantics uniform."""
        if self._scheduler is not None:
            raise ResourceError("Scheduler already attached")
        import asyncio

        from .scheduling import PhysicalAwareScheduler

        # Reject a bad resource configuration on the caller thread.
        scheduler = PhysicalAwareScheduler(capacity, max_queue=max_queue, max_inflight=max_inflight)
        ready = threading.Event()
        failures = []

        async def serve():
            self._scheduler_loop = asyncio.get_running_loop()
            self._stop = asyncio.Event()
            ready.set()
            await self._stop.wait()

        def runner():
            try:
                asyncio.run(serve())
            except BaseException as exc:
                if ready.is_set():
                    raise
                failures.append(exc)
                ready.set()

        self._scheduler_thread = threading.Thread(target=runner, name="roboareal-scheduler", daemon=True)
        self._scheduler_thread.start()
        ready.wait()
        if failures:
            self._scheduler_thread = None
            raise ResourceError("Could not initialize resource scheduler") from failures[0]
        self._scheduler = scheduler
        self._direct_tool_call = self.tools.call
        return self._scheduler

    def share_scheduler(self, owner):
        """Schedule tools from an isolated session on a shared resource pool."""
        if self._scheduler is not None or owner._scheduler is None:
            raise ResourceError("Expected an unbound session and a live scheduler owner")
        self._scheduler = owner._scheduler
        self._scheduler_loop = owner._scheduler_loop
        self._direct_tool_call = self.tools.call

    def close(self):
        self.sessions.drain(timeout=120)
        # A broken environment must not strand other simulators or keep
        # threads, model clients or anonymous state directories alive.
        with ExitStack() as cleanup:
            if self._scratch is not None:
                cleanup.callback(self._scratch.cleanup)
                self._scratch = None
            cleanup.callback(self._detach_scheduler)
            cleanup.callback(self._cleanup.close)
            for session_id in list(self.environments.adapters):
                cleanup.callback(self.environments.close, session_id)

    def _detach_scheduler(self):
        if self._scheduler_thread is not None:
            self._scheduler_loop.call_soon_threadsafe(self._stop.set)
            self._scheduler_thread.join(timeout=5)
            if self._scheduler_thread.is_alive():
                raise TimeoutError("Resource scheduler did not stop")
        self._scheduler = self._scheduler_thread = self._scheduler_loop = None
        self._direct_tool_call = None

    def open_agent_session(
        self, owner, *, session_id=None, policy=None, parent=None, capabilities=None, metadata=None
    ):
        return self.sessions.create(
            "agent",
            owner,
            session_id=session_id,
            policy=policy,
            parent=parent,
            capabilities=capabilities,
            metadata=metadata,
        )

    def open_environment(self, profile, owner, *, seed=None, options=None, metadata=None, parent_agent=None):
        if parent_agent is not None:
            parent = self.sessions.require_open(parent_agent)
            if parent.kind != "agent" or parent.owner != owner:
                raise ResourceError("An environment must belong to its agent")
        session, observation = self.environments.open(
            profile, owner, seed=seed, options=options, metadata=metadata
        )
        if parent_agent is not None:
            try:
                self.assign_environment(parent_agent, session.session_id)
            except BaseException:
                self.environments.close(session.session_id)
                raise
        return session.session_id, observation

    def assign_environment(self, agent_session_id, environment_session_id):
        with self.sessions.lock:
            agent = self.sessions.require_open(agent_session_id)
            env = self.sessions.require_open(environment_session_id)
            if agent.kind != "agent" or env.kind != "environment" or env.owner != agent.owner:
                raise ResourceError("Invalid environment binding")
            existing = agent.metadata.get("environment_session")
            if existing and existing != environment_session_id and existing in self.environments.adapters:
                raise ResourceError("Agent already has an environment")
            if env.metadata.get("agent_session") not in (None, agent_session_id):
                raise ResourceError("Environment already belongs to another agent")
            if environment_session_id not in agent.children:
                agent.children.append(environment_session_id)
            self.sessions.update(
                environment_session_id, metadata={**env.metadata, "agent_session": agent_session_id}
            )
            self.sessions.update(
                agent_session_id, metadata={**agent.metadata, "environment_session": environment_session_id}
            )
        self.trace.append(
            "session.bind", session_id=agent_session_id, environment_session=environment_session_id
        )
        return agent_session_id

    def call_tool(self, name, args, *, session_id=None, state_key=None, **kwargs):
        timeout = kwargs.pop("timeout", kwargs.get("deadline_s") or 120)
        if self._scheduler is None:
            return self.tools.call(name, args, session_id=session_id, **kwargs)
        if name not in self.tools.tools:
            raise ResourceError(f"Unknown tool: {name}")
        tool = self.tools.tools[name]
        import asyncio

        if session_id is not None:
            self.sessions.require_open(session_id)
            state_key = state_key or self.sessions.get(session_id).state_key

        async def job():
            async def work(slots):
                return await asyncio.to_thread(
                    self._direct_tool_call, name, args, session_id=session_id, **kwargs
                )

            return await self._scheduler.run(
                work, demands=dict(tool.resources), session_id=session_id, state_key=state_key
            )

        # Keep the lease until the job actually finishes, even if the client
        # stops waiting. A timeout cannot revoke an already issued robot action.
        lease = self.sessions.operation(session_id)
        lease.__enter__()

        async def release_after_execution():
            try:
                return await job()
            finally:
                lease.__exit__(None, None, None)

        pending = release_after_execution()
        try:
            future = asyncio.run_coroutine_threadsafe(pending, self._scheduler_loop)
        except BaseException:
            pending.close()
            lease.__exit__(None, None, None)
            raise
        return future.result(timeout=timeout)

    def reward(self, session_id, value, *, interaction_id=None, breakdown=None):
        with self.sessions.operation(session_id), self.sessions.lock:
            return self._reward(session_id, value, interaction_id, breakdown)

    def _reward(self, session_id, value, interaction_id, breakdown):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ResourceError("Reward must be finite and numeric")
        record = {
            "session_id": session_id,
            "value": float(value),
            "interaction_id": interaction_id,
            "breakdown": dict(breakdown or {}),
            "seq": len(self.rewards[session_id]),
            "time_ns": self._clock(),
        }
        self.rewards[session_id].append(record)
        self.trace.append(
            "reward",
            session_id=session_id,
            value=float(value),
            interaction_id=interaction_id,
            breakdown=breakdown or {},
        )
        return record

    def finalize_session(self, session_id):
        """Quiesce, return reward summary and close the agent session."""
        with self.sessions.boundary(session_id) as session:
            return self._finalize(session)

    def _finalize(self, session):
        session_id = session.session_id
        rewards = list(self.rewards.get(session_id, []))
        total = sum(row["value"] for row in rewards)
        # Close dependent environment sessions that were bound to this agent.
        env_id = session.metadata.get("environment_session")
        if env_id and self.sessions.get(env_id).status not in ("closed", "failed"):
            self.environments.close(env_id)
        for child in list(session.children):
            child_session = self.sessions.sessions.get(child)
            if child_session and child_session.status not in ("closed", "failed"):
                if child_session.kind == "agent":
                    self.finalize_session(child)
                elif child in self.environments.adapters:
                    self.environments.close(child)
                else:
                    self.sessions.close(child)
        self.sessions.close(session_id)
        self.trace.append("session.finalize", session_id=session_id, reward=total)
        return {"session_id": session_id, "reward": total, "rewards": rewards}

    def trajectory(self, session_id):
        session = self.sessions.get(session_id)
        related = {session_id, *session.children}
        if session.metadata.get("environment_session"):
            related.add(session.metadata["environment_session"])
        return {
            "session_id": session_id,
            "events": [e for e in self.trace.list() if e.get("session_id") in related],
            "rewards": list(self.rewards.get(session_id, [])),
        }

    def negotiate(self, agent_offer=None, *, environment_session=None, requested_level=2, stateful_tools=()):
        offer = agent_offer or CapabilityOffer()
        env = CapabilityOffer(level=1)
        if environment_session is not None:
            env = CapabilityOffer.from_dict(self.sessions.get(environment_session).capabilities)
        tools = {name: spec.capabilities for name, spec in self.tools.tools.items()}
        return negotiate_capabilities(
            offer,
            env,
            tools,
            requested_level=requested_level,
            stateful_tools=set(stateful_tools) | set(self.tools.stateful()),
        )

    @staticmethod
    def _check_environment(env):
        offer = CapabilityOffer.from_dict(env.capabilities)
        if offer.level < 2 or not {"snapshot", "restore"} <= offer.features:
            raise CapabilityError("Environment does not offer verified checkpoints")

    def snapshot(
        self,
        session_id,
        *,
        agent_context=None,
        controller_state=None,
        rng=None,
        tool_state=None,
        observations=None,
        complete=False,
        pending_ops=None,
    ):
        with self.sessions.boundary(session_id) as session:
            env_id = session.metadata.get("environment_session")
            if not env_id:
                raise ResourceError("Agent session has no bound environment to snapshot")
            env = self.sessions.require_open(env_id)
            profile = env.metadata["profile"]
            if complete:
                self._check_environment(env)
            policy = session.policy or {}
            contract = getattr(self.environments.adapters[env_id], "contract", None)
            if callable(contract):
                contract = contract()
            metadata = dict(
                complete_requested=bool(complete),
                profile=profile,
                owner=session.owner,
                weight_sha256=policy.get("weight_sha256"),
                tool_snapshots=self.tools.snapshot(session_id) if complete else {},
                rewards=list(self.rewards.get(session_id, [])),
            )
            bundle = StateBundle(
                session_id=session_id,
                contract=contract or {"profile": profile},
                environment=self.environments.snapshot(env_id),
                agent_context=agent_context,
                tool_state=tool_state or {},
                controller_state=controller_state,
                rng=rng or {},
                observations=list(observations or []),
                pending_ops=list(pending_ops or []),
                policy_revision=policy.get("revision"),
                trajectory_ref=session_id,
                metadata=metadata,
                parent=session.state_key,
            )
            handle = self.virtualizer.save(bundle, complete=complete)
            self.sessions.bind_state(session_id, handle.key)
            self.trace.append(
                "state.snapshot",
                session_id=session_id,
                state_key=handle.key,
                parent=bundle.parent,
                complete=bool(complete),
            )
            return handle

    def _admit(self, session, key, complete):
        if not self.virtualizer.store.allowed(key):
            raise CapabilityError("Checkpoint was quarantined")
        bundle = self.virtualizer.load(key)
        meta = bundle.metadata
        if bundle.session_id != session.session_id or meta.get("owner") != session.owner:
            raise CapabilityError("Checkpoint belongs to another session or owner")
        policy = session.policy or {}
        if (policy.get("revision"), policy.get("weight_sha256")) != (
            bundle.policy_revision,
            meta.get("weight_sha256"),
        ):
            raise CapabilityError("Checkpoint behavior policy differs from the admitted policy")
        if complete and not meta.get("complete_requested"):
            raise CapabilityError("Cannot restore an incomplete agent checkpoint")
        bundle.validate(complete=complete)
        self.tools.check_restore(meta.get("tool_snapshots", {}))
        return bundle

    def _materialize(self, session, bundle, complete):
        profile = bundle.metadata["profile"]
        env_id = session.metadata.get("environment_session")
        allocated = env_id not in self.environments.adapters
        if allocated:
            env_id, _ = self.open_environment(profile, session.owner, parent_agent=session.session_id)
        env = self.sessions.require_open(env_id)
        try:
            if profile != env.metadata["profile"]:
                raise CapabilityError("Destination environment profile does not match checkpoint")
            if complete:
                self._check_environment(env)
        except BaseException:
            if allocated:
                self.environments.close(env_id)
            raise
        try:
            self.environments.restore(env_id, bundle.environment)
            adapter = self.environments.adapters[env_id]
            contract = getattr(adapter, "contract", None)
            if callable(contract):
                contract = contract()
            if contract and contract != bundle.contract:
                raise CapabilityError("Restored environment contract changed")
            self.tools.restore(session.session_id, bundle.metadata.get("tool_snapshots", {}))
        except BaseException:
            # Do not let a half-restored controller or tool issue another command.
            self.environments.close(env_id)
            self.sessions.fail(session.session_id)
            raise
        return env_id

    def restore(self, session_id, key, *, require_complete=True):
        """Return the agent-owned layers for the caller to rehydrate before continuing."""
        with self.sessions.boundary(session_id) as session:
            bundle = self._admit(session, key, require_complete)
            self._materialize(session, bundle, require_complete)
            self.rewards[session_id] = list(bundle.metadata.get("rewards", []))
            self.sessions.bind_state(session_id, key)
            self.trace.append("state.restore", session_id=session_id, state_key=key)
            return bundle

    def fork(
        self,
        parent_session_id,
        new_session_id,
        *,
        owner=None,
        agent_context=None,
        controller_state=None,
        rng=None,
        tool_state=None,
        complete=False,
    ):
        with self.sessions.boundary(parent_session_id) as parent:
            if not parent.state_key:
                raise CapabilityError("Parent session has no checkpointable state")
            if not new_session_id:
                raise ResourceError("A fork requires a unique destination session")
            if owner is not None and owner != parent.owner:
                raise CapabilityError("A fork cannot change the session owner")
            with self.virtualizer.store.pin(parent.state_key):
                source = self._admit(parent, parent.state_key, complete)
                # Start a separate credit interval. Never charge the inherited
                # prefix a second time, and preserve its observation history.
                bundle = replace(
                    source,
                    session_id=new_session_id,
                    parent=parent.state_key,
                    trajectory_ref=new_session_id,
                    metadata={**source.metadata, "rewards": []},
                )
                for field_name, value in (
                    ("rng", rng),
                    ("agent_context", agent_context),
                    ("controller_state", controller_state),
                    ("tool_state", tool_state),
                ):
                    if value is not None:
                        setattr(bundle, field_name, value)
                bundle.validate(complete=complete)
                child = self.open_agent_session(
                    parent.owner,
                    session_id=new_session_id,
                    policy=parent.policy,
                    parent=parent_session_id,
                    capabilities=parent.capabilities,
                )
                try:
                    with self.sessions.boundary(new_session_id):
                        env_id = self._materialize(child, bundle, complete)
                        observation = self.environments.observe(env_id)
                        handle = self.virtualizer.save(bundle, complete=complete)
                        self.sessions.bind_state(new_session_id, handle.key)
                except BaseException:
                    env_id = child.metadata.get("environment_session")
                    if env_id in self.environments.adapters:
                        self.environments.close(env_id)
                    self.sessions.fail(child.session_id)
                    raise
                self.trace.append(
                    "state.fork",
                    session_id=new_session_id,
                    parent_session=parent_session_id,
                    state_key=handle.key,
                    parent=parent.state_key,
                )
                return child, observation
