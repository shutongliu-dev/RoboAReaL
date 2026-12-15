"""Agent-agnostic resource proxy: environments, tools, sessions, rewards, traces.

The proxy exposes homogeneous operations (reset/observe/step/snapshot, tool call,
reward callback, trajectory query) while adapters hide simulator, MCP, HTTP or
local-callable implementation details. The scheduler uses only descriptors,
requirements and session/state handles; it never inspects tool semantics.
"""
from __future__ import annotations

from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass, field, asdict
import json
from pathlib import Path
import threading
import time
from urllib.request import Request, urlopen

from .capabilities import CapabilityError, CapabilityLevel, CapabilityOffer, negotiate_capabilities
from .physical_state import PhysicalStateVirtualizer, StateBundle
from .sessions import SessionManager, SessionError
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
    def __init__(self, name, handler, *, kind="generic", resources=None, description="",
                 stateful=False, transport="local", endpoint=None, input_schema=None,
                 capabilities=None):
        if not name or not callable(handler):
            raise ResourceError("A tool needs a name and callable handler")
        self.name = name
        self.handler = handler
        self.kind = kind
        self.resources = dict(resources or {kind: 1})
        self.description = description
        self.stateful = stateful
        self.transport = transport
        self.endpoint = endpoint
        self.input_schema = input_schema or {"type": "object"}
        self.capabilities = capabilities or CapabilityOffer(
            level=2 if stateful else 1,
            features=frozenset({"tool_state"} if stateful else set()))

    def descriptor(self):
        return ResourceDescriptor(self.name, self.kind, self.transport, self.endpoint,
                                  1, self.stateful, self.capabilities.to_dict(),
                                  {"description": self.description, "resources": self.resources,
                                   "input_schema": self.input_schema})


class EnvironmentProxy:
    """Environment sessions over local or remote-compatible adapters."""
    def __init__(self, sessions: SessionManager, trace: TraceLog, registry: ResourceRegistry):
        self.sessions, self.trace, self.registry = sessions, trace, registry
        self.factories = {}
        self.adapters = {}
        self.borrowed = set()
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
            offer = CapabilityOffer(level=1, features=frozenset({"snapshot", "restore"}),
                                    contract="environment-proxy")
        return offer if isinstance(offer, CapabilityOffer) else CapabilityOffer.from_dict(offer)

    def open(self, profile, owner, *, seed=None, options=None, metadata=None):
        if profile not in self.factories:
            raise ResourceError(f"Unknown environment profile: {profile}")
        adapter = self.factories[profile]()
        offer = self.capabilities(adapter)
        contract = getattr(adapter, "contract", None)
        if callable(contract):
            contract = contract()
        contract = contract or {"profile": profile, "transport": "adapter"}
        session = self.sessions.create("environment", owner,
                                       capabilities=offer.to_dict(),
                                       metadata={"profile": profile, **(metadata or {})})
        self.adapters[session.session_id] = adapter
        try:
            if seed is not None:
                with self.locks[session.session_id]:
                    observation = adapter.reset(seed, options or {})
            else:
                observation = None
            self.trace.append("environment.open", session_id=session.session_id,
                              profile=profile, seed=seed, capabilities=offer.to_dict())
            return session, observation
        except Exception:
            self.adapters.pop(session.session_id, None)
            try:
                if profile not in self.borrowed:
                    adapter.close()
            except Exception:
                pass
            self.sessions.fail(session.session_id)
            raise

    def reset(self, session_id, seed, options=None):
        _, adapter, lock = self._adapter(session_id, lock=True)
        with lock:
            result = adapter.reset(seed, options or {})
        self.trace.append("environment.reset", session_id=session_id, seed=seed)
        return result

    def observe(self, session_id):
        session, adapter, lock = self._adapter(session_id, lock=True)
        with lock:
            result = adapter.observe()
        return result

    def step(self, session_id, action):
        session, adapter, lock = self._adapter(session_id, lock=True)
        started = time.time_ns()
        with lock:
            result = adapter.step(action)
        self.trace.append("environment.step", session_id=session_id, started_ns=started,
                          ended_ns=time.time_ns(), action=action,
                          terminal=bool(result.get("terminated")) if isinstance(result, dict) else None,
                          reward=result.get("reward") if isinstance(result, dict) else None)
        return result

    def snapshot(self, session_id):
        session, adapter = self._adapter(session_id)
        if not hasattr(adapter, "snapshot"):
            raise CapabilityError("Environment adapter does not support snapshot")
        with self.locks[session_id]:
            state = adapter.snapshot()
        self.trace.append("environment.snapshot", session_id=session_id)
        return state

    def restore(self, session_id, state):
        session, adapter = self._adapter(session_id)
        if not hasattr(adapter, "restore"):
            raise CapabilityError("Environment adapter does not support restore")
        with self.locks[session_id]:
            result = adapter.restore(state)
        self.sessions.bind_state(session_id, None)
        self.trace.append("environment.restore", session_id=session_id)
        return result

    def close(self, session_id):
        session, adapter = self._adapter(session_id)
        with self.locks[session_id]:
            if session.metadata["profile"] not in self.borrowed:
                adapter.close()
        self.adapters.pop(session_id, None)
        self.locks.pop(session_id, None)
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

    def register_http(self, name, url, *, method="POST", headers=None, **kwargs):
        def call(args, *, context=None):
            body = json.dumps(args).encode("utf-8")
            request = Request(url, data=body if method == "POST" else None,
                              headers={"Content-Type": "application/json", **(headers or {})},
                              method=method)
            with urlopen(request, timeout=kwargs.pop("timeout", 120)) as response:
                return json.load(response)
        return self.register(ToolSpec(name, call, transport="http", endpoint=url, **kwargs))

    def describe(self):
        rows = []
        for tool in self.tools.values():
            row = tool.descriptor().to_dict()
            row.update(description=tool.description, inputSchema=tool.input_schema,
                       resources=dict(tool.resources))
            rows.append(row)
        return rows

    def call(self, name, args, *, session_id=None, deadline_s=None, metadata=None):
        if name not in self.tools:
            raise ResourceError(f"Unknown tool: {name}")
        if session_id is not None:
            self.sessions.require_open(session_id)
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
            self.trace.append("tool.call", session_id=session_id, tool=name, tool_kind=tool.kind,
                              resources=dict(tool.resources), ok=ok if 'ok' in locals() else False,
                              started_ns=started, ended_ns=ended,
                              error=error if 'error' in locals() else None)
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
        if state_store is None:
            if self.root is not None:
                state_store = StateStore(self.root / "states")
            else:
                import tempfile
                state_store = StateStore(Path(tempfile.mkdtemp(prefix="roboareal-states-")))
        self.virtualizer = PhysicalStateVirtualizer(state_store)
        self.environments = EnvironmentProxy(self.sessions, self.trace, self.registry)
        self.tools = ToolProxy(self.sessions, self.trace, self.registry)
        self.rewards = defaultdict(list)
        self._clock = clock
        self._scheduler = None
        self._scheduler_loop = None
        self._scheduler_thread = None
        self._direct_tool_call = None

    def attach_scheduler(self, capacity, *, max_queue=512, max_inflight=128):
        """Optional background scheduler for tool calls; keeps resource semantics uniform."""
        if self._scheduler is not None:
            raise ResourceError("Scheduler already attached")
        import asyncio, threading
        from .scheduling import PhysicalAwareScheduler
        ready = threading.Event()
        def runner():
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            self._scheduler_loop = loop
            self._scheduler = PhysicalAwareScheduler(capacity, max_queue=max_queue, max_inflight=max_inflight)
            ready.set()
            try:
                loop.run_forever()
            finally:
                loop.close()
        self._scheduler_thread = threading.Thread(target=runner, name="roboareal-scheduler", daemon=True)
        self._scheduler_thread.start()
        ready.wait(timeout=5)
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
        for session_id in list(self.environments.adapters):
            self.environments.close(session_id)
        if self._scheduler_thread is not None and self._scheduler_loop is not None:
            self._scheduler_loop.call_soon_threadsafe(self._scheduler_loop.stop)
        if self._scheduler_thread is not None:
            self._scheduler_thread.join(timeout=5)
        self._scheduler = self._scheduler_thread = self._scheduler_loop = None
        self._direct_tool_call = None

    def open_agent_session(self, owner, *, session_id=None, policy=None, parent=None,
                           capabilities=None, metadata=None):
        return self.sessions.create("agent", owner, session_id=session_id, policy=policy,
                                    parent=parent, capabilities=capabilities, metadata=metadata)

    def open_environment(self, profile, owner, *, seed=None, options=None, metadata=None,
                         parent_agent=None):
        session, observation = self.environments.open(profile, owner, seed=seed, options=options,
                                                      metadata=metadata)
        if parent_agent is not None:
            parent = self.sessions.require_open(parent_agent)
            self.sessions.update(session.session_id, metadata={**session.metadata,
                                                               "agent_session": parent_agent})
            parent.children.append(session.session_id)
            self.sessions.update(parent_agent, metadata={**parent.metadata,
                                                         "environment_session": session.session_id})
        return session.session_id, observation

    def assign_environment(self, agent_session_id, environment_session_id):
        self.sessions.require_open(agent_session_id)
        self.sessions.require_open(environment_session_id)
        self.sessions.update(agent_session_id, metadata={**self.sessions.get(agent_session_id).metadata,
                                                        "environment_session": environment_session_id})
        self.trace.append("session.bind", session_id=agent_session_id,
                          environment_session=environment_session_id)
        return agent_session_id

    def call_tool(self, name, args, *, session_id=None, state_key=None, **kwargs):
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
                return await asyncio.to_thread(self._direct_tool_call, name, args,
                                               session_id=session_id, **kwargs)
            task = await self._scheduler.submit(work, demands=dict(tool.resources),
                                                session_id=session_id, state_key=state_key)
            try:
                return await task
            finally:
                # A synchronous proxy call cannot be named by a future DAG
                # dependency. Retain timings, release the result (often RGB).
                self._scheduler.tasks.pop(task.get_name(), None)
                self._scheduler.done.pop(task.get_name(), None)
        return asyncio.run_coroutine_threadsafe(job(), self._scheduler_loop).result(timeout=kwargs.get("timeout", 120))

    def reward(self, session_id, value, *, interaction_id=None, breakdown=None):
        session = self.sessions.require_open(session_id)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ResourceError("Reward must be numeric")
        record = {"session_id": session_id, "value": float(value), "interaction_id": interaction_id,
                  "breakdown": dict(breakdown or {}), "seq": len(self.rewards[session_id]),
                  "time_ns": self._clock()}
        self.rewards[session_id].append(record)
        self.trace.append("reward", session_id=session_id, value=float(value),
                          interaction_id=interaction_id, breakdown=breakdown or {})
        return record

    def finalize_session(self, session_id):
        """Quiesce, return reward summary and close the agent session."""
        session = self.sessions.require_open(session_id)
        rewards = list(self.rewards.get(session_id, []))
        total = sum(row["value"] for row in rewards)
        # Close dependent environment sessions that were bound to this agent.
        env_id = session.metadata.get("environment_session")
        if env_id and self.sessions.get(env_id).status not in ("closed", "failed"):
            self.environments.close(env_id)
        for child in list(session.children):
            child_session = self.sessions.sessions.get(child)
            if child_session and child_session.status not in ("closed", "failed"):
                self.environments.close(child) if child in self.environments.adapters else self.sessions.close(child)
        self.sessions.close(session_id)
        self.trace.append("session.finalize", session_id=session_id, reward=total)
        return {"session_id": session_id, "reward": total, "rewards": rewards}

    def trajectory(self, session_id):
        session = self.sessions.get(session_id)
        related = {session_id, *session.children}
        if session.metadata.get("environment_session"):
            related.add(session.metadata["environment_session"])
        return {"session_id": session_id,
                "events": [e for e in self.trace.list() if e.get("session_id") in related],
                "rewards": list(self.rewards.get(session_id, []))}

    def negotiate(self, agent_offer=None, *, environment_session=None, requested_level=2,
                  stateful_tools=()):
        offer = agent_offer or CapabilityOffer()
        env = CapabilityOffer(level=1)
        if environment_session is not None:
            env = CapabilityOffer.from_dict(self.sessions.get(environment_session).capabilities)
        tools = {name: spec.capabilities for name, spec in self.tools.tools.items()}
        return negotiate_capabilities(offer, env, tools, requested_level=requested_level,
                                      stateful_tools=stateful_tools)

    def snapshot(self, session_id, *, agent_context=None, controller_state=None,
                 rng=None, tool_state=None, observations=None, complete=False):
        session = self.sessions.require_open(session_id)
        env_id = session.metadata.get("environment_session")
        if not env_id:
            raise ResourceError("Agent session has no bound environment to snapshot")
        env_session = self.sessions.get(env_id)
        environment_state = self.environments.snapshot(env_id)
        offer = CapabilityOffer.from_dict(env_session.capabilities)
        bundle = StateBundle(session_id=session_id,
                             contract=getattr(self.environments.adapters[env_id], "contract", {"session": env_id}),
                             environment=environment_state, agent_context=agent_context,
                             tool_state=tool_state or {}, controller_state=controller_state,
                             rng=rng or {}, observations=list(observations or []),
                             pending_ops=[],
                             policy_revision=(session.policy or {}).get("revision"),
                             trajectory_ref=str(self.trace.path) if self.trace.path else None,
                             metadata={"complete_requested": bool(complete)})
        handle = self.virtualizer.save(bundle, complete=complete)
        self.sessions.bind_state(session_id, handle.key)
        self.trace.append("state.snapshot", session_id=session_id, state_key=handle.key,
                          complete=bool(complete))
        return handle

    def restore(self, session_id, key, *, require_complete=True):
        bundle = self.virtualizer.load(key)
        session = self.sessions.require_open(session_id)
        if session.metadata.get("environment_session") is None:
            existing = list(self.environments.adapters)
            profile = next((p for p in self.environments.factories), None)
            if profile is None:
                raise ResourceError("No environment factory registered for restore")
            env_session, _ = self.environments.open(profile, session.owner, seed=None,
                                                    metadata={"agent_session": session_id})
            self.sessions.update(session_id, metadata={**session.metadata,
                                                       "environment_session": env_session.session_id})
            env_id = env_session.session_id
        else:
            env_id = session.metadata["environment_session"]
        if require_complete and (not bundle.controller_state or not bundle.agent_context):
            raise CapabilityError("Cannot restore a Level 2 session without complete agent state")
        self.environments.restore(env_id, bundle.environment)
        self.sessions.bind_state(session_id, key)
        self.trace.append("state.restore", session_id=session_id, state_key=key)
        return bundle

    def fork(self, parent_session_id, new_session_id, *, owner=None, agent_context=None,
             controller_state=None, rng=None, tool_state=None, complete=False):
        parent = self.sessions.require_open(parent_session_id)
        env_id = parent.metadata.get("environment_session")
        if not env_id:
            raise ResourceError("Parent session has no bound environment")
        profile = self.sessions.get(env_id).metadata.get("profile")
        parent_bundle = self.virtualizer.load(parent.state_key) if parent.state_key else None
        if parent_bundle is None:
            raise CapabilityError("Parent session has no checkpointable state")
        new_env_id, _ = self.open_environment(profile, owner or parent.owner, seed=None)
        self.environments.restore(new_env_id, parent_bundle.environment)
        obs = self.environments.observe(new_env_id)
        child = self.open_agent_session(owner or parent.owner, session_id=new_session_id,
                                        policy=parent.policy, parent=parent_session_id,
                                        capabilities=dict(parent.capabilities))
        self.assign_environment(child.session_id, new_env_id)
        self.sessions.bind_state(child.session_id, parent.state_key)
        self.trace.append("state.fork", session_id=child.session_id, parent_session=parent_session_id)
        if complete:
            self.snapshot(child.session_id, agent_context=agent_context or parent_bundle.agent_context,
                          controller_state=controller_state or parent_bundle.controller_state,
                          rng=rng or parent_bundle.rng, tool_state=tool_state or parent_bundle.tool_state,
                          complete=True)
        return child, obs
