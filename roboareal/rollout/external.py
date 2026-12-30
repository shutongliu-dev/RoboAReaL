"""Run an unmodified agent in each native AReaL rollout slot.

The user adapter supplies task data, an optional environment, tool handlers,
an agent launch spec and a reward. No decisions or tool semantics live here.
"""

from __future__ import annotations

import asyncio
import json
import secrets
import time
from contextlib import ExitStack, contextmanager
from copy import deepcopy
from dataclasses import dataclass, field
from importlib import import_module
from pathlib import Path
from typing import Any

from roboareal.backends.continuation import Recovery, SimulatorContinuation
from roboareal.backends.publication import store_json
from roboareal.backends.scene_pool import ScenePool
from roboareal.blackbox import run_external_agent
from roboareal.inference.episodes import episode_from_calls, scoped_capture, trace_index
from roboareal.resource_http import serve_gateway
from roboareal.resource_plane import ResourceGateway
from roboareal.reuse import PrefixCache
from roboareal.transitions import TransitionCache, TransitionOptions

from .reset import ResetPrefetch, prepare_environment
from .workspace import agent_workspace


@dataclass
class Episode:
    """Per-sample state supplied to the adapter. Never shared between agents."""

    directory: Path
    session_id: str
    task: dict
    gateway: ResourceGateway
    environment_id: str | None = None
    observation: Any = None
    state: dict = field(default_factory=dict)
    metrics: dict = field(default_factory=dict)
    terminal_ns: int | None = None
    _cleanup: ExitStack = field(default_factory=ExitStack, repr=False)
    _workspace: Path | None = field(default=None, repr=False)

    @property
    def workspace(self) -> Path:
        """Fresh runtime files and cwd. Durable evidence belongs in directory."""
        return self._workspace or self.directory

    def on_close(self, callback, *args, **kwargs):
        """Release adapter-owned resources even on a failed agent invocation."""
        return self._cleanup.callback(callback, *args, **kwargs)

    @property
    def environment(self):
        """Access private sensor inputs under the adapter's per-episode lock."""
        return self.gateway.environments.adapters[self.environment_id]

    def observe(self):
        self.observation = self.gateway.environments.observe(self.environment_id)
        return self.observation

    def step(self, action):
        if self.terminal_ns is not None:
            raise ValueError("The episode has ended")
        self.observation = self.gateway.environments.step(self.environment_id, action)
        return self.observation

    def finish(self):
        if self.terminal_ns is None:
            self.terminal_ns = time.time_ns()


@dataclass(frozen=True)
class Endpoints:
    model_url: str
    model_name: str
    gateway_url: str
    client_key: str = field(repr=False)
    gateway_key: str = field(repr=False)


class _Slot:
    def __init__(self, index, gpu, backend):
        self.index, self.gpu, self.backend = index, gpu, backend
        self.env = None
        self.uses = 0

    def prepare(self):
        if self.env is None and hasattr(self.backend.adapter, "environment"):
            project = self.backend.adapter

            def launch(generation):
                if generation and hasattr(project, "replacement_environment"):
                    return project.replacement_environment(self.index, self.gpu, generation)
                return project.environment(self.index, self.gpu)

            config = self.backend.recovery
            self.env = SimulatorContinuation(launch, config) if config else launch(0)

    def stop(self):
        if self.env is not None:
            self.env.close()
            self.env = None
            self.uses = 0


def validate_cache_options(options):
    """Check simulator cache configuration without launching or importing an adapter."""
    for name in ("reset_cache_bytes", "transition_cache_bytes"):
        budget = options.get(name, 0)
        if type(budget) is not int or budget < 0:
            raise ValueError(f"{name} must be a nonnegative integer")
    images = options.get("reset_cache_images", False)
    if type(images) is not bool or (images and not options.get("reset_cache_bytes")):
        raise ValueError("reset_cache_images is a boolean and needs a positive reset_cache_bytes budget")
    if "transition_options" in options:
        if not options.get("transition_cache_bytes"):
            raise ValueError("transition_options requires a positive transition_cache_bytes budget")
        TransitionOptions.parse(options["transition_options"])


class ExternalRollouts:
    """A group backend for subprocess agents that use an OpenAI server and HTTP/MCP tools."""

    def __init__(self, args, settings, traces):
        self.args, self.traces = args, Path(traces)
        opts = args.backend_options
        validate_cache_options(opts)
        module, name = opts["adapter"].split(":")
        self.adapter = getattr(import_module(module), name)(args, opts.get("adapter_options", {}))
        self.recovery = None
        if "simulator_recovery" in opts:
            recovery = opts["simulator_recovery"]
            if not isinstance(recovery, dict) or not callable(getattr(self.adapter, "environment", None)):
                raise ValueError("Provide simulator_recovery settings and an isolated simulator factory")
            self.recovery = Recovery(**recovery)
        self.concurrency = int(opts.get("concurrent_groups", 1))
        replicas = int(opts.get("workers_per_gpu", 1))
        if min(replicas, self.concurrency) < 1:
            raise ValueError("Require positive workers_per_gpu and concurrent_groups")
        self.workers = len(args.render_gpus) * replicas
        self.reuse = opts.get("persistent", True)
        self._configure_reuse(opts)
        self.slots = ScenePool(args.render_gpus * replicas, lambda i, gpu: _Slot(i, gpu, self))
        args.external_capture = args.scoped_capture = True
        args.chat_options = list(opts.get("chat_options", []))
        self.proxy = None
        self.resources = ResourceGateway(args.output / "resource-pool")
        try:
            self.scheduler = self.resources.attach_scheduler(opts.get("resources", {"env": self.workers}))
            bind = getattr(self.adapter, "bind_resources", None)
            if bind is not None:
                bind(self.resources)
            self.service_gpus = tuple(map(int, getattr(self.adapter, "service_gpus", ())))
        except BaseException:
            self._close_workers()
            raise

    def _configure_reuse(self, opts):
        """Allocate shared state only for adapters that own a simulator."""
        has_world = callable(getattr(self.adapter, "environment", None))
        self.reset_plan = getattr(self.adapter, "reset_plan", None)
        self.reset_cache = PrefixCache(opts.get("reset_cache_bytes", 0))
        self.reset_images = opts.get("reset_cache_images", False)
        if self.reset_cache.budget and (not callable(self.reset_plan) or not has_world):
            raise ValueError("reset_cache_bytes requires an adapter with environment() and reset_plan()")

        self.transition_cache = None
        if budget := opts.get("transition_cache_bytes"):
            if not has_world:
                raise ValueError("Transition reuse requires a managed environment")
            self.transition_cache = TransitionCache(
                budget, timeout=self.args.episode_timeout, options=opts.get("transition_options")
            )

        self.prefetch = None
        self.prefetch_distance = opts.get("reset_prefetch_distance", self.concurrency)
        if type(self.prefetch_distance) is not int or self.prefetch_distance < 1:
            raise ValueError("reset_prefetch_distance must be a positive integer")
        if "reset_prefetch_gpu" in opts:
            device = opts["reset_prefetch_gpu"]
            if (
                type(device) is not int
                or device < 0
                or not callable(getattr(self.adapter, "preview_reset", None))
            ):
                raise ValueError("Provide a reset_prefetch_gpu index and a pure preview_reset(group) hook")
            self.prefetch = ResetPrefetch(
                lambda: self.adapter.environment(self.workers, device),
                self.reset_cache,
                images=self.reset_images,
            )

    def _close_workers(self):
        """Drain the producer and simulators before closing shared services."""
        with ExitStack() as stack:
            stack.callback(self.resources.close)
            stack.callback(self.slots.close)
            return self.prefetch.close() if self.prefetch else None

    def connect_engine(self, engine, stack, image_token_id):
        if engine.config.backend.startswith("sglang:"):
            from roboareal.inference.areal_proxy import serve_proxy

            self.proxy = stack.enter_context(serve_proxy(engine))
            self.image_token_id = image_token_id

    def close(self):
        prep = self._close_workers()
        profile = self.scheduler.profile()
        profile["scene_pool"] = self.slots.profile()
        worker_metrics = getattr(self.adapter, "worker_metrics", None)
        if worker_metrics is not None:
            profile["simulator_rpc"] = worker_metrics.profile()
            reads = getattr(worker_metrics, "bundled_reads", lambda: {})()
            if reads:
                profile["bundled_simulator_reads"] = reads
            simulation = getattr(worker_metrics, "simulation_profile", lambda: {})()
            if simulation:
                profile["simulation"] = simulation
        if self.resources.services:
            profile["services"] = {key: service.profile() for key, service in self.resources.services.items()}
        describe = getattr(self.adapter, "simulation_resources", None)
        if callable(describe):
            profile["simulation_resources"] = describe()
        if prep is not None:
            profile["reset_prefetch"] = prep
        if self.transition_cache:
            profile["transition_cache"] = self.transition_cache.entries.stats()
        if self.reset_plan:
            profile["reset_cache"] = self.reset_cache.stats()
        store_json(self.args.output / "resource-profile.json", profile)

    def _run(self, episode, endpoints, *, cancel=None):
        spec = self.adapter.agent(episode, endpoints)
        spec.timeout_s = min(spec.timeout_s, self.args.episode_timeout)
        if spec.timeout_s <= 0:
            raise ValueError("Require a positive agent timeout")
        gateway = episode.gateway
        negotiated = gateway.negotiate(
            spec.capabilities,
            environment_session=episode.environment_id,
            requested_level=1 if gateway.tools.tools else 0,
        )
        run = run_external_agent(
            spec,
            gateway_url=endpoints.gateway_url,
            model_url=endpoints.model_url,
            model_name=endpoints.model_name,
            session_id=episode.session_id,
            task=episode.task,
            output_dir=episode.directory / "agent",
            capabilities=negotiated.to_dict(),
            cancel=cancel,
            extra_env={
                "OPENAI_API_KEY": endpoints.client_key,
                "ANTHROPIC_API_KEY": endpoints.client_key,
                "ROBOAREAL_GATEWAY_TOKEN": endpoints.gateway_key,
            },
        )
        store_json(episode.directory / "process.json", run.to_dict())
        truncated = getattr(self.adapter, "truncated", None)
        if run.timed_out or (run.exit_code and not (truncated and truncated(episode, run))):
            raise OSError(f"Agent did not finish cleanly, see {run.stderr_path}")
        episode.metrics["truncated"] = bool(run.exit_code)
        return run, negotiated.level

    def _attach_environment(self, episode, env, stack):
        """Open a private session on the leased world before any policy tool can run."""
        gateway, sid, task = episode.gateway, episode.session_id, episode.task
        if isinstance(env, SimulatorContinuation):

            def receipt(record):
                episode.metrics.setdefault("continuations", []).append(record)
                gateway.trace.append("environment.continuation", session_id=sid, event=record)

            stack.enter_context(env.events(receipt))
        gateway.environments.register("env", lambda: env, borrowed=True)
        episode.environment_id, episode.observation = gateway.open_environment(
            "env", "external", seed=None if self.reset_plan else task["seed"], options=task, parent_agent=sid
        )
        if self.reset_plan:
            prepare_environment(
                episode,
                self.reset_plan(task),
                self.reset_cache,
                timeout=self.args.episode_timeout,
                images=self.reset_images,
            )
        if self.transition_cache:
            gateway.environments.share_transitions(episode.environment_id, self.transition_cache)

    def _run_and_score(self, episode, endpoints, *, cancel=None):
        gateway, sid = episode.gateway, episode.session_id
        process, level = self._run(episode, endpoints, cancel=cancel)
        episode.finish()
        events = gateway.trajectory(sid)["events"]
        tools = [e for e in events if e["kind"] == "tool.call"]
        if any(not e["ok"] for e in tools):
            raise OSError(f"Tool execution error, see {episode.directory}")
        score = self.adapter.reward(episode, process)
        if score is not None:
            gateway.reward(sid, score)
        outcome = gateway.finalize_session(sid)
        if not outcome["rewards"]:
            raise ValueError("The adapter did not provide a reward")
        if self.transition_cache:
            episode.metrics["transitions"] = [
                e["transition"] for e in events if e["kind"] == "environment.step" and e.get("transition")
            ]
        return dict(process=process, level=level, events=events, tools=tools, reward=outcome["reward"])

    @contextmanager
    def _episode(self, task, binding, location):
        """One lease, workspace, cleanup stack and tool gateway for both trainers."""
        sid = secrets.token_hex(16)
        folder = location / sid
        folder.mkdir(parents=True, mode=0o700)
        with self.slots.lease() as slot, ExitStack() as stack:
            leased = time.time_ns()
            if not self.reuse:
                stack.callback(slot.stop)
            gateway = ResourceGateway(folder / "gateway")
            stack.callback(gateway.close)
            gateway.share_scheduler(self.resources)
            gateway.open_agent_session("external", session_id=sid, policy=binding)
            episode = Episode(folder, sid, task, gateway)
            episode._workspace = stack.enter_context(
                agent_workspace(getattr(self.args, "evaluation_workspace", None), folder, task)
            )
            stack.enter_context(episode._cleanup)
            if slot.env is not None:
                self._attach_environment(episode, slot.env, stack)
            self.adapter.setup(episode)
            ready = time.time_ns()
            key = secrets.token_urlsafe(24)
            server = serve_gateway(gateway, api_key=key, default_session_id=sid, tools_only=True)
            yield episode, slot, server, key, leased, ready
            slot.uses += 1

    def run_proxy_episode(
        self,
        group,
        model_url,
        model_name,
        client_key,
        *,
        binding=None,
        timing=None,
        dispatch=None,
        cancel=None,
    ):
        """AReaL owns sampling, session credentials, interactions and reward export."""
        task = deepcopy(self.adapter.task(group))
        self.slots.request(1, more=False)
        with self._episode(task, binding, self.args.output) as (episode, slot, server, key, _, _):
            with server as (_, url):
                endpoints = Endpoints(model_url, model_name, url, client_key, key)
                result = self._run_and_score(episode, endpoints, cancel=cancel)
            reward = float(result["reward"])
            span = dict(
                start_ns=result["process"].started_ns,
                end_ns=result["process"].ended_ns,
                terminal_ns=episode.terminal_ns,
            )
            if timing is not None:
                timing.update(span)
            store_json(
                episode.directory / "episode.json",
                dict(
                    task=task,
                    group_index=group,
                    agent=result["process"].name,
                    reward=reward,
                    timing=span,
                    render_gpu=slot.gpu,
                    **({"policy": binding} if binding else {}),
                    **({"dispatch": dispatch} if dispatch else {}),
                    metrics=episode.metrics,
                    slot=slot.index,
                    worker_reused=slot.uses > 0,
                    tool_calls=[e["tool"] for e in result["tools"]],
                ),
                immutable=True,
            )
            return reward

    def _sample(self, task, binding, location):
        started = time.time_ns()
        with self._episode(task, binding, location) as (episode, slot, server, key, leased, ready):
            sid, folder = episode.session_id, episode.directory

            def invoke(model_url, client_key):
                endpoints = Endpoints(model_url, binding["alias"], url, client_key, key)
                return self._run_and_score(episode, endpoints)

            with (
                server as (_, url),
                self.args.router.lease(
                    binding["alias"], binding["weight_sha256"], visual_key=episode.state.get("visual_key")
                ) as port,
            ):
                if self.proxy is not None:
                    outcome, digest, calls = self.proxy.collect(
                        invoke, binding, sid, self.traces, self.image_token_id
                    )
                else:
                    plan = getattr(self.args, "evaluation_sampling", None)
                    key_for_case = None
                    if plan is not None:
                        from roboareal.inference.draws import case_key

                        key_for_case = case_key(plan, task)
                    with scoped_capture(self.traces, binding["alias"], draw_key=key_for_case) as (
                        secret,
                        digest,
                    ):
                        outcome = invoke(f"http://127.0.0.1:{port}/v1", secret)
                    calls = trace_index(self.traces, {digest})
                    if key_for_case is not None:
                        from roboareal.inference.draws import audit

                        calls = list(calls)
                        episode.metrics["sampling"] = audit(
                            calls,
                            key_for_case,
                            self.traces / "sessions" / digest,
                            terminal_ns=episode.terminal_ns,
                        )
            process, level = outcome["process"], outcome["level"]
            events, tools = outcome["events"], outcome["tools"]
            row = episode_from_calls(
                calls,
                binding=binding,
                session_digest=digest,
                identity=sid,
                case=json.dumps(task, sort_keys=True, allow_nan=False),
                reward=outcome["reward"],
                start_ns=process.started_ns,
                end_ns=process.ended_ns,
                terminal_ns=episode.terminal_ns,
            )
            row.update(
                setup_started_ns=started,
                leased_ns=leased,
                ready_ns=ready,
                agent=process.name,
                level=level,
                metrics=episode.metrics,
                slot=slot.index,
                worker_reused=slot.uses > 0,
                tool_calls=[e["tool"] for e in tools],
                wall_seconds=(time.time_ns() - started) / 1e9,
                setup_seconds=(ready - started) / 1e9,
                simulator_seconds=sum(
                    e["ended_ns"] - e["started_ns"] for e in events if e["kind"] == "environment.step"
                )
                / 1e9,
                agent_seconds=process.seconds,
            )
            store_json(folder / "episode.json", row, immutable=True)
            return row

    def sample_task(self, task, binding, output):
        """Run a single specified evaluation case, with no group filter."""
        self.slots.request(1, more=False)
        return self._sample(deepcopy(task), binding, output)

    async def __call__(self, group_id, binding, output, slots, pool):
        task = self.adapter.task(group_id)
        preview = group_id + self.prefetch_distance
        if self.prefetch and preview < self.args.max_groups:
            self.prefetch.submit(self.adapter.preview_reset, preview)
        loop = asyncio.get_running_loop()
        self.slots.request(self.args.group_size, more=False)
        results = await asyncio.gather(
            *(
                loop.run_in_executor(pool, self._sample, deepcopy(task), binding, output)
                for _ in range(self.args.group_size)
            ),
            return_exceptions=True,
        )
        # Wait for every agent to release its simulator before retrying a failed group.
        for result in results:
            if isinstance(result, BaseException):
                raise result
        print("External group", group_id, binding["alias"], [r["reward"] for r in results], flush=True)
        return results
