"""Bind AReaL's inline OpenAI proxy to one physical episode per session.

AReaL owns protocol parsing, tokenization, generation, reward and tensor export.
Only the generation capability crosses the boundary to a third-party program.
"""

from __future__ import annotations

import asyncio
from array import array
from collections import defaultdict, deque
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
import hashlib
import secrets
import socket
from threading import Event, Lock, Thread
import time

from roboareal.areal_bridge import interaction_to_trace, make_openai_proxy_workflow

_active = ContextVar("robot_session", default=None)
_owner = Lock()  # AReaL 2.1's ASGI application has process-global engine state.
_GENERATION = {"/chat/completions", "/v1/chat/completions", "/v1/messages", "/responses"}
_CONTROL = {
    "/grant_capacity",
    "/rl/start_session",
    "/rl/end_session",
    "/rl/set_reward",
    "/rl/end_processor_cache_group",
    "/rl/fetch_shared_tensors",
    "/export_trajectories",
}


def _signature(prompt, response, scores):
    # Match the float32 representation in Interaction.to_tensor_dict().
    h = hashlib.sha256(array("Q", (len(prompt), len(response))))
    h.update(array("q", prompt))
    h.update(array("q", response))
    h.update(array("f", scores))
    return h.digest()


@dataclass
class Capture:
    revision: int
    calls: dict = field(default_factory=lambda: defaultdict(deque))
    in_flight: int = 0
    max_new_tokens: int | None = None

    def append(self, result, start, end):
        if len(result.output_versions) != len(result.output_tokens) or set(result.output_versions) != {
            self.revision
        }:
            raise ValueError("AReaL returned unexpected behavior versions")
        key = _signature(result.input_tokens, result.output_tokens, result.output_logprobs)
        self.calls[key].append((start, end))

    def consume(self, prompt, response, scores):
        items = self.calls.get(_signature(prompt, response, scores))
        if not items:
            raise ValueError("Proxy export does not match a unique inference call")
        return items.popleft()

    def check(self):
        if self.in_flight or any(self.calls.values()):
            raise ValueError("Pending or unexported model calls in this session")


def check_robot_sampling(config):
    """The PPO actor recomputes untruncated, unit-temperature log probabilities."""
    if (
        config.temperature != 1
        or config.top_p != 1
        or config.top_k not in (-1, 0, 100_000_000)
        or config.frequency_penalty != 0
        or config.greedy
    ):
        raise ValueError("Robot PPO requires temperature=1, untruncated sampling and no penalties")


class PinnedEngine:
    """Use the session's revision inside agenerate, including abort/resume."""

    def get_version(self):
        capture = _active.get()
        return super().get_version() if capture is None else capture.revision

    async def agenerate(self, req):
        capture = _active.get()
        if capture is None:
            raise RuntimeError("Generation outside an admitted robot session")
        if req.gconfig.lora_name != self.config.lora_name:
            raise ValueError("Unexpected model binding")
        if capture.max_new_tokens is not None:
            check_robot_sampling(req.gconfig)
            # Session defaults do not override explicit limits from clients.
            # Keep any shorter client or remaining-context limit.
            req.gconfig.max_new_tokens = min(req.gconfig.max_new_tokens, capture.max_new_tokens)
        started = time.time_ns()
        result = await super().agenerate(req)
        capture.append(result, started, time.time_ns())
        return result


class ProxyRoutes:
    """Expose only the session protocol. Never expose AReaL worker RPC methods."""

    def __init__(self, app, *, starts=None):
        self.app = app
        self.starts = starts
        self.start_app = starts.app() if starts is not None else None
        self.keys = {}
        self.closing = Event()

    @contextmanager
    def grant(self, capture, session_id, gateway_key, token):
        client_key = secrets.token_urlsafe(32)
        headers = [
            (b"authorization", b"Bearer " + gateway_key.encode()),
            (b"x-session-id", session_id.encode()),
            (b"x-session-token", token.encode()),
        ]
        self.keys[client_key.encode()] = capture, headers
        try:
            yield client_key
        finally:
            del self.keys[client_key.encode()]

    async def __call__(self, scope, receive, send):
        from starlette.responses import Response

        if scope["type"] != "http" or scope.get("method") != "POST":
            return await Response(status_code=404)(scope, receive, send)
        path = scope["path"]
        if path == "/rl/start_session" and self.start_app is not None:
            return await self.start_app(scope, receive, send)
        if path in _CONTROL:
            # The upstream app authenticates control requests. The key passed
            # to the agent is random and never a valid control-plane key.
            return await self.app(scope, receive, send)
        if path == "/v1/responses":
            path = "/responses"
        if path not in _GENERATION:
            return await Response(status_code=404)(scope, receive, send)
        keys, headers = [], []
        for name, value in scope["headers"]:
            if name.lower() == b"authorization":
                scheme, _, key = value.partition(b" ")
                keys.append(key if scheme.lower() == b"bearer" else b"")
            elif name.lower() == b"x-api-key":
                keys.append(value)
            elif name.lower() not in (b"x-session-id", b"x-session-token"):
                headers.append((name, value))
        grant = self.keys.get(keys[0]) if len(keys) == 1 else None
        if grant is None:
            return await Response(status_code=401)(scope, receive, send)
        capture, trusted = grant
        ctx = _active.set(capture)
        capture.in_flight += 1
        try:
            forwarded = dict(scope, path=path, raw_path=path.encode(), headers=headers + trusted)
            return await self.app(forwarded, receive, send)
        finally:
            capture.in_flight -= 1
            _active.reset(ctx)


class _Agent:
    def __init__(self, routes, capture, invoke):
        self.routes, self.capture, self.invoke = routes, capture, invoke
        self.opening = self.startup = None
        self.outcome = None

    async def run(self, data, *, base_url, session_id, proxy_gateway_api_key, proxy_session_token, **kwargs):
        self.opening.acknowledge(session_id)
        self.startup.reschedule(None)  # The agent has its own execution timeout.
        self.startup = None
        with self.routes.grant(self.capture, session_id, proxy_gateway_api_key, proxy_session_token) as key:
            self.outcome = await asyncio.to_thread(self.invoke, base_url + "/v1", key)
        return float(self.outcome["reward"])


class Proxy:
    def __init__(self, engine, server, address, routes, loop):
        self.engine, self.server, self.address = engine, server, address
        self.routes, self.loop = routes, loop

    async def _episode(self, sid, agent):
        from areal.infra import workflow_context

        task_id = int(sid, 16)
        workflow_context.set(workflow_context.WorkflowContext(task_id=task_id))
        workflow = make_openai_proxy_workflow(
            mode="inline",
            agent=agent,
            proxy_addr=self.address,
            export_style="individual",
            admin_api_key=self.engine.config.agent.admin_api_key,
        )
        with self.routes.starts.episode(str(task_id)) as agent.opening:
            async with asyncio.timeout(self.engine.config.setup_timeout) as startup:
                agent.startup = startup
                interactions = await workflow.arun_episode(self.engine, {"id": sid})
            if not interactions or agent.outcome is None:
                raise OSError("Agent returned no trainable AReaL interactions")
            return interactions

    async def interactions(self, invoke, revision, *, max_new_tokens=None):
        """Run a pinned episode on this listener without materializing disk traces."""
        capture = Capture(revision, max_new_tokens=max_new_tokens)
        agent = _Agent(self.routes, capture, invoke)
        future = asyncio.run_coroutine_threadsafe(self._episode(secrets.token_hex(16), agent), self.loop)
        result = await asyncio.wrap_future(future)
        return result, capture, agent.outcome

    def collect(self, invoke, binding, sid, root, image_token_id):
        capture = Capture(binding["revision"])
        agent = _Agent(self.routes, capture, invoke)
        interactions = asyncio.run_coroutine_threadsafe(self._episode(sid, agent), self.loop).result()
        digest = hashlib.sha256(sid.encode()).hexdigest()
        directory = root / "sessions" / digest
        calls = []
        for index, interaction in enumerate(interactions.values()):
            trace, path = interaction_to_trace(
                interaction,
                directory,
                alias=binding["alias"],
                revision=capture.revision,
                policy_version=binding["weight_sha256"][:16],
                image_token_id=image_token_id,
                request_id=f"{sid}-t{index}",
                capture=capture,
                session_digest=digest,
            )
            trace.pop("vision", None)
            calls.append((path.resolve(), trace))
        capture.check()
        return agent.outcome, digest, calls


@contextmanager
def serve_proxy(engine):
    """Run a private proxy on an OS-allocated loopback port on the controller rank."""
    from areal.experimental.openai.proxy import proxy_rollout_server as server
    from .session_start import SessionStarts
    import uvicorn

    if not _owner.acquire(blocking=False):
        raise RuntimeError("One upstream proxy per controller process")
    try:
        if server._engine is not None:
            raise RuntimeError("AReaL server is already in use")
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            listener.listen()
            host, port = listener.getsockname()
            server._server_host, server._server_port = host, port
            server._engine = engine
            server._setup_openai_client()
            routes = ProxyRoutes(server.app, starts=SessionStarts(server))
            config = uvicorn.Config(
                routes,
                loop="asyncio",
                lifespan="off",
                access_log=False,
                log_level="warning",
                proxy_headers=False,
                timeout_graceful_shutdown=10,
            )
            service = uvicorn.Server(config)
            ready = Event()

            async def run():
                service.session_loop = asyncio.get_running_loop()
                ready.set()
                await service.serve(sockets=[listener])

            thread = Thread(target=lambda: asyncio.run(run()), daemon=True, name="areal-robot-proxy")
            thread.start()
            try:
                if not ready.wait(10):
                    raise TimeoutError("Upstream proxy did not start")
                deadline = time.monotonic() + 10
                while not service.started:
                    if not thread.is_alive() or time.monotonic() >= deadline:
                        raise RuntimeError("Upstream proxy failed to bind")
                    time.sleep(0.01)
                yield Proxy(engine, server, f"http://{host}:{port}", routes, service.session_loop)
            finally:
                # Cancelling an asyncio.to_thread future cannot stop its agent
                # process. Let active sessions reap their own children first.
                routes.closing.set()
                service.should_exit = True
                thread.join(15)
                if thread.is_alive():
                    raise RuntimeError("Proxy failed to shut down")
    finally:
        if server._engine is engine:
            server._engine = server._openai_client = None
            server._admin_api_key = secrets.token_urlsafe(32)
            server._capacity = 0
        _owner.release()
