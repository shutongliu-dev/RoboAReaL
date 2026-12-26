"""One AReaL session grant per inline episode, even if a start reply is lost."""

from contextlib import contextmanager
from dataclasses import dataclass, field


@dataclass
class Opening:
    session_id: str | None = None
    # Retain the authenticated reply only until the workflow acknowledges it.
    request: object = field(default=None, repr=False)
    reply: object = field(default=None, repr=False)

    def acknowledge(self, session_id):
        if self.session_id != session_id or self.reply is None:
            raise RuntimeError("Unexpected AReaL proxy session")
        self.request = self.reply = None


class StartRejected(RuntimeError):
    def __init__(self, status, detail):
        super().__init__(detail)
        self.status = status


class SessionStarts:
    """Keep an unacknowledged start on the same AReaL session and capacity grant."""

    def __init__(self, server):
        self.server = server
        self.pending = {}

    @contextmanager
    def episode(self, task_id):
        if task_id in self.pending:
            raise RuntimeError("Duplicate robot episode")
        opening = self.pending[task_id] = Opening()
        try:
            yield opening
        finally:
            del self.pending[task_id]
            opening.request = opening.reply = None
            # Start may have committed without the caller ever receiving an ID.
            # Export normally releases both the session and its credentials.
            sid = opening.session_id
            if sid is not None:
                with self.server._lock:
                    self.server._session_cache.pop(sid, None)
                    self.server._session_invalid_tool_errors.pop(sid, None)
                    self.server._remove_api_keys_for_session(sid)

    def allocate(self, request):
        opening = self.pending.get(request.task_id)
        if opening is None:
            raise StartRejected(409, "No pending robot episode")
        if opening.session_id is not None:
            if opening.reply is None or opening.request != request:
                raise StartRejected(409, "Robot episode already started")
            with self.server._lock:
                if opening.session_id not in self.server._session_cache:
                    raise StartRejected(410, "Robot session expired")
            return opening.reply
        reply = self.server.start_session(request)
        opening.session_id = reply.session_id
        opening.request, opening.reply = request, reply
        return reply

    def app(self):
        from fastapi import Depends, FastAPI, HTTPException

        # FastAPI needs the concrete request and response types at registration.
        server = self.server
        app = FastAPI(openapi_url=None, docs_url=None, redoc_url=None)

        @app.post("/rl/start_session", dependencies=[Depends(server._require_admin_key)])
        async def start(request: server.StartSessionRequest) -> server.StartSessionResponse:
            # Starts, acknowledgements and teardown share one loop. No await
            # between checking the opening and recording the native result.
            try:
                return self.allocate(request)
            except StartRejected as error:
                raise HTTPException(error.status, str(error)) from error

        return app
