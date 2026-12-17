"""Bounded, independent camera workers. Only immutable simulator states cross the queue."""

from math import isfinite
from pathlib import Path
from threading import Lock

from roboareal.reuse import PrefixCache
from roboareal.state_pages import canonical
from roboareal.states import digest

from .env_adapter import LiberoAdapter


class RenderPool:
    """Bind one isolated renderer to each independent scheduling lane.

    Batching amortizes IPC. Each replica renders its assigned states in order
    with the original MuJoCo renderer. This does not assume a vectorized GPU
    kernel, or hold a physics worker's GL context across a thread boundary.
    """

    def __init__(
        self, owner, options, *, python, task, size, execution, output, devices, metrics, host=None, root=None
    ):
        if not isinstance(options, dict) or set(options) - {
            "max_batch",
            "window_ms",
            "max_pending",
            "cache_bytes",
        }:
            raise ValueError("Provide max_batch, window_ms, max_pending and/or cache_bytes in render_service")
        count = owner.scheduler.capacity.get("render", 0)
        width = options.get("max_batch", 4)
        delay = options.get("window_ms", 1)
        if not devices or not count:
            raise ValueError("Provision resources.render and at least one render GPU")
        if (
            type(width) is not int
            or not 1 <= width <= 4
            or type(delay) not in (float, int)
            or not isfinite(delay)
            or delay < 0
        ):
            raise ValueError("Expected 1..4 snapshots per render batch and finite nonnegative window_ms")
        self.cache = PrefixCache(options.get("cache_bytes", 0))
        self.clients = [None] * count
        self.locks = [Lock() for _ in range(count)]
        self.devices = tuple(devices)
        self.output = Path(output) / "resource-pool"
        self.settings = dict(
            python=python,
            host=host,
            root=root,
            task=task,
            size=size,
            execution=execution,
            metrics=metrics,
            render_only=True,
        )
        # Gateway cleanup is LIFO. Stop admission and drain requests before closing GL workers.
        owner.on_close(self.close)
        self.service = owner.batch_service(
            "libero_cameras",
            "render",
            self._run,
            max_batch=width,
            window_s=delay / 1000,
            max_pending=options.get("max_pending", 256),
        )

    def _run(self, slot, states):
        with self.locks[slot]:
            for attempt in range(2):
                try:
                    if self.clients[slot] is None:
                        self.clients[slot] = LiberoAdapter(
                            **self.settings,
                            gpu=self.devices[slot % len(self.devices)],
                            log_path=self.output / f"renderer-{slot}.log",
                        )
                    replies = self.clients[slot].render_batch(states)
                    if len(replies) != len(states) or any(
                        r["digest"] != digest(s) for s, r in zip(states, replies, strict=True)
                    ):
                        raise ValueError("Snapshot renderer mixed up requests")
                    return replies
                except BaseException as error:
                    client, self.clients[slot] = self.clients[slot], None
                    if client is not None:
                        client.close()
                    # Re-rendering a snapshot is side-effect-free. Never retry a
                    # content mismatch or restart a physics worker for such a failure.
                    if attempt or not isinstance(error, (ConnectionError, EOFError, TimeoutError)):
                        raise

    def __call__(self, state, *, key):
        if not self.cache.budget:
            return self.service(state, key=key)
        import json

        state_key = digest(state)
        payload, _ = self.cache.get_sync(
            state_key,
            lambda: canonical(self.service(state, key=key)),
            size=lambda value: len(value) + len(state_key),
        )
        return json.loads(payload)

    def close(self):
        from contextlib import ExitStack

        with ExitStack() as stack:
            for i, client in enumerate(self.clients):
                if client:
                    stack.callback(client.close)
                    self.clients[i] = None
