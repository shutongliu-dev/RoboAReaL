"""Run LIBERO through an isolated process with local or scheduled cameras."""

import os
import sys
from dataclasses import asdict, replace
from pathlib import Path

from roboareal.backends.environment import EnvironmentWorker, WorkerTarget
from roboareal.simulation.controls import RESET_VIEW, requested_view
from roboareal.states import digest

from .execution import Execution


def worker_python():
    """A launcher can set LIBERO_PYTHON to preserve setup across worker restarts."""
    return os.environ.get("LIBERO_PYTHON") or sys.executable


def worker_target(python, *, root=None, host=None, timeout=150):
    """Keep the simulator interpreter and import root on the same host."""
    if host is not None and (not root or not str(root).startswith("/")):
        raise ValueError("An SSH worker needs the absolute remote RoboAReaL checkout path")
    return WorkerTarget(
        str(python),
        str(root or Path(__file__).resolve().parents[2]),
        host=host,
        transport="msgpack",
        timeout=timeout,
    )


class LiberoAdapter(EnvironmentWorker):
    def __init__(
        self,
        *,
        python,
        task,
        gpu,
        log_path,
        size=224,
        timeout=150,
        host=None,
        root=None,
        metrics=None,
        execution=None,
        renderer=None,
        render_only=False,
    ):
        if renderer is not None and render_only:
            raise ValueError("A renderer cannot delegate its own cameras")
        self.task = task
        self.execution = Execution.parse(execution)
        self.renderer = renderer
        self._images = None
        role = "renderer" if render_only else ("physics" if renderer is not None else "local")
        target = worker_target(python, root=root, host=host, timeout=timeout)
        super().__init__(
            "recipes.libero.worker:environment",
            0,
            int(gpu),
            target,
            log_path,
            kwargs=dict(task=task, size=size, execution=asdict(self.execution), role=role),
            metrics=metrics,
        )
        if renderer is not None:
            # This composed adapter, unlike its headless component, returns images.
            self.capabilities = replace(
                self.capabilities,
                metadata={
                    **self.capabilities.metadata,
                    "deterministic_images": True,
                    "scheduled_render": True,
                },
            )

    def _complete(self, observation, view):
        if self.renderer is None or view != "full":
            return observation
        if self._images is None:
            state = self.snapshot()
            try:
                result = self.renderer(state, key=digest(self.contract))
            except (ConnectionError, EOFError, TimeoutError) as error:
                # Action delivery is known. A dead camera service must not
                # trigger recovery and replay of an already healthy simulator.
                raise RuntimeError("Camera service failed after simulator advancement") from error
            obs = result["observation"]
            if (
                result["digest"] != digest(state)
                or not isinstance(obs.get("images"), dict)
                or ("cameras" in self.contract and set(obs["images"]) != set(self.contract["cameras"]))
                or digest({k: v for k, v in obs.items() if k != "images"}) != digest(observation)
            ):
                raise ValueError("Renderer returned a different simulator state or observation")
            images = obs["images"]
            if self.execution.cache_render:
                self._images = dict(images)
        else:
            images = self._images
        return dict(observation, images=dict(images))

    def reset(self, seed, options=None):
        self._images = None
        return self._complete(super().reset(seed, options), (options or {}).get(RESET_VIEW, "full"))

    def step(self, action):
        self._images = None
        result = super().step(action)
        return self._complete(result, "full" if result["terminated"] else requested_view(action))

    def observe(self):
        return self._complete(super().observe(), "full")

    def _install(self, method, state):
        self._images = None
        receipt = method(state)
        if (
            not isinstance(receipt, dict)
            or receipt.get("verified") is not True
            or receipt.get("digest") != digest(state)
        ):
            self.close()
            raise ValueError("LIBERO integration state changed at restore")
        return receipt

    def restore(self, state):
        return self._install(super().restore, state)

    def restore_terminal(self, state):
        return self._install(super().restore_terminal, state)
