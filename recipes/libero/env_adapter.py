"""Run a stock LIBERO task through the same process backend as a user adapter."""

from pathlib import Path

from roboareal.backends.environment import EnvironmentWorker, WorkerTarget
from roboareal.states import digest


class LiberoAdapter(EnvironmentWorker):
    def __init__(self, *, python, task, gpu, log_path, size=224, timeout=150, host=None, root=None, metrics=None):
        self.task = task
        target = WorkerTarget(str(python), str(root or Path(__file__).resolve().parents[2]),
                              host=host, transport="msgpack", timeout=timeout)
        super().__init__("recipes.libero.worker:environment", 0, int(gpu), target, log_path,
                         kwargs={"task": task, "size": size}, metrics=metrics)

    def restore(self, state):
        receipt = super().restore(state)
        if receipt.get("digest") != digest(state):
            self.close()
            raise ValueError("LIBERO integration state changed at restore")
        return receipt
