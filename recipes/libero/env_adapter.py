"""Gateway adapter for a persistent, single-task LIBERO worker."""

from pathlib import Path

from roboareal.backends.worker import WorkerClient, worker_command
from roboareal.capabilities import CapabilityOffer
from roboareal.states import digest


class LiberoAdapter:
    """One Panda OSC_POSE instance per process, with external action semantics."""

    capabilities = CapabilityOffer(2, frozenset({"snapshot", "restore", "fork", "rng", "controller_state",
                                                "pending_ops", "migrate", "serialize"}),
                                   metadata={"strategy": "integration", "isolated_replay": True})

    def __init__(self, *, python, task, gpu, log_path, size=224, timeout=150, host=None, root=None):
        root = root or Path(__file__).resolve().parents[2]
        self.task = task
        self.contract = None
        self.client = WorkerClient(worker_command(python, root, "recipes.libero.worker", gpu=gpu, host=host,
                                                    arguments=(task, str(size))), log_path, timeout, binary=True)

    def reset(self, seed, options=None):
        if (options or {}).get("task", self.task) != self.task:
            raise ValueError("Mismatched LIBERO profile")
        data = self.client.exchange(dict(op="reset", seed=int(seed), initial=(options or {}).get("initial")))
        self.contract = data.pop("contract")
        return data

    def observe(self):
        return self.client.exchange(dict(op="observe"))

    def step(self, action):
        return self.client.exchange(dict(op="step", actions=action))

    def snapshot(self):
        return self.client.exchange(dict(op="snapshot"))

    def restore(self, state):
        result = self.client.exchange(dict(op="restore", state=state))
        if result["digest"] != digest(state):
            self.close()
            raise ValueError("LIBERO integration state changed at restore")
        self.contract = state["contract"]
        return result

    def close(self):
        self.client.close()
