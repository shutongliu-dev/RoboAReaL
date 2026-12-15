"""Recover one local training controller's committed steps and durable rollout queue."""

import json
import time
from contextlib import contextmanager

from .publication import active_binding, binding_path, read_binding, store_json


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


class RunJournal:
    def __init__(self, root):
        self.root = root
        self.registry = root / "registry"
        self.groups = root / "groups"
        self.checkpoints = root / "checkpoints"

    def begin_attempt(self, launch_id, attempt):
        """Fence elastic retries against a different controller on the same output.

        Called by the primary rank while holding the controller lock. The first
        attempt already passed the explicit resume or exclusive creation check.
        """
        receipt = self.root / ".launch.json"
        if not launch_id or attempt < 0:
            raise ValueError("Invalid launch identity")
        if attempt:
            previous = read_json(receipt)
            if previous["launch_id"] != launch_id or previous["attempt"] >= attempt:
                raise RuntimeError("Another launch owns this run or a stale attempt tried to resume it")
        store_json(receipt, {"launch_id": launch_id, "attempt": attempt})

    def end_launch(self):
        """Explicit manual ownership disallows retries of older attempts."""
        (self.root / ".launch.json").unlink(missing_ok=True)

    @contextmanager
    def lock(self):
        import fcntl

        with (self.root / ".controller.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise RuntimeError(f"A trainer already owns {self.root}") from error
            yield

    def initialize(self, initial, config):
        if self.groups.exists() or self.checkpoints.exists():
            raise ValueError("A run with recorded work has lost its initialization receipt")
        self.registry.mkdir(exist_ok=True)
        binding = binding_path(self.registry, initial["alias"])
        if binding.exists():
            if read_binding(self.registry, initial["alias"]) != initial:
                raise ValueError("Interrupted initialization used a different checkpoint")
        else:
            store_json(binding, initial, immutable=True)
        pointer = self.registry / "active.json"
        if pointer.exists():
            if active_binding(self.registry) != initial:
                raise ValueError("Interrupted initialization has an unexpected active version")
        else:
            store_json(pointer, {"alias": initial["alias"]})
        store_json(self.root / "run.json", {"initial": initial, "configuration": config}, immutable=True)

    def checkpoint(self, revision):
        return self.checkpoints / f"v{revision}"

    def history(self, initial, active):
        updates = []
        committed = set()
        previous = initial
        for revision in range(initial["revision"] + 1, active["revision"] + 1):
            record = read_json(self.checkpoint(revision) / "native-update.json")
            publication = record["publication"]
            successor = publication["active"]
            group = record["group"]
            if (publication["previous"] != previous or successor["revision"] != revision
                    or successor["weight_sha256"] != record["parameter_sha256_after"]
                    or group in committed):
                raise ValueError("Broken checkpoint chain or duplicate committed rollout group")
            committed.add(group)
            updates.append(record)
            previous = successor
        if previous != active:
            raise ValueError("The active policy does not match the checkpoint chain")
        return updates

    def recover(self, configuration):
        run = read_json(self.root / "run.json")
        if run["configuration"] != configuration:
            raise ValueError("Resume requires the same training inputs, environment and budgets")
        active = active_binding(self.registry)
        history = self.history(run["initial"], active)
        # Only the next revision can have reached staging. Archive incomplete
        # exports before starting a fresh inference process from the committed head.
        successor = active["revision"] + 1
        staging = [self.checkpoint(successor), self.registry / "weights" / f"weight_update_v{successor}",
                   binding_path(self.registry, f"roboareal-v{successor}"), self.registry / "updating.json"]
        leftover = [path for path in staging if path.exists()]
        if leftover:
            archive = self.root / "interrupted" / f"v{successor}-{time.time_ns()}"
            archive.mkdir(parents=True)
            for path in leftover:
                path.rename(archive / path.name)
        return run["initial"], active, history

    def backlog(self, committed, revision, max_lag, *, resident_only=False):
        groups = sorted(path for path in self.groups.glob("*") if path.is_dir() and path.name.isdecimal())
        pending = []
        for directory in groups:
            group = int(directory.name)
            if group in committed or not (directory / "admission.json").exists():
                continue
            admission = read_json(directory / "admission.json")
            if (directory / "discard.json").exists() or any(
                path.exists() and not read_json(path)["accepted"]
                for path in (directory / "completion.json", directory / "consumption.json")
            ):
                continue
            if revision - admission["policy"]["revision"] > max_lag:
                store_json(directory / "discard.json", {"reason": "stale_on_resume", "active_revision": revision})
                continue
            if (resident_only and admission["policy"]["revision"] != revision
                    and not (directory / "rollouts.json").exists()):
                store_json(directory / "discard.json", {"reason": "retired_on_resume", "active_revision": revision})
                continue
            pending.append(group)
        return pending, max((int(path.name) for path in groups), default=-1) + 1
