"""Recover one local training controller's committed steps and durable rollout queue."""

import json
from pathlib import Path
import time
from contextlib import contextmanager

from .publication import active_binding, binding_path, read_binding, store_json


# Evaluation and resumed runs choose their own host, devices and ports.
LAUNCH_ONLY = {
    "resume",
    "workers",
    "profile_gpu",
    "parallel_replicas",
    "replica_gpus",
    "policy_gpu",
    "render_gpus",
    "port",
    "memory_fraction",
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


class RunJournal:
    def __init__(self, root):
        self.root = root = Path(root).resolve()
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
            if (
                publication["previous"] != previous
                or successor["revision"] != revision
                or successor["weight_sha256"] != record["parameter_sha256_after"]
                or group in committed
            ):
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
        staging = [
            self.checkpoint(successor),
            self.registry / "weights" / f"weight_update_v{successor}",
            binding_path(self.registry, f"roboareal-v{successor}"),
            self.registry / "updating.json",
        ]
        leftover = [path for path in staging if path.exists()]
        if leftover:
            archive = self.root / "interrupted" / f"v{successor}-{time.time_ns()}"
            archive.mkdir(parents=True)
            for path in leftover:
                path.rename(archive / path.name)
        return run["initial"], active, history

    def verify(self, *, all_versions=False):
        """Audit an immutable committed head, without resuming or loading a trainer."""
        import hashlib
        from .publication import adapter_digest, weight_kind, weight_path
        from ..weights import full_model_digest, optimizer_fingerprints
        from .retention import retirement

        run = read_json(self.root / "run.json")
        initial, active = run["initial"], active_binding(self.registry)
        history = self.history(initial, active)
        checks = history if all_versions else history[-1:]
        if not checks:
            raise ValueError("No committed optimizer step to verify")
        verified, retired = [], []
        for row in checks:
            entry = row["publication"]["active"]
            step = entry["revision"]
            if read_binding(self.registry, entry["alias"]) != entry:
                raise ValueError(f"Registry differs from checkpoint v{step}")
            if retirement(self, row) is not None:
                if step >= active["revision"] - run["configuration"]["max_lag"]:
                    raise ValueError(f"Required checkpoint v{step} was retired")
                retired.append(step)
                continue
            full = weight_kind(entry) == "full"
            directory = self.checkpoint(step) / ("model" if full else "adapter")
            actual = full_model_digest(directory) if full else adapter_digest(directory)
            if actual != entry["weight_sha256"]:
                raise ValueError(f"Weight mismatch at v{step}")
            published = weight_path(entry)
            if published.resolve() != directory.resolve():
                if full or adapter_digest(published) != actual:
                    raise ValueError(f"Serving copy differs at v{step}")
            rng = row.get("rng_sha256")
            if not rng:
                raise ValueError(f"Missing RNG state receipt at v{step}")
            expected = rng if isinstance(rng, list) else [rng]
            world = len(row.get("ranks", [])) or 1
            params = optimizer_fingerprints(directory, parallel=True)
            if (
                len(params) != world + 1
                or len(expected) != world
                or params != row.get("exported_optimizer_sha256")
            ):
                raise ValueError(f"Optimizer, scheduler or rank mismatch at v{step}")
            for rank, want in enumerate(expected):
                with (directory / f"rng-rank-{rank}.pt").open("rb") as stream:
                    if hashlib.file_digest(stream, "sha256").hexdigest() != want:
                        raise ValueError(f"RNG state mismatch for rank {rank} at v{step}")
            verified.append(step)
        return dict(
            revision=active["revision"],
            committed=len(history),
            verified=verified,
            **({"retired": retired} if retired else {}),
            weight_sha256=active["weight_sha256"],
            parameterization=weight_kind(active),
        )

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
                store_json(
                    directory / "discard.json", {"reason": "stale_on_resume", "active_revision": revision}
                )
                continue
            if (
                resident_only
                and admission["policy"]["revision"] != revision
                and not (directory / "rollouts.json").exists()
            ):
                store_json(
                    directory / "discard.json", {"reason": "retired_on_resume", "active_revision": revision}
                )
                continue
            pending.append(group)
        return pending, max((int(path.name) for path in groups), default=-1) + 1
