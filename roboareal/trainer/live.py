"""Rank-zero producer for versioned, pipelined FSDP group updates."""

from argparse import Namespace
import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from copy import copy
import importlib
import time

from roboareal.backends.journal import RunJournal
from roboareal.backends.publication import (
    active_binding,
    binding_path,
    make_binding,
    native_rollout,
    restore_served_binding,
    store_json,
    sync_checkpoint,
    weight_kind,
)
from roboareal.inference.launch import serve_policy
from roboareal.inference.router import ReplicaPool
from roboareal.inference.services import start_together
from roboareal.rollout.groups import RolloutGroups


class LiveGroups:
    """Keep at most one subsequent group in flight. Only rank zero hosts the harness."""

    def __init__(self, cli, entry):
        self.stack = ExitStack()
        self.cli = cli
        self.initial = entry["initial"]
        self.root = cli.output
        self.settings = dict(entry["configuration"])
        self.settings.update(steps=cli.steps, max_lag=1, output=str(self.root))
        self.settings["backend_options"] = dict(self.settings["backend_options"])
        self.settings["backend_options"].pop("router_study", None)

    def start(self):
        self.kind = weight_kind(self.initial)
        if self.kind == "full" and len(self.cli.serve_gpus) != 1:
            raise ValueError("Full-weight in-place publication currently requires one serving replica")
        self.journal = RunJournal(self.root)
        self.stack.enter_context(self.journal.lock())
        self.journal.initialize(self.initial, self.settings)
        self.registry = self.journal.registry
        traces = self.root / "policy-traces"
        traces.mkdir()
        cfg = Namespace(**self.settings)
        cfg.output = self.root
        cfg.render_gpus = self.cli.render_gpus
        cfg.policy_gpu, *cfg.replica_gpus = self.cli.serve_gpus
        cfg.port = self.cli.port
        cfg.memory_fraction = self.cli.memory_fraction
        cfg.workers = len(cfg.render_gpus)
        cfg.processor_cache = cfg.backend_options.get("processor_cache_gb", 0)
        cfg.max_sequences = cfg.backend_options.get("max_sequences", 0)
        self.ports = [cfg.port + i for i in range(len(self.cli.serve_gpus))]
        self.router = cfg.router = ReplicaPool(self.ports)
        module, name = cfg.environment.split(":")
        factory = getattr(importlib.import_module(module), name)
        self.backend = factory(cfg, cfg.deployment, traces)
        contexts = []
        for port, gpu in zip(self.ports, self.cli.serve_gpus, strict=True):
            opts = copy(cfg)
            opts.port, opts.policy_gpu = port, gpu
            logs = self.root / f"service-{gpu}"
            logs.mkdir()
            contexts.append(serve_policy(opts, logs, traces, self.registry, self.initial))
        self.stack.enter_context(start_together(contexts))
        for p in self.ports:
            self.router.admit(p, self.initial["alias"], self.initial["weight_sha256"])
        self.rollout = None
        if self.kind == "full":
            from areal.api.cli_args import InferenceEngineConfig

            engine_config = InferenceEngineConfig(
                backend="vllm:d1",
                experiment_name="roboareal",
                trial_name=self.root.name,
                use_lora=False,
                request_timeout=120,
                request_retries=1,
            )
            self.rollout = self.stack.enter_context(
                native_rollout(
                    f"http://127.0.0.1:{self.ports[0]}",
                    self.registry,
                    engine_config,
                    keep_requests=False,
                    full_weight=True,
                )
            )
            self.rollout.set_version(self.initial["revision"])
        if hasattr(self.backend, "close"):
            self.stack.callback(self.backend.close)
        workers = self.stack.enter_context(
            ThreadPoolExecutor(max_workers=getattr(self.backend, "workers", cfg.workers))
        )
        self.workflow = RolloutGroups(cfg, self.registry, workers, backend=self.backend)
        self.producer = self.stack.enter_context(ThreadPoolExecutor(max_workers=1))
        self.stack.callback(self.workflow.stopping.set)
        self.future = self.producer.submit(self.collect)
        self.in_flight = True

    def close(self):
        self.stack.close()

    def begin_inplace_publish(self, revision):
        """Fence the old full-weight alias before the resident model is overwritten.

        Retiring removes the alias from new leases and waits for leased calls to
        finish. The on-disk updating marker also fences direct recorder requests
        during the broadcast; only the active binding is accepted afterwards.
        """
        old = active_binding(self.registry)
        self.router.retire(old["alias"], old["weight_sha256"])
        store_json(
            self.registry / "updating.json",
            {"previous": old, "target_revision": revision, "started_ns": time.time_ns()},
        )
        return old

    def end_inplace_publish(self):
        (self.registry / "updating.json").unlink(missing_ok=True)

    def collect(self, canary=False):
        async def run():
            while not self.workflow.stopping.is_set():
                result = await self.workflow.arun_episode(None, None)
                if result and result.get("exhausted"):
                    raise RuntimeError("Sampling budget exhausted before the requested updates")
                if result and (canary or self.workflow.accept(result)):
                    return result
            raise RuntimeError("Rollout producer stopped")

        return asyncio.run(run())

    def quiesce(self):
        """Wait for the already-admitted next group before an in-place weight swap.

        LoRA keeps the old adapter resident, so it can keep that group in flight.
        Full weights need every request of the group to finish under the old
        revision before NCCL overwrites the single resident copy.  The completed
        group remains valid for the next training step (lag one).
        """
        if self.kind != "full":
            return None
        if getattr(self, "in_flight", False):
            group = self.future.result()
            self.in_flight = False
            current = active_binding(self.registry)["revision"]
            if group["policy"]["revision"] != current:
                raise RuntimeError("Quiesced group does not match the active weight version")
        return None

    def take(self, step):
        group = self.future.result()
        self.in_flight = False
        decision = self.workflow.check(group, "consumption")
        if not decision["accepted"]:
            raise RuntimeError("Stale group at the training boundary")
        if step + 1 < self.cli.steps:
            self.future = self.producer.submit(self.collect)
            self.in_flight = True
        return dict(
            group=group["group"], lag=decision["lag"], behavior_sha256=group["policy"]["weight_sha256"]
        )

    def publish(self, revision, digest, folder):
        start = time.time_ns()
        old = active_binding(self.registry)
        if old["revision"] + 1 != revision:
            raise ValueError("Non-consecutive distributed publication")
        sync_checkpoint(folder)
        entry = make_binding(f"roboareal-v{revision}", revision, digest, folder)
        store_json(binding_path(self.registry, entry["alias"]), entry, immutable=True)
        for port in self.ports:
            restore_served_binding(f"http://127.0.0.1:{port}", entry)
        for port in self.ports:
            self.router.admit(port, entry["alias"], digest)
        store_json(self.registry / "active.json", {"alias": entry["alias"]})
        return dict(revision=revision, publish_ns=time.time_ns() - start)

    def verify(self):
        result = self.collect(canary=True)
        if result["policy"] != active_binding(self.registry):
            raise RuntimeError("Final policy was not consumed")
        return dict(
            group=result["group"],
            revision=result["policy"]["revision"],
            digest=result["policy"]["weight_sha256"],
            calls=sum(len(r["turns"]) for r in result["episodes"]),
            routing=self.router.services,
        )
