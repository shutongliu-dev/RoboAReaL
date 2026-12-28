"""Robot boundary for AReaL's native inline AgentWorkflow (no trainer imports)."""

import asyncio
import atexit
import json
import os
import secrets
from pathlib import Path
from threading import Lock
from types import SimpleNamespace

from .external import ExternalRollouts, validate_cache_options
from .ledger import WORKER_FILE, Ledger


def validate_robot(robot):
    required = {"groups_per_epoch", "episode_timeout", "turn_limit", "options"}
    optional = {"render_gpu", "libero_arm", "prefetch", "max_failed_groups"}
    if not isinstance(robot, dict) or not required <= robot.keys() or robot.keys() - required - optional:
        raise ValueError(
            "Expected groups_per_epoch, episode_timeout, turn_limit, options and optional render_gpu"
        )
    for key in required - {"options"}:
        if type(robot[key]) is not int or robot[key] <= 0:
            raise ValueError(f"Invalid robot {key}")
    if "max_failed_groups" in robot and (
        "libero_arm" not in robot
        or type(robot["max_failed_groups"]) is not int
        or robot["max_failed_groups"] < 1
    ):
        raise ValueError("max_failed_groups must be a positive integer for a pinned LIBERO workflow")
    if "render_gpu" in robot and (type(robot["render_gpu"]) is not int or robot["render_gpu"] < 0):
        raise ValueError("Expected a nonnegative worker-local render_gpu")
    options = robot["options"]
    if type(robot.get("prefetch", False)) is not bool:
        raise ValueError("prefetch must be a boolean")
    if (
        not isinstance(options, dict)
        or not isinstance(options.get("adapter"), str)
        or options["adapter"].count(":") != 1
    ):
        raise ValueError("Expected options.adapter as module:factory")
    allowed = {
        "adapter",
        "adapter_options",
        "workers_per_gpu",
        "persistent",
        "resources",
        "simulator_recovery",
        "reset_cache_bytes",
        "reset_cache_images",
        "transition_cache_bytes",
        "transition_options",
    }
    if options.keys() - allowed:
        raise ValueError(
            f"Unknown robot options {sorted(options.keys() - allowed)}. Set policy options in AReaL."
        )
    slots = options.get("workers_per_gpu", 1)
    if type(slots) is not int or slots <= 0:
        raise ValueError("workers_per_gpu must be a positive integer")
    validate_cache_options(options)
    if robot.get("prefetch") and not options.get("reset_cache_bytes"):
        raise ValueError("Prefetch requires a reset cache")


def _device(robot):
    if "render_gpu" in robot:
        return robot["render_gpu"]
    # WorkerTarget sets CUDA_VISIBLE_DEVICES itself. Forward the physical ordinal
    # granted on this host, never the controller's ordinal or the global rank.
    device = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0].strip()
    if not device.isdecimal():
        raise ValueError("Need a numeric CUDA_VISIBLE_DEVICES on the rollout worker or explicit render_gpu")
    return int(device)


# AReaL resolves the workflow class for each rollout. Share only simulator
# resources within a worker, never model credentials or an agent session.
_pools = {}
_lock = Lock()


def _release_pool(key):
    with _lock:
        pool = _pools.pop(key, None)
    if pool is not None:
        atexit.unregister(pool.close)
        try:
            pool.close()
        finally:
            if pool.ledger is not None:
                pool.ledger.close()


def _pool(robot, output, engine=None, generation=None):
    device = _device(robot)
    key = os.getpid(), output, device, json.dumps((robot, generation), sort_keys=True, allow_nan=False)
    with _lock:
        if key not in _pools:
            root = Path(output) / secrets.token_hex(16)
            root.mkdir(mode=0o700, parents=True)
            options = dict(robot["options"])
            if robot.get("prefetch"):
                options["reset_prefetch_gpu"] = device
            args = SimpleNamespace(
                output=root,
                backend_options=options,
                render_gpus=[device],
                agent_generation=generation,
                turn_limit=robot["turn_limit"],
                episode_timeout=robot["episode_timeout"],
            )
            # Buffered appends survive a worker crash and add no fsync to a rollout.
            ledger = Ledger(root / WORKER_FILE, "worker", durable=False) if engine is not None else None
            pool = ExternalRollouts(args, None, root / "traces")
            pool.ledger = ledger
            _pools[key] = pool
            atexit.register(pool.close)
            if engine is not None:
                engine.register_destroy_callback(f"robot-pool:{root.name}", lambda: _release_pool(key))
        return _pools[key]


class RobotAgent:
    """AReaL creates the session and calls run once per sample within a task group."""

    def __init__(self, *, robot, output, model_name):
        self.robot, self.output, self.model_name = robot, output, model_name

    async def run(self, data, *, base_url, api_key, **kwargs):
        group = data["robot_group"]
        if type(group) is not int or not 0 <= group < self.robot["groups_per_epoch"]:
            raise ValueError("Invalid robot task index")
        if not base_url or not api_key:
            raise ValueError("Missing native proxy session")
        url = base_url.rstrip("/")
        if not url.endswith("/v1"):
            url += "/v1"

        # Tool serving and subprocess.wait are blocking. Keep AReaL's event
        # loop free to route concurrent generations and serve the other samples.
        def execute():
            pool = _pool(self.robot, self.output)
            return pool.run_proxy_episode(group, url, self.model_name, api_key)

        return await asyncio.to_thread(execute)
