"""Identity of one native trial, separated into what must match and what may differ.

``experiment`` decides what is learned: tasks, budget, sampling, optimization and
the base model. ``treatment`` is the simulator arm under study. ``deployment`` is
where it ran. Unlisted settings count as experiment, so a new AReaL option causes
a visible mismatch and never a silent one. Credentials are not recorded.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path

from roboareal.backends.publication import store_json

SCHEMA = 1
RECEIPT = "run.json"
URA_TOOL_SCOPE = "episode_robot_mcp_v1"
# Paths, names, placement, logging and serving capacity do not define the task.
_DEPLOYMENT = re.compile(
    r"(cluster|scheduler|saver|recover|evaluator|stats_logger|perf_tracer|launcher)(\..*)?"
    r"|(.*\.)?(experiment_name|trial_name|fileroot|scheduling_spec|scheduling_strategy|tokenizer_path)(\..*)?"
    r"|(actor|rollout)\.backend|actor\.path|sglang\.model_path|train_dataset\.(path|num_workers)"
    r"|rollout\.(max_concurrent_rollouts|queue_size|setup_timeout|request_timeout|request_retries)"
    r"|sglang\.(mem_fraction_static|max_running_requests|disable_cuda_graph|cuda_graph_bs|max_loaded_loras)(\..*)?"
)
_SECRET = re.compile(r"(^|[._])(api_key|admin_api_key|password|secret|env_vars)([._]|$)", re.I)
_TREATMENT = ("reset_cache_bytes", "reset_cache_images", "transition_cache_bytes", "transition_options")
_MACHINE = {"data", "python", "host", "worker_root"}


def _digest(value) -> str:
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(text.encode()).hexdigest()


def _flatten(value, prefix=""):
    if isinstance(value, dict) and value:
        for key, item in value.items():
            yield from _flatten(item, f"{prefix}.{key}" if prefix else str(key))
    else:
        yield prefix, value


def _stamp(path):
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


@lru_cache(maxsize=256)
def _file_digest(path, stamp):
    """Reuse the preflight read within this controller while the file is unchanged."""
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if _stamp(path) != stamp:
        raise ValueError(f"Model file changed while reading: {path.name}")
    return digest


def model_manifest(path) -> str:
    """Bind the trial to weights, tokenizer, processor and model configuration."""
    root = Path(path)
    config = root / "config.json"
    if not config.is_file():
        raise ValueError(f"MODEL has no config.json: {root}")
    files = {
        p
        for pattern in (
            "*.safetensors",
            "pytorch_model*.bin",
            "*.index.json",
            "*config.json",
            "tokenizer.*",
            "vocab.*",
            "merges.txt",
            "chat_template.jinja",
            "special_tokens_map.json",
            "added_tokens.json",
        )
        for p in root.glob(pattern)
    }
    return _digest({p.name: _file_digest(p, _stamp(p)) for p in sorted(files)})


def source_digest() -> str:
    """Identify the RoboAReaL code, including uncommitted edits."""
    root = Path(__file__).resolve().parents[2]
    digest = hashlib.sha256()
    for package in ("roboareal", "recipes", "examples"):
        for path in sorted((root / package).rglob("*")):
            if path.is_file() and path.suffix in (".py", ".cc", ".h"):
                digest.update(path.relative_to(root).as_posix().encode() + b"\0")
                digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def option_digests(adapter_options: dict, *, libero: bool) -> dict[str, str]:
    """Hash each task option. Adapter options belong to the lab and can be private."""
    skip = _MACHINE | {"execution"} if libero else ()
    return {key: _digest(value) for key, value in adapter_options.items() if key not in skip}


def trial_record(config, robot: dict, plan: dict) -> dict:
    learning = {
        key: value
        for key, value in _flatten(asdict(config))
        if not _DEPLOYMENT.fullmatch(key) and not _SECRET.search(key)
    }
    # Disabled options preserve older experiment identities for manual recovery.
    for key in ("actor.frozen_inputs", "actor.pack_prefix_calls"):
        if learning.get(key) is False:
            del learning[key]
    options = robot["options"]
    adapter = options.get("adapter_options", {})
    treatment = dict(
        arm=robot.get("libero_arm"),
        prefetch=robot.get("prefetch", False),
        **{key: options.get(key) for key in _TREATMENT},
    )
    if "libero_arm" in robot:
        treatment["execution"] = adapter.get("execution", {})
    task = dict(
        adapter=options["adapter"],
        adapter_options=option_digests(adapter, libero="libero_arm" in robot),
        **{key: robot[key] for key in ("groups_per_epoch", "turn_limit", "episode_timeout")},
    )
    if "libero_arm" in robot:
        task["max_failed_groups"] = robot.get("max_failed_groups", 8)
        task["ura_tool_scope"] = URA_TOOL_SCOPE
    experiment = json.loads(
        json.dumps(dict(learning=learning, task=task, model=model_manifest(config.actor.path)), default=str)
    )
    deployment = {
        key: plan[key]
        for key in ("scheduler", "nodes", "gpus_per_node", "allocated_gpus", "actor", "rollout")
    }
    deployment.update(
        max_concurrent_rollouts=config.rollout.max_concurrent_rollouts,
        workers_per_gpu=options.get("workers_per_gpu", 1),
    )
    return dict(
        schema=SCHEMA,
        experiment=experiment,
        experiment_sha256=_digest(experiment),
        treatment=treatment,
        deployment=deployment,
        source_sha256=source_digest(),
    )


def read_trial(root: Path) -> dict:
    record = json.loads((Path(root) / RECEIPT).read_text(encoding="utf-8"))
    if record.get("schema") != SCHEMA or record["experiment_sha256"] != _digest(record["experiment"]):
        raise ValueError("Unsupported or modified trial receipt")
    return record


def differences(left: dict, right: dict) -> list[str]:
    """Names of settings that differ. Values can be private, so they are omitted."""
    a, b = dict(_flatten(left)), dict(_flatten(right))
    return sorted(key for key in a.keys() | b.keys() if a.get(key) != b.get(key) or (key in a) != (key in b))


def check_trial(root: Path, record: dict, *, resume: bool) -> bool:
    """Return whether this is a restart. Never writes, so a dry run can call it."""
    root = Path(root)
    if not (root / RECEIPT).is_file():
        if root.is_dir() and any(p.name != ".controller.lock" for p in root.iterdir()):
            raise ValueError(f"{root} holds a trial without a receipt. Choose a new trial_name")
        return False
    if not resume:
        raise ValueError(
            f"Trial {root.name} already exists. Choose a new trial_name, or enable "
            "recover.mode to continue the same experiment"
        )
    saved = read_trial(root)
    changed = differences(
        {k: saved[k] for k in ("experiment", "treatment")},
        {k: record[k] for k in ("experiment", "treatment")},
    )
    if changed:
        raise ValueError(f"Recovery requires the original experiment. Changed settings: {', '.join(changed)}")
    return True


def claim_trial(root: Path, record: dict, *, resume: bool) -> bool:
    """Bind the directory to this experiment. The caller holds the controller lock."""
    restarted = check_trial(root, record, resume=resume)
    if not restarted:
        store_json(Path(root) / RECEIPT, record, immutable=True)
    return restarted


def supersede_adapters(folder: Path, revision: int) -> list[int]:
    """Set aside digests of revisions that recovery discarded and will train again.

    The interrupted controller may have published past its last recovery point.
    Retraining gives different weights, which the immutable digests must reject
    unless the abandoned ones are moved first.
    """
    moved, archive = [], Path(folder) / f"superseded-{time.time_ns()}"
    for path in sorted(Path(folder).glob("weight_update_v*.robot.json")):
        match = re.fullmatch(r"weight_update_v(\d+)\.robot\.json", path.name)
        if match and int(match[1]) > revision:
            archive.mkdir(exist_ok=True)
            path.rename(archive / path.name)
            moved.append(int(match[1]))
    return sorted(moved)
