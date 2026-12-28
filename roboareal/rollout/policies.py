"""Archived policies of a native trial, bound to the revisions its ledger published.

AReaL deletes each LoRA directory once the replicas have loaded it. A copy named
by revision and digest lets held-out evaluation serve any published update later,
including after a recovery that trained some revisions again.
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

from roboareal.backends.publication import make_binding, sync_checkpoint, sync_directory

from .ledger import launches
from .training_report import Trial, load_trial
from .trial import URA_TOOL_SCOPE, model_manifest, option_digests, read_trial

FOLDER = "policies"
FILES = ("adapter_config.json", "adapter_model.safetensors")
# Hold the physics and the URA exit condition fixed across training treatments.
NATIVE_PANEL = dict(
    libero_arm="reference",
    stop_ura_on_terminal=True,
    agent_generation="training_limits_v1",
    require_complete_ura_requests=True,
    gdn_prefill_backend="triton",
    ura_tool_scope=URA_TOOL_SCOPE,
)
# Lost worker records hide sampled groups, not which weights were published.
_WORKER_PROBLEMS = {"worker_corrupt_lines", "worker_lost_records", "untraced_groups"}
# Launch settings that evaluation chooses itself, as in legacy run journals.
_LAUNCH_ONLY = {
    "resume",
    "profile_gpu",
    "parallel_replicas",
    "replica_gpus",
    "policy_gpu",
    "render_gpus",
    "port",
    "memory_fraction",
}


def policy_path(root: Path, revision: int, digest: str) -> Path:
    return Path(root) / FOLDER / f"v{revision}-{digest[:16]}"


def archive_policy(root: Path, adapter: Path, revision: int, weight_sha256: str) -> Path:
    """Copy one adapter before AReaL removes it. Idempotent after a restart."""
    target = policy_path(root, revision, weight_sha256)
    if target.is_dir():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    # Never hard link: a restarted export can truncate the transport file in place.
    staging = Path(tempfile.mkdtemp(prefix=".staging-", dir=target.parent))
    try:
        for name in FILES:
            shutil.copyfile(Path(adapter) / name, staging / name)
        sync_checkpoint(staging)
        staging.rename(target)
        sync_directory(target.parent)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return target


def is_native(root: Path) -> bool:
    return bool(launches(root))


def published_policies(root: Path, trial: Trial) -> list[dict]:
    """Bindings in step order. The evaluator verifies their weights before serving."""
    problems = {k: n for k, n in trial.problems.items() if k not in _WORKER_PROBLEMS}
    if not trial.accounting or problems or trial.initial_sha256 is None:
        raise ValueError(f"The trial does not identify its published policies. Problems: {problems}")
    published = [(0, trial.initial_sha256), *((u.revision, u.weight_sha256) for u in trial.updates)]
    bindings = []
    for revision, digest in published:
        path = policy_path(root, revision, digest)
        if not path.is_dir():
            raise ValueError(f"Revision {revision} has no archived adapter")
        bindings.append(make_binding(f"roboareal-v{revision}", revision, digest, path))
    return bindings


def evaluation_run(root: Path) -> tuple[dict, list[dict]]:
    """Serve a trial with the evaluation settings of the single-host LIBERO study.

    Machine paths come from the current environment because receipts omit them.
    The base model and the task options must match those of the trial.
    """
    record = read_trial(root)
    arm, experiment = record["treatment"]["arm"], record["experiment"]
    if arm is None:
        raise ValueError("Held-out evaluation of a native trial requires a LIBERO arm")
    from recipes.libero.execution_study import job_templates
    from roboareal.cli import _expand, job_args

    # The evaluator selects its own devices. These satisfy the job parser.
    templates = job_templates(training_seed=experiment["learning"]["seed"])
    if arm not in templates:
        raise ValueError(f"Unknown LIBERO training arm {arm}")
    job = _expand(
        dict(
            templates[NATIVE_PANEL["libero_arm"]],
            output=str(root),
            actor_gpus=[0],
            inference_gpus=[1],
            render_gpus=[1],
        )
    )
    if model_manifest(job["model"]) != experiment["model"]:
        raise ValueError("MODEL differs from the base model of this trial")
    _, args = job_args(job)
    task = experiment["task"]
    options = option_digests(args.backend_options["adapter_options"], libero=True)
    # Compare task identity independently of the training execution mode.
    trained = {k: v for k, v in task["adapter_options"].items() if k != "stop_ura_on_terminal"}
    if (
        options != trained
        or task["adapter"] != args.backend_options["adapter"]
        or any(task[k] != getattr(args, k) for k in ("turn_limit", "episode_timeout"))
    ):
        raise ValueError("The LIBERO task in this checkout differs from the one this trial was trained on")
    args.backend_options["adapter_options"]["stop_ura_on_terminal"] = NATIVE_PANEL["stop_ura_on_terminal"]
    # On SM90 the vLLM default can build dozens of FlashInfer kernels on first
    # use. Use the same Triton implementation for every native held-out case.
    args.backend_options["chat_options"].extend(
        ["--gdn-prefill-backend", NATIVE_PANEL["gdn_prefill_backend"]]
    )
    learning = experiment["learning"]
    context = learning.get("rollout.agent.engine_max_tokens", args.max_model_len)
    limit = learning.get("gconfig.max_new_tokens", 1024)
    if not 0 < limit < context:
        raise ValueError("Invalid native evaluation token limits")
    args.max_model_len = context
    args.agent_generation = dict(max_new_tokens=limit, context_window=context)
    configuration = {k: v for k, v in vars(args).items() if k not in _LAUNCH_ONLY}
    return dict(configuration, deployment={}), published_policies(root, load_trial(root))
