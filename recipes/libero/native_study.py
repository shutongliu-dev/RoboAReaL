"""Run a paired native LIBERO study on one host.

The default is a preflight. Use --status to inspect progress without probing GPUs.
Repeat --run to resume from the receipts, ledgers and evaluation panels."""

import argparse
import hashlib
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

from examples.blackbox_agent.clients import LAUNCH_NAMES
from examples.blackbox_agent.libero_transfer import BowlTransfer
from roboareal.backends.journal import RunJournal, read_json
from roboareal.backends.publication import store_json
from roboareal.inference.draws import schedule
from roboareal.inference.launch import distributed_launch_keys
from roboareal.rollout.cluster_report import cluster_report
from roboareal.metrics import device_samples
from roboareal.rollout.ledger import launches
from roboareal.rollout.panel_audit import finalize_panel, inspect_panel
from roboareal.rollout.policies import NATIVE_PANEL, published_policies
from roboareal.rollout.training_report import load_trial, shortfall, summarize_trial
from roboareal.rollout.trial import RECEIPT, differences, read_trial, source_digest
from roboareal.rollout.trial_compare import compare_trials
from roboareal.states import digest

from . import devices
from .execution_study import job_templates
from .native_inputs import fingerprint_inputs

ROOT = Path(__file__).resolve().parents[2]
CLI = ("-m", "roboareal.cli")
SCHEMA = 1
PROFILES = (1, 2, 4, 6, 7)
TRIALS = Path("areal/robot/robo_libero")
# Give the driver time to reclaim the previous stage's memory before the one check.
SETTLE_S = 15
_TRAINING = ("areal", "sglang", "sgl_kernel", "torch", "transformers", "peft")
_SERVING = ("vllm", "torch", "transformers", "safetensors", "h5py", "msgpack")
_INPUTS = ("LIBERO_DATA", "LIBERO_PYTHON", "URA_ROOT", "URA_PYTHON", "QWEN_CLI", "NODE_BIN")
_PLACEMENT = ("scheduler", "nodes", "gpus_per_node", "allocated_gpus", "actor", "rollout")
_PROBE = """
import hashlib, json, platform, sys
from importlib.metadata import PackageNotFoundError, version
from importlib.util import find_spec
from pathlib import Path
import roboareal
def installed(name):
    try:
        return version("sglang-kernel" if name == "sgl_kernel" else name)
    except PackageNotFoundError:
        # AReaL is often a source checkout on PYTHONPATH without dist-info.
        if name == "areal" and (spec := find_spec(name)) and spec.origin:
            root = Path(spec.origin).parent
            fingerprint = hashlib.sha256()
            for module in sorted(root.rglob("*.py")):
                fingerprint.update(module.relative_to(root).as_posix().encode() + bytes(1))
                fingerprint.update(hashlib.sha256(module.read_bytes()).digest())
            return "source:" + fingerprint.hexdigest()
        return None
versions = {n: installed(n) for n in sys.argv[1:]}
if "sglang" in versions:
    for name in ("apache-tvm-ffi", "nvidia-cutlass-dsl", "tilelang", "flash-linear-attention", "triton", "torch-memory-saver"):
        versions[name] = installed(name)
print(json.dumps(dict(prefix=sys.prefix, source=roboareal.__file__, missing=[n for n in sys.argv[1:] if not find_spec(n)],
                      versions=dict(versions, python=platform.python_version()))))
"""


@dataclass(frozen=True)
class Stage:
    """One training budget with the held-out panel of its archived policies."""

    robot: str
    updates: int
    steps: tuple[int, ...]
    seeds: tuple[int, ...]
    resumable: bool = True


STAGES = dict(
    # At lag one both of the first two updates can consume revision zero.
    # Require a later policy in training before starting the paired runs.
    smoke=Stage("libero-robot.json", 3, (0, 3), (16,), resumable=False),
    reference=Stage("libero-reference.json", 32, (0, 12, 24, 32), tuple(range(16, 50))),
    integrated=Stage("libero-robot.json", 32, (0, 12, 24, 32), tuple(range(16, 50))),
)
ARMS = ("reference", "integrated")


class StudyError(RuntimeError):
    """The study cannot continue. Completed stages stay valid."""


def _arms(plan):
    """The launch order can change. Ratio direction always follows ARMS."""
    first = plan.get("integrated_first", False)
    if type(first) is not bool:
        raise StudyError("Invalid study arm order")
    return ARMS[::-1] if first else ARMS


def _stage_order(plan):
    yield "train", "smoke"
    yield "evaluate", "smoke"
    for action in ("train", "evaluate"):
        for arm in _arms(plan):
            yield action, arm


class Interrupted(StudyError):
    def __init__(self, signum, name):
        super().__init__(
            f"{signal.Signals(signum).name} during {name}. The stage has exited. "
            "Repeat the same command to continue"
        )
        self.status = 128 + signum


@dataclass(frozen=True)
class Status:
    """absent, running, resumable, recoverable (offline), complete or unusable."""

    state: str
    reasons: tuple[str, ...] = ()

    def __str__(self):
        return self.state + (f" ({'; '.join(self.reasons)})" if self.reasons else "")


def _adapter():
    options = job_templates()["reference"]["options"]["adapter_options"]
    return BowlTransfer(None, options)


def _attempts(root, kind):
    pattern = re.compile(rf"{kind}-([1-9]\d*)")
    found = [
        (int(match[1]), path)
        for path in (root / TRIALS).glob(f"{kind}-*")
        if (match := pattern.fullmatch(path.name))
    ]
    return [path for _, path in sorted(found)]


def _current(root, kind):
    return next(reversed(_attempts(root, kind)), root / TRIALS / f"{kind}-1")


def _panel(root, trial):
    return root / "panels" / trial.name


def _running(path):
    """Whether a live controller or evaluator holds this directory's lock."""
    # A status reader must not create a lock or require write access. Multiple
    # readers can inspect the lock together without counting each other as jobs.
    import fcntl

    try:
        with (path / ".controller.lock").open("rb") as lock:
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
            return False
    except FileNotFoundError:
        return False
    except BlockingIOError:
        return True


def _gate(path, kind, plan, trial, training):
    """What a finished trial still lacks to support the study. Empty means it passed."""
    stage, expected = STAGES[kind], plan["stages"][kind]
    reasons = shortfall(training, stage.updates)
    if training["updates"] > stage.updates:
        reasons.append(f"{training['updates']} updates exceed the budget of {stage.updates}")
    weights = [trial.initial_sha256, *(update.weight_sha256 for update in trial.updates)]
    if len(set(weights)) != len(weights):
        reasons.append("an update did not change the weights")
    try:
        published_policies(path, trial)
    except ValueError as error:
        reasons.append(str(error))
    report = cluster_report(path)
    # A smoke run is cheap to repeat, so any irregularity fails it. The arms rely
    # on the ledgers, which cover every group that was trained.
    if not stage.resumable and (
        training["unpublished_steps"]
        or report["overall"]["malformed_receipts"]
        or report["sampled_groups"]["inconsistent"]
    ):
        reasons.append("unpublished steps, or malformed or inconsistent episode receipts")
    if not any(update.revision - 1 - lag > 0 for update in trial.updates for lag in update.lags):
        reasons.append("no optimizer step consumed rollouts from an updated policy")
    if silent := sorted(
        agent for agent in _adapter().agents if LAUNCH_NAMES[agent] not in report["by_agent"]
    ):
        reasons.append(f"no scored episodes from {', '.join(silent)}")
    rendered = {gpu for worker in report["workers"].values() for gpu in worker["render_gpus"]}
    selected = {gpu["index"] for gpu in plan["gpus"]}
    if not rendered <= selected or len(rendered) != expected["rollout_gpus"]:
        reasons.append(
            f"episodes ran on GPUs {sorted(rendered)}, expected {expected['rollout_gpus']} of {sorted(selected)}"
        )
    return reasons


def inspect_trial(path, kind, plan):
    """Classify one training attempt from its records."""
    stage, expected = STAGES[kind], plan["stages"][kind]
    if _running(path):
        return Status("running")
    if not (path / RECEIPT).is_file():
        if path.is_dir() and any(p.name != ".controller.lock" for p in path.iterdir()):
            return Status("unusable", ("files without a receipt",))
        return Status("absent")
    record = read_trial(path)
    if (record["experiment_sha256"], record["treatment"]["arm"], record["source_sha256"]) != (
        expected["experiment_sha256"],
        expected["optimizations"]["arm"],
        plan["source_sha256"],
    ):
        raise StudyError(f"{path.name} records another experiment, simulator arm or RoboAReaL source")
    trial = load_trial(path)
    training = summarize_trial(trial)
    if training is None:
        return Status("unusable", ("the controller died before its first record",))
    placement = {key: expected[key] for key in _PLACEMENT}
    reasons = []
    if any(
        {key: launch["deployment"][key] for key in _PLACEMENT} != placement
        or launch["source_sha256"] != plan["source_sha256"]
        for launch in trial.launches
    ):
        reasons.append("a launch used another placement or RoboAReaL source")
    if any(launch["status"] == "running_or_killed" for launch in trial.launches):
        reasons.append("a launch was killed, so its duration and GPU cost are unknown")
    if not training["verified"]:
        reasons.append("inconsistent records " + ", ".join(sorted(training["problems"])))
    if reasons:
        return Status("unusable", tuple(reasons))
    last = trial.launches[-1]
    if last["status"] == "failed":
        return Status(
            "resumable" if stage.resumable else "unusable",
            (f"{training['updates']} of {stage.updates} updates, stopped by {last['error']}",),
        )
    reasons = _gate(path, kind, plan, trial, training)
    return Status("unusable" if reasons else "complete", tuple(reasons))


def inspect_evaluation(panel, trial, kind, plan):
    """Classify one held-out panel after matching it to the trial's published policies."""
    if _running(panel):
        return Status("running")
    if not (panel / "evaluation-plan.json").is_file():
        return Status("absent")
    stage, saved = STAGES[kind], read_json(panel / "evaluation-plan.json")
    policies = published_policies(trial, load_trial(trial))
    expected = dict(
        steps=list(stage.steps),
        digests=[policies[step]["weight_sha256"] for step in stage.steps],
        tasks=_adapter().evaluation_tasks(stage.seeds),
        sampling=plan["sampling"],
        initial_launch=launches(trial)[0],
        native_panel=NATIVE_PANEL,
    )
    if changed := [key for key, value in expected.items() if saved.get(key) != value]:
        raise StudyError(
            f"Panel {panel.name} does not belong to this trial and schedule: {', '.join(changed)}"
        )
    report = inspect_panel(panel)
    if report["complete"]:
        return Status("complete")
    if report["can_finalize"]:
        return Status("recoverable")
    if report["summaries"] in ("invalid", "unexpected") or any(
        row["invalid"] or row["extra_case_files"] or row["episode_conflicts"] or row["summary"] == "mismatch"
        for row in report["steps"]
    ):
        return Status("unusable", ("damaged or conflicting cases, see roboareal panel-status",))
    return Status(
        "resumable",
        (
            f"{sum(row['valid_cases'] for row in report['steps'])} of "
            f"{len(stage.steps) * report['cases_per_step']} cases",
        ),
    )


def settle_evaluation(panel, trial, kind, plan):
    """Restore scores that an interrupted evaluator had already written, then classify."""
    status = inspect_evaluation(panel, trial, kind, plan)
    if status.state != "recoverable":
        return status
    finalize_panel(panel)
    return inspect_evaluation(panel, trial, kind, plan)


def _counts(root, trial, kind, action):
    """Count published updates and validated cases."""
    stage = STAGES[kind]
    if action == "train":
        training = summarize_trial(load_trial(trial)) or {}
        details = {
            key: training[key]
            for key in ("trained_episodes", "trained_tokens", "policy_lag", "settled_groups", "failure_types")
            if key in training
        }
        return dict(updates=training.get("updates", 0), planned_updates=stage.updates, **details)
    panel = _panel(root, trial)
    total = len(stage.steps) * len(stage.seeds) * len(_adapter().agents)
    if not (panel / "evaluation-plan.json").is_file():
        return dict(valid_cases=0, planned_cases=total, steps=[])
    rows = inspect_panel(panel)["steps"]
    steps = [
        dict(
            step=row["step"],
            valid_cases=row["valid_cases"],
            unresolved=row["failures"]["unresolved"],
            recovered=row["failures"]["recovered"],
            invalid=len(row["invalid"]),
        )
        for row in rows
    ]
    return dict(valid_cases=sum(row["valid_cases"] for row in rows), planned_cases=total, steps=steps)


def progress(root, plan, *, details=False):
    """The state of every stage in order, up to the first one that is not complete."""
    rows = []
    for action, kind in _stage_order(plan):
        trial = _current(root, kind)
        status = (
            inspect_trial(trial, kind, plan)
            if action == "train"
            else inspect_evaluation(_panel(root, trial), trial, kind, plan)
        )
        rows.append(dict(stage=f"{action} {trial.name}", status=str(status)))
        if details:
            rows[-1].update(state=status.state, **_counts(root, trial, kind, action))
        if status.state != "complete":
            break
    return rows


def status_snapshot(root):
    """Inspect progress without finalizing panels or publishing results."""
    plan = load_study(root)
    rows = progress(root, plan, details=True)
    return dict(
        training_seed=plan["training_seed"],
        gpus=len(plan["gpus"]),
        arm_order=list(_arms(plan)),
        prox_logp_method=plan.get("prox_logp_method"),
        frozen_inputs=plan.get("frozen_inputs"),
        pack_prefix_calls=plan.get("pack_prefix_calls", False),
        profile_gpus=plan.get("profile_gpus", False),
        source_sha256=plan["source_sha256"],
        stages=rows,
        stages_complete=all(row["state"] == "complete" for row in rows),
        comparison_saved=(root / "comparison.json").is_file(),
    )


def load_study(root):
    path = root / "study.json"
    if not path.is_file():
        raise StudyError(f"{root} holds no study")
    plan = read_json(path)
    if plan.get("schema") != SCHEMA:
        raise StudyError("Unsupported study receipt")
    return plan


def report(root):
    """Verify every stage offline, then compare the arms. Writes comparison.json once."""
    plan = load_study(root)
    trials = {kind: _current(root, kind) for kind in STAGES}
    for action, kind in _stage_order(plan):
        trial = trials[kind]
        status = (
            inspect_trial(trial, kind, plan)
            if action == "train"
            else settle_evaluation(_panel(root, trial), trial, kind, plan)
        )
        if status.state != "complete":
            raise StudyError(f"The study is incomplete: {action} {trial.name} is {status}")
    left, right = (trials[arm] for arm in ARMS)
    result = compare_trials(
        left,
        right,
        reference_panels=[_panel(root, left)],
        candidate_panels=[_panel(root, right)],
        target_hits=plan["target_hits"],
    )
    # Discarded attempts are part of the result. They were paid for and not chosen.
    unused = sorted(path.name for kind in STAGES for path in _attempts(root, kind)[:-1])
    result = json.loads(
        json.dumps(
            dict(
                study=dict(
                    training_seed=plan["training_seed"],
                    gpus=[gpu["name"] for gpu in plan["gpus"]],
                    order=[trials[arm].name for arm in _arms(plan)],
                    discarded_attempts=unused,
                ),
                **result,
            ),
            allow_nan=False,
        )
    )
    # Older immutable reports predate this setting and must remain reproducible.
    for key in ("prox_logp_method", "frozen_inputs", "pack_prefix_calls", "profile_gpus", "external_inputs"):
        if key in plan:
            result["study"][key] = plan[key]
    path = root / "comparison.json"
    if not path.exists():
        store_json(path, result, immutable=True)
    elif read_json(path) != result:
        raise StudyError("comparison.json no longer matches the records it was computed from")
    return result


def foreground(command, env, name, locks=()):
    """Run one stage to its end. Turn any stop request into a single Ctrl-C for it.

    ``subprocess.run`` kills its child a quarter of a second after Ctrl-C. A native
    controller killed that way leaves workers on the GPUs and no terminal record,
    which voids the timing of its trial. The stage gets its own session, so that
    the terminal cannot interrupt it a second time during cleanup.
    """
    process, requested, sent = None, None, False

    def forward():
        nonlocal sent
        if process is not None and not sent and process.poll() is None:
            sent = True
            process.send_signal(signal.SIGINT)

    def stop(signum, frame):
        nonlocal requested
        requested = requested or signum
        forward()
        # print() is not reentrant inside a handler.
        os.write(2, f"\nStopping {name}. Waiting for it to release its GPUs.\n".encode())

    # A handler rather than SIG_IGN also restores the default action in the stage,
    # which a background shell would otherwise start with SIGINT ignored.
    handled = [
        s
        for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)
        if s != signal.SIGHUP or signal.getsignal(s) != signal.SIG_IGN
    ]
    previous = {signum: signal.signal(signum, stop) for signum in handled}
    try:
        if requested is None:
            process = subprocess.Popen(
                command, env=env, stdin=subprocess.DEVNULL, stdout=2, start_new_session=True, pass_fds=locks
            )
            if requested is not None:
                forward()
            process.wait()
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)
    if requested is not None:
        raise Interrupted(requested, name)
    if process.returncode:
        raise StudyError(
            f"{name} exited with status {process.returncode}. Fix the cause, then repeat the same command"
        )


class Study:
    """The explicit choices of one study and the commands that carry it out."""

    def __init__(
        self,
        root,
        gpus,
        *,
        eval_python=None,
        training_seed=812,
        sampling_seed=731,
        target_hits=42,
        port=29992,
        reuse_train_logp=False,
        frozen_inputs=False,
        integrated_first=False,
        pack_prefix_calls=False,
        profile_gpus=False,
    ):
        self.root = Path(root).resolve()
        self.indices = devices.select(gpus, os.environ.get("CUDA_VISIBLE_DEVICES"))
        if len(gpus) not in PROFILES:
            raise StudyError(
                f"Select 1, 2, 4, 6 or 7 GPUs for the single-host profiles, received {len(gpus)}"
            )
        cases = len(STAGES["reference"].seeds) * len(_adapter().agents)
        if not 1 <= target_hits <= cases:
            raise StudyError(f"Use a target from 1 to {cases} successes")
        if not 1 <= port <= 65535:
            raise StudyError("Use an evaluation port from 1 to 65535")
        job_templates(training_seed=training_seed)  # Validates the seed.
        if missing := [
            name for name in ("MODEL", "LIBERO_DATA", "LIBERO_PYTHON") if not os.environ.get(name)
        ]:
            raise StudyError(f"Set {', '.join(missing)}")
        self.eval_python = eval_python or sys.executable
        self.prox_logp_method = "reuse_train_logp" if reuse_train_logp else "recompute"
        self.frozen_inputs = frozen_inputs
        self.pack_prefix_calls = pack_prefix_calls
        self.profile_gpus = profile_gpus
        self.integrated_first = integrated_first
        self.seed, self.sampling, self.target, self.port = (
            training_seed,
            schedule(sampling_seed),
            target_hits,
            port,
        )
        self.config = f"configs/cluster/libero-{len(gpus)}gpu.yaml"
        self.launched = False
        self.runtime_checked = False

    def environment(self, gpus):
        env = dict(os.environ)
        for name in distributed_launch_keys(env):
            del env[name]
        # AReaL starts its workers with python3 from PATH.
        env["PATH"] = os.pathsep.join([str(Path(sys.executable).parent), env.get("PATH", os.defpath)])
        env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(ROOT), env.get("PYTHONPATH")]))
        # Both default to the interpreter of the current process, which differs
        # between training and evaluation.
        env.setdefault("URA_PYTHON", sys.executable)
        env.update(
            AREAL_ROOT=str(self.root / "areal"),
            CUDA_DEVICE_ORDER="PCI_BUS_ID",
            CUDA_VISIBLE_DEVICES=",".join(map(str, gpus)),
        )
        return env

    def train_command(self, kind, trial):
        stage = STAGES[kind]
        recover = ["recover.mode=on", "+recover.freq_steps=1"] if stage.resumable else []
        overrides = [
            f"+actor.{key}=true" for key in ("frozen_inputs", "pack_prefix_calls") if getattr(self, key)
        ]
        return [
            sys.executable,
            *CLI,
            "cluster",
            "--config",
            str(ROOT / self.config),
            f"trial_name={trial}",
            f"seed={self.seed}",
            f"+total_train_steps={stage.updates}",
            f"train_dataset.path={stage.robot}",
            f"actor.prox_logp_method={self.prox_logp_method}",
            *overrides,
            *recover,
        ]

    def evaluate_command(self, kind, trial):
        stage, gpu = STAGES[kind], self.indices[0]
        values = [
            "evaluate",
            self.root / TRIALS / trial,
            "--output",
            self.root / "panels" / trial,
            "--policy-gpu",
            gpu,
            "--render-gpus",
            gpu,
            "--port",
            self.port,
            "--steps",
            *stage.steps,
            "--seeds",
            *stage.seeds,
            "--sampling-seed",
            self.sampling["seed"],
            "--agent-workspace",
            self.root / "cases",
        ]
        return [self.eval_python, *CLI, *map(str, values)]

    def _probe(self, python, modules, label):
        env = self.environment([])
        result = None
        if shutil.which(python, path=env["PATH"]):
            result = subprocess.run(
                [python, "-c", _PROBE, *modules], env=env, stdout=subprocess.PIPE, text=True
            )
        if result is None or result.returncode:
            return None, [f"The {label} interpreter cannot import RoboAReaL from this checkout"]
        found, problems = json.loads(result.stdout.splitlines()[-1]), []
        if Path(found["source"]).resolve() != ROOT / "roboareal/__init__.py":
            problems.append(f"The {label} interpreter imports RoboAReaL from another checkout")
        if found["missing"]:
            problems.append(f"The {label} interpreter lacks {', '.join(found['missing'])}")
        if label == "training" and found["prefix"] != sys.prefix:
            problems.append("python3 on PATH is not the interpreter running this study")
        return found["versions"], problems

    def _server_problems(self, gpus=()):
        # Run once per invocation, including resumes. Recheck package versions
        # at every stage without re-importing the entire stack each time.
        if self.runtime_checked or "sglang" not in _TRAINING:
            return []
        command = ["python3", "-m", "recipes.libero.native_runtime", str(ROOT / self.config)]
        if any(set(gpu.name.split()) & {"H100", "H200", "H800", "GH200", "H20"} for gpu in gpus):
            command.append("--hopper")
        try:
            result = subprocess.run(
                command,
                env=self.environment([]),
                stdout=subprocess.DEVNULL,
                timeout=300,
            )
        except subprocess.TimeoutExpired:
            return ["SGLang import and argument check timed out"]
        if result.returncode:
            return [
                "SGLang runtime check failed. See stderr for scheduler, kernel or argument incompatibilities"
            ]
        self.runtime_checked = True
        return []

    def _resolve(self, kind):
        """Resolve the trial fingerprint with a dry run of the native CLI."""
        command = [*self.train_command(kind, "preview"), "--dry-run"]
        result = subprocess.run(command, env=self.environment([]), stdout=subprocess.PIPE, text=True)
        if result.returncode:
            raise StudyError(f"The {kind} configuration was rejected. See the error above")
        try:
            start = result.stdout.index("{\n")  # AReaL may log to stdout first.
            plan, _ = json.JSONDecoder().raw_decode(result.stdout, start)
            trial, problems = Path(plan.pop("trial")), plan.pop("preflight")
            allocated, arm = plan["allocated_gpus"], plan["optimizations"]["arm"]
        except (KeyError, ValueError) as error:
            raise StudyError("Unexpected output from roboareal cluster --dry-run") from error
        if (
            trial != self.root / TRIALS / "preview"
            or allocated != len(self.indices)
            or arm != ("reference" if kind == "reference" else "integrated")
        ):
            raise StudyError(f"The {kind} configuration resolved to other GPUs, paths or simulator settings")
        if (
            plan["optimizations"].get("frozen_inputs") is not self.frozen_inputs
            or plan["optimizations"].get("pack_prefix_calls") is not self.pack_prefix_calls
            or plan["optimizations"].get("prox_logp_method") != self.prox_logp_method
        ):
            raise StudyError(f"The {kind} configuration resolved to different actor optimizations")
        return plan, problems

    def describe(self, gpus, kinds=tuple(STAGES)):
        """Everything that must stay fixed, and what blocks a launch on this host."""
        env = self.environment([])
        training, blockers = self._probe("python3", _TRAINING, "training")
        serving, problems = self._probe(self.eval_python, _SERVING, "evaluation")
        assets, missing = fingerprint_inputs(env)
        problems.extend(missing)
        files = [
            self.config,
            *(
                f"configs/cluster/{name}"
                for name in ("libero.yaml", "libero-robot.json", "libero-reference.json")
            ),
            "configs/libero-transfer.json",
            "configs/libero-execution.json",
        ]
        if len(self.indices) == 1:
            files.append("configs/cluster/libero-2gpu.yaml")  # parent of the colocated profile
        files += [
            str(p.relative_to(ROOT)) for p in sorted((ROOT / "recipes/libero/native").glob("_chunk*.so"))
        ]
        stages = {}
        if not blockers:
            problems += self._server_problems(gpus)
            for kind in kinds:
                stages[kind], found = self._resolve(kind)
                problems += [problem for problem in found if problem not in problems]
        if set(ARMS) <= stages.keys() and len({stages[arm]["experiment_sha256"] for arm in ARMS}) != 1:
            raise StudyError("The two arms resolve to different experiments")
        plan = dict(
            schema=SCHEMA,
            gpus=[gpu.identity() for gpu in gpus],
            training_seed=self.seed,
            sampling=self.sampling,
            prox_logp_method=self.prox_logp_method,
            frozen_inputs=self.frozen_inputs,
            pack_prefix_calls=self.pack_prefix_calls,
            profile_gpus=self.profile_gpus,
            integrated_first=self.integrated_first,
            target_hits=self.target,
            source_sha256=source_digest(),
            config=self.config,
            files={name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in files},
            # Locations can be private, so only their identity is kept.
            inputs={name: digest(env[name]) if name in env else None for name in _INPUTS},
            external_inputs=assets,
            packages=dict(training=training, evaluation=serving),
            stages=stages,
        )
        return json.loads(json.dumps(plan)), blockers + problems

    def _verify(self, plan, gpus, kinds=()):
        """Refuse a stage if anything has changed since the study began."""
        current, blockers = self.describe(gpus, kinds)
        expected = dict(plan, stages={kind: plan["stages"][kind] for kind in current["stages"]})
        if changed := differences(expected, current):
            raise StudyError(
                f"This is not the recorded study. Changed: {', '.join(changed)}. "
                "Restore them, or start a new study in another directory"
            )
        if blockers:
            raise StudyError("Fix this host first:\n- " + "\n- ".join(blockers))

    def _ready(self, plan, indices, kinds=()):
        """Check GPU availability once before starting the stage."""
        if self.launched:
            time.sleep(SETTLE_S)
        self._verify(plan, devices.inspect(self.indices), kinds)
        if problems := devices.busy(devices.inspect(indices)):
            raise StudyError("; ".join(problems) + ". Nothing was stopped. Continue when these GPUs are free")
        self.launched = True

    def _train(self, kind, plan, locks, replace):
        path = _current(self.root, kind)
        status = inspect_trial(path, kind, plan)
        if kind in replace and status.state != "unusable":
            raise StudyError(f"{path.name} is {status.state}. Only an unusable attempt can be replaced")
        if status.state == "complete":
            return
        if status.state == "running":
            raise StudyError(f"A controller is still running {path.name}")
        if status.state == "unusable":
            if STAGES[kind].resumable and kind not in replace:
                raise StudyError(
                    f"{path.name} is {status}. It cannot support the comparison. To keep it and train "
                    f"this arm again from the start, add --new-attempt {kind}"
                )
            path = path.with_name(f"{kind}-{int(path.name.rpartition('-')[2]) + 1}")
        self._ready(plan, self.indices, (kind,))
        if self.profile_gpus:
            path.parent.mkdir(parents=True, exist_ok=True)
        with device_samples(path.with_suffix(".gpu"), self.indices) if self.profile_gpus else nullcontext():
            foreground(
                self.train_command(kind, path.name),
                self.environment(self.indices),
                f"train {path.name}",
                locks,
            )
        status = inspect_trial(path, kind, plan)
        if status.state != "complete":
            raise StudyError(f"{path.name} did not pass its checks: {status}")

    def _set_aside(self, path):
        target = self.root / "interrupted" / f"{time.time_ns()}-{path.name}"
        target.parent.mkdir(exist_ok=True)
        path.rename(target)
        print(f"Kept interrupted files in {target}", file=sys.stderr)

    def _evaluate(self, kind, plan, locks):
        trial = _current(self.root, kind)
        panel = _panel(self.root, trial)
        status = settle_evaluation(panel, trial, kind, plan)
        if status.state == "complete":
            return
        if status.state in ("running", "unusable"):
            raise StudyError(f"Panel {panel.name} is {status}")
        self._ready(plan, self.indices[:1])
        # The GPU locks prove that no evaluator of this study is alive. A killed
        # one leaves directories that would block every later attempt.
        for stale in sorted((self.root / "cases").glob("case-*")):
            self._set_aside(stale)
        command = self.evaluate_command(kind, trial.name)
        if status.state == "resumable":
            command.append("--resume")
        elif panel.exists():
            self._set_aside(panel)
        foreground(command, self.environment(self.indices[:1]), f"evaluate {trial.name}", locks)
        status = settle_evaluation(panel, trial, kind, plan)
        if status.state != "complete":
            raise StudyError(f"Panel {panel.name} did not pass its checks: {status}")

    def preview(self):
        """Resolve everything and report blockers, without locks, writes or GPU memory."""
        try:
            gpus = devices.inspect(self.indices)
            blockers = devices.busy(gpus)
        except devices.DeviceError as error:
            gpus, blockers = [], [str(error)]
        plan, problems = self.describe(gpus)
        blockers += problems
        stages = []
        if (self.root / "study.json").exists():
            saved = load_study(self.root)
            if changed := differences(saved, plan):
                blockers.append(f"differs from the recorded study in {', '.join(changed)}")
            stages = progress(self.root, saved)
        elif self.root.exists() and any(self.root.iterdir()):
            blockers.append(f"{self.root} is not empty and holds no study")
        commands = [
            self.train_command(kind, f"{kind}-1")
            if action == "train"
            else self.evaluate_command(kind, f"{kind}-1")
            for action, kind in _stage_order(plan)
        ]
        return dict(
            study=str(self.root),
            ready=not blockers,
            blockers=blockers,
            recorded_progress=stages,
            budget={
                kind: dict(
                    updates=stage.updates,
                    trained_episodes=stage.updates * plan["stages"][kind]["samples_per_batch"],
                    held_out_cases=len(stage.steps) * len(stage.seeds) * len(_adapter().agents),
                )
                for kind, stage in STAGES.items()
                if kind in plan["stages"]
            },
            commands=[shlex.join(command) for command in commands],
            plan=plan,
        )

    def run(self, replace=()):
        """Start or continue the study. Returns the verified comparison."""
        gpus = devices.inspect(self.indices)
        with devices.reserve(gpus) as locks:
            receipt = self.root / "study.json"
            fresh = not receipt.exists()
            if fresh:
                if self.root.exists() and any(p.name != ".controller.lock" for p in self.root.iterdir()):
                    raise StudyError(f"{self.root} is not empty and holds no study")
                plan, blockers = self.describe(gpus)
                if blockers := blockers + devices.busy(gpus):
                    raise StudyError("Fix this host first:\n- " + "\n- ".join(blockers))
                self.root.mkdir(parents=True, exist_ok=True)
            with RunJournal(self.root).lock():
                if fresh:
                    store_json(receipt, plan, immutable=True)
                plan = load_study(self.root)
                self._verify(plan, gpus)
                (self.root / "areal/names").mkdir(parents=True, exist_ok=True)
                for action, kind in _stage_order(plan):
                    if action == "train":
                        self._train(kind, plan, locks, replace)
                    else:
                        self._evaluate(kind, plan, locks)
                    print(f"Verified: {action} {_current(self.root, kind).name}", file=sys.stderr, flush=True)
                return report(self.root)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("output", type=Path, help="Study directory, on storage that keeps the checkpoints")
    parser.add_argument(
        "--gpus", type=int, nargs="+", help="One, two, four, six or seven nvidia-smi indices assigned to you"
    )
    parser.add_argument("--eval-python", help="Interpreter with vLLM, if this environment has none")
    parser.add_argument(
        "--profile-gpus", action="store_true", help="Sample allocated GPUs during training only"
    )
    parser.add_argument("--eval-port", type=int, default=29992)
    parser.add_argument("--training-seed", type=int, default=812)
    parser.add_argument("--sampling-seed", type=int, default=731)
    parser.add_argument(
        "--target-hits", type=int, default=42, help="Held-out successes for the time-to-target ratio"
    )
    parser.add_argument(
        "--reuse-train-logp",
        action="store_true",
        help="Use AReaL's training forward for proximal log probabilities in all three training stages",
    )
    parser.add_argument(
        "--frozen-inputs",
        action="store_true",
        help="Remove forced input gradients with non-reentrant LoRA checkpointing in all training stages",
    )
    parser.add_argument(
        "--pack-prefix-calls",
        action="store_true",
        help="Share verified token and image prefixes within each training episode",
    )
    parser.add_argument(
        "--integrated-first",
        action="store_true",
        help="Train and evaluate Integrated before Reference, keeping Reference as the denominator for throughput",
    )
    parser.add_argument(
        "--new-attempt",
        choices=ARMS,
        action="append",
        default=[],
        help="Keep an unusable attempt and train that arm again from update zero",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true", help="Start the study, or continue it. Uses the GPUs")
    mode.add_argument(
        "--status", action="store_true", help="Show progress from local records without GPUs or writes"
    )
    mode.add_argument("--report", action="store_true", help="Verify and compare a finished study offline")
    args = parser.parse_args(argv)
    if bool(args.gpus) == (args.report or args.status):
        parser.error("Specify --gpus, except with --report or --status")
    if (
        args.reuse_train_logp
        or args.frozen_inputs
        or args.integrated_first
        or args.pack_prefix_calls
        or args.profile_gpus
    ) and (args.status or args.report):
        parser.error("Training and order options are for preflight and training only")
    if args.new_attempt and not args.run:
        parser.error("--new-attempt requires --run")
    try:
        if args.status:
            result = status_snapshot(args.output.resolve())
        elif args.report:
            result = report(args.output.resolve())
        else:
            study = Study(
                args.output,
                args.gpus,
                eval_python=args.eval_python,
                training_seed=args.training_seed,
                sampling_seed=args.sampling_seed,
                target_hits=args.target_hits,
                port=args.eval_port,
                reuse_train_logp=args.reuse_train_logp,
                frozen_inputs=args.frozen_inputs,
                pack_prefix_calls=args.pack_prefix_calls,
                profile_gpus=args.profile_gpus,
                integrated_first=args.integrated_first,
            )
            result = study.run(args.new_attempt) if args.run else study.preview()
    except Interrupted as error:
        parser.exit(error.status, f"{error}\n")
    except (StudyError, devices.DeviceError) as error:
        parser.exit(1, f"Study stopped: {error}\n")
    print(json.dumps(result, indent=2, allow_nan=False))
    if result.get("blockers"):
        parser.exit(1, "Not ready to run\n")
    if result.get("withheld"):
        parser.exit(1, f"Ratios withheld: {'; '.join(result['withheld'])}\n")


if __name__ == "__main__":
    main()
