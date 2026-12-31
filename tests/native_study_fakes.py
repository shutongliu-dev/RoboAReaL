"""Stand-ins for the processes of a native study. Run as a script, never as a test.

``cluster`` and ``evaluate`` write through the real ledger, archive and receipt
code. ``FAKE_SCRIPT`` names a JSON file of failures to inject, keyed by command
and trial, for example ``{"cluster reference-1": "crash"}``. Each is used once.
"""

import argparse
import contextlib
import json
import os
import signal
import sys
import tempfile
import time
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

from examples.blackbox_agent.libero_transfer import BowlTransfer  # noqa: E402
from recipes.libero.execution_study import job_templates  # noqa: E402
from roboareal.backends.journal import RunJournal  # noqa: E402
from roboareal.inference.draws import case_key, draw_seed, schedule  # noqa: E402
from roboareal.rollout.evaluate import summarize  # noqa: E402
from roboareal.rollout.ledger import Ledger, launches  # noqa: E402
from roboareal.rollout.policies import FILES, NATIVE_PANEL, archive_policy, published_policies  # noqa: E402
from roboareal.rollout.training_report import load_trial  # noqa: E402
from roboareal.rollout.trial import _digest, check_trial, claim_trial, source_digest  # noqa: E402

from test_training_ledger import SimulatedTrial  # noqa: E402

PROFILE = {
    1: ("fsdp:d1", "sglang:d1", 1),
    2: ("fsdp:d1", "sglang:d1", 1),
    4: ("fsdp:d1", "sglang:d3", 3),
    6: ("fsdp:d2", "sglang:d4", 4),
    7: ("fsdp:d2", "sglang:d5", 5),
}


def injected(command, name):
    path = Path(os.environ["FAKE_SCRIPT"])
    script = json.loads(path.read_text())
    action = script.pop(f"{command} {name}", None)
    path.write_text(json.dumps(script))
    with path.with_suffix(".log").open("a") as log:
        log.write(json.dumps([command, name, os.environ["CUDA_VISIBLE_DEVICES"], sys.argv[2:]]) + "\n")
    return action


def write(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record))


class Trial(SimulatedTrial):
    """Continue the clock, group identities and weights across processes."""

    def __init__(self, root, deployment, source, salt):
        super().__init__(root, batch=8, gpus=deployment["allocated_gpus"])
        self.deployment, self.source, self.salt = deployment, source, salt
        count = len(launches(self.root))
        self.now += count * 10**13
        self.next = count * 10**6

    def launch(self, recovered=None):
        real = Ledger

        def ledger(path, role, **header):
            if role == "controller":
                header.update(self.deployment, source_sha256=self.source)
            return real(path, role, **header)

        with patch("test_training_ledger.Ledger", side_effect=ledger):
            super().launch(recovered)
        self.weights.update({r: f"{r + self.salt:064x}" for r in range(1, (recovered or 0) + 1)})

    def archive(self, revision):
        with tempfile.TemporaryDirectory() as tmp:
            for name in FILES:
                Path(tmp, name).write_text(self.weights[revision])
            archive_policy(self.root, Path(tmp), revision, self.weights[revision])


def cluster(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args(argv)
    options = dict(item.lstrip("+").split("=", 1) for item in args.overrides)
    name, budget = options["trial_name"], int(options["total_train_steps"])
    arm = json.loads((args.config.parent / options["train_dataset.path"]).read_text())["libero_arm"]
    gpus = int(args.config.stem[-4])
    actor, rollout, replicas = PROFILE[gpus]
    deployment = dict(
        scheduler="local", nodes=1, gpus_per_node=gpus, allocated_gpus=gpus, actor=actor, rollout=rollout
    )
    experiment = dict(
        learning=dict(seed=int(options["seed"]), total_train_steps=budget),
        model=Path(os.environ["MODEL"], "config.json").read_text(),
    )
    record = dict(
        schema=1,
        experiment=experiment,
        experiment_sha256=_digest(experiment),
        treatment=dict(arm=arm),
        deployment=deployment,
        source_sha256=source_digest(),
    )
    root = Path(os.environ["AREAL_ROOT"]) / "robot/robo_libero" / name
    out = sys.stdout if args.dry_run else open(os.devnull, "w")
    print("(AReaL) a log line before the plan", file=out)
    optimizations = dict(
        arm=arm,
        frozen_inputs=options.get("actor.frozen_inputs") == "true",
        pack_prefix_calls=options.get("actor.pack_prefix_calls") == "true",
        prox_logp_method=options["actor.prox_logp_method"],
    )
    print(
        json.dumps(
            dict(
                deployment,
                rollout_gpus=replicas,
                samples_per_batch=24,
                optimizations=optimizations,
                trial=str(root),
                experiment_sha256=record["experiment_sha256"],
                preflight=[],
            ),
            indent=2,
        ),
        file=out,
    )
    resume = options.get("recover.mode") == "on"
    check_trial(root, record, resume=resume)
    if args.dry_run:
        assert os.environ["CUDA_VISIBLE_DEVICES"] == "", "A dry run must not see any GPU"
        return
    devices = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    assert len(devices) == gpus
    action = injected("cluster", name)
    root.mkdir(parents=True, exist_ok=True)
    with RunJournal(root).lock():
        restarted = claim_trial(root, record, resume=resume)
        done = len(load_trial(root).updates) if restarted else 0
        trial = Trial(root, deployment, record["source_sha256"], salt=1000 if arm == "integrated" else 0)
        trial.launch(recovered=done if restarted else None)
        trial.archive(0)
        if action == "drift":
            Path(os.environ["MODEL"], "config.json").write_text('{"changed": 1}')
        try:
            for version in range(done, budget):
                if action and action != "drift" and version == done + 1:
                    fail(action, trial)
                trial.update(version, salt=trial.salt)
                trial.archive(version + 1)
            episodes(root, trial, devices[-replicas:], action)
        except BaseException as error:
            time.sleep(0.6)  # Longer than subprocess.run would wait after Ctrl-C.
            trial.finish("failed", error=type(error).__name__)
            raise
        trial.finish()


def fail(action, trial):
    if action == "hang":
        write(Path(os.environ["FAKE_SCRIPT"]).with_suffix(".ready"), os.getpid())
        time.sleep(60)
    elif action == "kill":
        os.kill(os.getpid(), signal.SIGKILL)
    elif action == "stale":
        trial.weights[1] = "f" * 64  # A replica kept serving another policy.
    elif action == "crash":
        raise RuntimeError("private detail")


def episodes(root, trial, devices, action):
    for worker, gpu in enumerate(devices):
        agents = ("ura", "qwen-code") if action != "silent" else ("ura", "ura")
        for index, agent in enumerate(agents):
            for sample in range(3):
                write(
                    root / f"{worker + 1:032x}" / f"{index * 3 + sample + 1:032x}" / "episode.json",
                    dict(
                        task=dict(agent=agent),
                        agent="ura-codex" if agent == "ura" else agent,
                        reward=float(sample == 0),
                        metrics=dict(success=sample == 0),
                        slot=sample,
                        render_gpu=int(gpu),
                        policy=dict(revision=0, weight_sha256=trial.weights[0]),
                        dispatch=dict(id=f"{worker * 2 + index + 1:032x}", size=3, sample=sample),
                    ),
                )


def evaluate(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--agent-workspace", type=Path)
    parser.add_argument("--resume", action="store_true")
    for name in ("--policy-gpu", "--port", "--sampling-seed"):
        parser.add_argument(name, type=int)
    for name in ("--render-gpus", "--steps", "--seeds"):
        parser.add_argument(name, type=int, nargs="+")
    args = parser.parse_args(argv)
    assert os.environ["CUDA_VISIBLE_DEVICES"] == str(args.policy_gpu)
    action = injected("evaluate", args.run.name)
    args.output.mkdir(parents=True, exist_ok=args.resume)
    if action == "early":
        raise RuntimeError("before the evaluation plan")
    if not (args.resume and (args.output / "evaluation-plan.json").is_file()) and args.resume:
        raise ValueError("Resume requires an existing evaluation directory")
    args.agent_workspace.mkdir(exist_ok=True)
    if list(args.agent_workspace.iterdir()):
        raise FileExistsError("Busy or stale workspace")
    policies = published_policies(args.run, load_trial(args.run))
    options = job_templates()["reference"]["options"]["adapter_options"]
    tasks, sampling = BowlTransfer(None, options).evaluation_tasks(args.seeds), schedule(args.sampling_seed)
    digests = [policies[step]["weight_sha256"] for step in args.steps]
    with RunJournal(args.output).lock():
        write(
            args.output / "evaluation-plan.json",
            dict(
                source=str(args.run),
                steps=args.steps,
                digests=digests,
                tasks=tasks,
                sampling=sampling,
                initial_launch=launches(args.run)[0],
                agent_workspace=str(args.agent_workspace),
                native_panel=NATIVE_PANEL,
            ),
        )
        entries = []
        for step, weight in zip(args.steps, digests, strict=True):
            rows = []
            for i, task in enumerate(tasks):
                if action in ("cases", "abandon") and i == len(tasks) // 2:
                    if action == "abandon":  # SIGKILL leaves the fenced workspace of a live case.
                        (args.agent_workspace / "case-0").mkdir()
                        os.kill(os.getpid(), signal.SIGKILL)
                    raise RuntimeError("Incomplete evaluation cases")
                key = case_key(sampling, task)
                row = dict(
                    agent=task["agent"],
                    task=task,
                    digest=weight,
                    episode=f"{args.run.name}-{step}-{i}",
                    success=i < 4 + step,
                    reward=float(i < 4 + step),
                    calls=1,
                    tools=[],
                    images=2,
                    truncated=False,
                    sampling=dict(
                        case_key=key, draws=[dict(seed=draw_seed(key, 0), prompt="a" * 64, reply="b" * 64)]
                    ),
                )
                write(args.output / f"step-{step}/case-{i:05}.json", row)
                rows.append(row)
            entries.append(dict(step=step, digest=weight, **summarize(rows)))
        if action != "summary":
            write(args.output / "evaluation.json", entries)


# Queried several times per stage, so it starts without this module's imports.
SMI = """#!{python} -IS
import json, os, sys
state = json.load(open(os.environ["FAKE_SMI"]))
if "error" in state:
    print(state["error"])
    sys.exit(9)
for index in range(8):
    uuid = "GPU-%s-%d" % (state["host"], index)
    if sys.argv[1].startswith("--query-compute-apps"):
        for pid in state.get("pids", {{}}).get(str(index), []):
            print(uuid, pid, sep=", ")
    else:
        print(index, uuid, "Fake H100", "550.1", state.get("used", {{}}).get(str(index), 4), sep=", ")
"""


@contextlib.contextmanager
def boundaries(locks):
    """Replace only the commands, package names, waits and budget of the study."""
    from recipes.libero import devices, native_study

    stages = {
        name: stage
        if name == "smoke"
        else replace(stage, updates=6, steps=(0, 2, 4, 6), seeds=tuple(range(16, 22)))
        for name, stage in native_study.STAGES.items()
    }
    with (
        patch.object(native_study, "fingerprint_inputs", return_value=({"demonstrations": "a" * 64}, [])),
        patch.object(native_study, "CLI", (__file__,)),
        patch.object(native_study, "_TRAINING", ("json",)),
        patch.object(native_study, "_SERVING", ("json",)),
        patch.object(native_study, "SETTLE_S", 0),
        patch.object(native_study, "STAGES", stages),
        patch.object(devices, "LOCKS", Path(locks)),
    ):
        yield native_study


def study(argv):
    with boundaries(argv[0]) as module:
        module.main(argv[1:])


if __name__ == "__main__":
    os.fsync = lambda fd: None  # These tests kill processes, not the host.
    dict(cluster=cluster, evaluate=evaluate, study=study)[sys.argv[1]](sys.argv[2:])
