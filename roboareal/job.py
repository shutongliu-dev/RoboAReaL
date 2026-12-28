"""Small Python client for the standard RoboAReaL job launcher."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


class RoboAReaL:
    """Launch a configuration file or an importable project with the same CLI.

    Use importable functions for hooks. The agent itself runs in its own
    subprocess and can use a different interpreter from the trainer.
    """

    def __init__(
        self,
        config: str | Path | Mapping,
        *,
        agent: Sequence[str] | None = None,
        tasks=None,
        reward=None,
        environment=None,
        setup=None,
        evaluation_tasks=None,
        workers=None,
    ):
        from .cli import load_job
        from .hooks import reference

        spec = deepcopy(dict(config)) if isinstance(config, Mapping) else load_job(config, expand=False)
        hooks = dict(reward=reward, environment=environment, setup=setup, evaluation_tasks=evaluation_tasks)
        if agent is not None:
            if isinstance(agent, (str, bytes)) or "agent" in spec or tasks is None or reward is None:
                raise ValueError("Provide an agent argument list, tasks and reward together, once")
            spec["agent"] = dict(
                command=list(agent),
                tasks=deepcopy(list(tasks)),
                **{k: reference(v) for k, v in hooks.items() if v is not None},
            )
            if workers is not None:
                spec["agent"]["workers"] = deepcopy(workers)
        elif workers is not None or tasks is not None or any(v is not None for v in hooks.values()):
            raise ValueError("Pass agent with Python project hooks")
        self._config = spec

    def plan(self) -> dict:
        """Validate the job without launching workers or creating an output directory."""
        from .cli import _expand, job_plan

        return job_plan(_expand(self._config))[0]

    @property
    def output(self) -> Path:
        from .cli import _expand

        return Path(_expand(self._config["output"])).resolve()

    def train(self, *, resume: bool = False, max_restarts: int = 0) -> Path:
        """Block until torchrun exits. Nonzero exits raise CalledProcessError."""
        if type(max_restarts) is not int or max_restarts < 0:
            raise ValueError("max_restarts must be a nonnegative integer")
        self.plan()
        # The private launch file must survive all elastic worker restarts.
        with TemporaryDirectory(prefix="roboareal-") as directory:
            job = Path(directory) / "job.json"
            job.write_text(json.dumps(self._config, allow_nan=False), encoding="utf-8")
            command = [
                sys.executable,
                "-m",
                "roboareal.cli",
                "train",
                "--config",
                str(job),
                "--max-restarts",
                str(max_restarts),
            ]
            if resume:
                command.append("--resume")
            subprocess.run(command, check=True)
        return self.output

    def status(self, *, summary: bool = False) -> dict:
        from .backends.run_report import run_metrics
        from .metrics import evidence

        return (evidence if summary else run_metrics)(self.output)

    def report(self, output: str | Path, *, read_legacy_traces: bool = False) -> dict:
        """Write a self-contained timeline, Perfetto trace and overlap measurements."""
        from .timeline import report

        return report(self.output, Path(output), legacy=read_legacy_traces)

    def prune(self, *, keep_last: int, pin: Sequence[int] = (), apply: bool = False) -> dict:
        """Preview older checkpoint payloads. Only apply=True reclaims verified files."""
        from .backends.journal import RunJournal
        from .backends.retention import maintain

        return maintain(RunJournal(self.output), keep_last, pins=pin, apply=apply)

    def verify(self, *, all_versions: bool = False) -> dict:
        from .backends.journal import RunJournal

        return RunJournal(self.output).verify(all_versions=all_versions)
