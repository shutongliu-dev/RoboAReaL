"""Find missing LIBERO inputs before a launch allocates any GPU. Imports no simulator."""

import os
import shutil
import sys
from importlib.util import find_spec
from pathlib import Path

from .worker import SPATIAL

NATIVE = Path(__file__).resolve().parent / "native"


def _executable(path):
    return shutil.which(str(path)) is not None


def _agent_problems(agents):
    if "ura" in agents:
        python = os.environ.get("URA_PYTHON", sys.executable)
        if not _executable(python):
            yield "URA_PYTHON is not executable"
        root = os.environ.get("URA_ROOT")
        # The URA client passes this through as PYTHONPATH, often with a separate SDK.
        if root and any(not Path(entry).is_dir() for entry in root.split(os.pathsep) if entry):
            yield "URA_ROOT contains a missing directory"
    if "qwen-code" in agents:
        script = os.environ.get("QWEN_CLI")
        if script is None:
            if not _executable("qwen"):
                yield "Set QWEN_CLI and NODE_BIN, or put qwen on PATH"
        else:
            if not Path(script).is_file():
                yield "QWEN_CLI does not point to a file"
            if not _executable(os.environ.get("NODE_BIN", "node")):
                yield "NODE_BIN is not executable"


def inspect_host(options):
    """Return actionable problems, empty when the launch inputs are in place."""
    problems = []
    if not (Path(options["data"]) / (SPATIAL[0] + "_demo.hdf5")).is_file():
        problems.append(f"LIBERO_DATA has no {SPATIAL[0]}_demo.hdf5")
    problems.extend(
        f"Install {name} in the controller environment"
        for name in ("h5py", "msgpack")
        if find_spec(name) is None
    )
    if options.get("host") is None:
        if not _executable(options["python"]):
            problems.append("LIBERO_PYTHON is not executable")
        if options.get("execution", {}).get("backend") == "native" and not any(NATIVE.glob("_chunk*.so")):
            problems.append(
                "Build the simulator extension with $LIBERO_PYTHON -m recipes.libero.native.build"
            )
    problems.extend(_agent_problems(options.get("agents", ("ura", "qwen-code"))))
    return problems
