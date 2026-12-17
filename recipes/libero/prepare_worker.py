"""Create a standalone LIBERO launcher for a local or remote Linux worker."""

import argparse
import json
import os
import sys
from pathlib import Path
from shlex import quote


def prepare(source, output, *, data=None, software_egl=False):
    """Keep paths and caches under an explicitly selected, fresh directory."""
    if not sys.platform.startswith("linux"):
        raise RuntimeError("This worker launcher is for Linux")
    source = Path(source).resolve(strict=True)
    if os.pathsep in str(source):
        raise ValueError("Choose a LIBERO source path without the PYTHONPATH separator")
    root = source / "libero/libero"
    paths = dict(
        benchmark_root=root,
        bddl_files=root / "bddl_files",
        assets=root / "assets",
        init_states=root / "init_files",
    )
    if not (root / "__init__.py").is_file() or not all(folder.is_dir() for folder in paths.values()):
        raise ValueError("Expected a LIBERO checkout with assets, BDDL files and initial states")
    output = Path(output).resolve()
    if data is not None:
        data = Path(data).resolve(strict=True)
        if not data.is_dir():
            raise ValueError("Expected a LIBERO dataset directory")
    output.mkdir(parents=True, exist_ok=False, mode=0o700)
    if data is None:
        # Remote physics workers get an initial state and controls over the
        # wire. Only the controller needs the actual demonstration files.
        data = output / "datasets"
        data.mkdir()
    paths["datasets"] = data
    (output / "config.yaml").write_text(
        json.dumps({k: str(p) for k, p in paths.items()}, indent=2) + "\n", encoding="utf-8"
    )
    launcher = output / "libero-python"
    environment = dict(
        LIBERO_CONFIG_PATH=output,
        LIBERO_DATA=data,
        LIBERO_PYTHON=launcher,
        XDG_CACHE_HOME=output / "cache",
        MPLCONFIGDIR=output / "matplotlib",
        NUMBA_CACHE_DIR=output / "numba",
        MUJOCO_GL="egl",
        PYOPENGL_PLATFORM="egl",
        OMP_NUM_THREADS=1,
        OPENBLAS_NUM_THREADS=1,
        MKL_NUM_THREADS=1,
        NUMBA_NUM_THREADS=1,
    )
    if software_egl:
        environment.update(EGL_PLATFORM="surfaceless", LIBGL_ALWAYS_SOFTWARE=1, LP_NUM_THREADS=1)
    # The worker transport sets PYTHONPATH to the RoboAReaL checkout. Append
    # LIBERO on the destination host and preserve the original argv and stdin.
    lines = [
        "#!/bin/sh",
        "set -eu",
        *(f"export {k}={quote(str(v))}" for k, v in environment.items()),
        'export PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}"' + quote(str(source)),
        "exec " + quote(os.path.abspath(sys.executable)) + ' "$@"',
    ]
    launcher.write_text("\n".join(lines) + "\n", encoding="utf-8")
    launcher.chmod(0o700)
    return launcher


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Local checkout of Lifelong-Robot-Learning/LIBERO")
    parser.add_argument("output", type=Path, help="New directory for the launcher, configuration and caches")
    parser.add_argument("--data", type=Path, help="Dataset root, required on the controller only")
    parser.add_argument(
        "--software-egl", action="store_true", help="Use Mesa software rendering on a CPU host"
    )
    args = parser.parse_args()
    print(prepare(args.source, args.output, data=args.data, software_egl=args.software_egl))
