"""Fingerprint the external inputs used by the local paired LIBERO study.

The two subprocesses use the actual URA and simulator interpreters. Keep the
probe stdlib-only and avoid importing the environments or initializing CUDA.
"""

import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, version
from importlib.util import find_spec
from pathlib import Path


def _sha(path):
    digest = hashlib.sha256()
    before = path.stat()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    after = path.stat()
    if (
        not os.path.samestat(before, after)
        or before.st_mtime_ns != after.st_mtime_ns
        or before.st_ctime_ns != after.st_ctime_ns
        or before.st_size != after.st_size
    ):
        raise ValueError("Input changed during fingerprinting")
    return digest.hexdigest()


def _sources(root, paths):
    files = sorted(set(paths))
    if not files:
        raise ValueError("No source files found")
    digest = hashlib.sha256()
    for path in files:
        digest.update(path.relative_to(root).as_posix().encode() + b"\0")
        digest.update(bytes.fromhex(_sha(path)))
    return dict(count=len(files), sha256=digest.hexdigest())


def _qwen(env):
    # The distribution has a JS entry, sibling modules and dynamically imported chunks.
    entry = env.get("QWEN_CLI") or shutil.which("qwen", path=env.get("PATH"))
    if not entry:
        raise ValueError("Missing Qwen Code")
    cli = Path(entry).resolve(strict=True)
    files, root = [cli], cli.parent
    package = root / "package.json"
    if package.is_file():
        files.append(package)
        for pattern in ("*.js", "*.mjs", "*.cjs"):
            files.extend(root.glob(pattern))
            files.extend((root / "chunks").rglob(pattern))
    record = dict(entry_sha256=_sha(cli), sources=_sources(root, files))
    if "QWEN_CLI" in env:
        node = shutil.which(env.get("NODE_BIN", "node"), path=env.get("PATH"))
        if not node:
            raise ValueError("Missing Node.js")
        record["node_sha256"] = _sha(Path(node))
    return record


def _packages(role):
    names = {"ura": ("uni_robot_agent", "openai_codex"), "simulator": ("libero", "robosuite", "mujoco")}[role]
    record = dict(python=platform.python_version())
    for name in names:
        spec = find_spec(name)
        if not spec or not spec.submodule_search_locations or len(spec.submodule_search_locations) != 1:
            raise ValueError(f"Cannot locate {name} sources")
        root = Path(next(iter(spec.submodule_search_locations)))
        record[name] = _sources(root, root.rglob("*.py"))
    for name in (
        ("openai-codex", "openai-codex-cli-bin") if role == "ura" else ("numpy", "robosuite", "mujoco")
    ):
        try:
            record.setdefault("versions", {})[name] = version(name)
        except PackageNotFoundError:
            pass  # Source checkouts may have no dist-info.
    if role == "ura" and find_spec("codex_cli_bin"):
        from codex_cli_bin import bundled_codex_path

        record["bundled_cli_sha256"] = _sha(Path(bundled_codex_path()))
    return record


def _probe(env, role):
    python = env["URA_PYTHON" if role == "ura" else "LIBERO_PYTHON"]
    child = dict(env, CUDA_VISIBLE_DEVICES="")
    if role == "ura" and env.get("URA_ROOT"):
        child["PYTHONPATH"] = os.pathsep.join(filter(None, (env["URA_ROOT"], env.get("PYTHONPATH"))))
    process = subprocess.run(
        [python, "-B", str(Path(__file__).resolve()), role],
        env=child,
        capture_output=True,
        text=True,
        check=True,
        timeout=90,
    )
    return json.loads(process.stdout.strip().split("\n")[-1])


def fingerprint_inputs(env):
    """Return only counts, versions and content digests. Omit paths and probe output."""
    from examples.blackbox_agent.libero_transfer import TASK

    readers = {
        "demonstrations": lambda: _sha(Path(env["LIBERO_DATA"]) / (TASK + "_demo.hdf5")),
        "qwen": lambda: _qwen(env),
        "ura": lambda: _probe(env, "ura"),
        "simulator": lambda: _probe(env, "simulator"),
    }
    assets, problems = {}, []
    for name, reader in readers.items():
        try:
            assets[name] = reader()
        except (OSError, ValueError, subprocess.SubprocessError):
            problems.append(
                f"Cannot fingerprint {name} inputs. Check the study paths and interpreter packages"
            )
    return assets, problems


if __name__ == "__main__":
    print(json.dumps(_packages(sys.argv[1])))
