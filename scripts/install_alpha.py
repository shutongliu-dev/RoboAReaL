"""Create a new client environment and exercise its installation outside the source tree."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import venv

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--venv", type=Path, default=ROOT / ".venv-alpha")
    parser.add_argument("--wheelhouse", type=Path, help="Use only pre-downloaded dependency wheels")
    args = parser.parse_args()
    if not (3, 11) <= sys.version_info[:2] <= (3, 13):
        parser.error("Use CPython 3.11, 3.12 or 3.13 for the locked client")
    offline = []
    if args.wheelhouse:
        if not args.wheelhouse.is_dir():
            parser.error("--wheelhouse must be an existing directory")
        offline = ["--no-index", "--find-links", str(args.wheelhouse.resolve())]
    target = args.venv.resolve()
    try:
        target.mkdir(parents=True)
    except FileExistsError:
        parser.error(f"{target} exists. Choose a new directory with --venv")
    venv.create(target, with_pip=True)
    bin_dir = target / ("Scripts" if os.name == "nt" else "bin")
    python = bin_dir / ("python.exe" if os.name == "nt" else "python")
    cli = bin_dir / ("roboareal.exe" if os.name == "nt" else "roboareal")
    pip = [str(python), "-I", "-m", "pip", "--disable-pip-version-check"]
    with tempfile.TemporaryDirectory() as work:
        subprocess.run(
            [
                *pip,
                "install",
                *offline,
                "--only-binary=:all:",
                "--require-hashes",
                "-r",
                str(ROOT / "requirements" / "alpha.txt"),
            ],
            cwd=work,
            check=True,
        )
        subprocess.run(
            [*pip, "install", "--no-index", "--no-deps", "--no-build-isolation", str(ROOT)],
            cwd=work,
            check=True,
        )
        subprocess.run([*pip, "check"], cwd=work, check=True)
        env = {k: v for k, v in os.environ.items() if k not in ("PYTHONHOME", "PYTHONPATH")}
        subprocess.run([cli, "demo"], cwd=work, check=True, env=env)
    print(f"Installed client at {cli}")


if __name__ == "__main__":
    main()
