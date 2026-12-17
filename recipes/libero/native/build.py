"""Build against the local worker's MuJoCo wheel. Never runs on module import."""

import argparse
import os
import shlex
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path
from tempfile import TemporaryDirectory


def build(*, osc=False, eigen=None):
    import mujoco
    import pybind11

    if not sys.platform.startswith("linux"):
        raise RuntimeError("The optional native builder currently supports Linux workers")
    here = Path(__file__).resolve().parent
    wheel = Path(mujoco.__file__).resolve().parent
    include = wheel / "include"
    lib = wheel / f"libmujoco.so.{mujoco.mj_versionString()}"
    if not lib.exists() or not (include / "mujoco/mujoco.h").exists():
        raise FileNotFoundError("Expected headers and matching libmujoco.so in the same Python wheel")
    target = here / ("_chunk" + sysconfig.get_config_var("EXT_SUFFIX"))
    compiler = shlex.split(os.environ.get("CXX") or sysconfig.get_config_var("CXX") or "c++")
    if not os.environ.get("CXX") and not shutil.which(compiler[0]):
        compiler = ["c++"]
    args = [
        *compiler,
        "-std=c++17",
        "-O3",
        "-fPIC",
        "-fvisibility=hidden",
        "-fno-fast-math",
        "-ffp-contract=off",
        "-shared",
        "-I" + sysconfig.get_path("include"),
        "-I" + pybind11.get_include(),
        "-I" + str(include),
        str(here / "bindings.cc"),
    ]
    if osc:
        bundled = Path(sysconfig.get_path("purelib")) / "cmeel.prefix/include/eigen3"
        root = Path(
            eigen
            or os.environ.get("EIGEN3_INCLUDE_DIR")
            or (bundled if (bundled / "Eigen/Core").is_file() else "/usr/include/eigen3")
        )
        if not (root / "Eigen/Core").is_file():
            raise FileNotFoundError("Pass --eigen /path/to/eigen3 with Eigen/Core for --osc")
        args.extend(
            ["-I" + str(root), "-DROBOAREAL_WITH_OSC", "-DEIGEN_DONT_PARALLELIZE", str(here / "osc.cc")]
        )
    with TemporaryDirectory(dir=here, prefix=".build-") as tmp:
        binary = Path(tmp) / target.name
        subprocess.run([*args, str(lib), f"-Wl,-rpath,{wheel}", "-o", str(binary)], check=True)
        os.replace(binary, target)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--osc", action="store_true", help="Compile the optional numerical OSC controller")
    parser.add_argument("--eigen", type=Path, help="Eigen3 header directory")
    args = parser.parse_args()
    print(build(osc=args.osc, eigen=args.eigen))
