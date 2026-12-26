"""Import the training server and parse the actual study profile without launching it."""

import argparse
from importlib import import_module
from importlib.metadata import PackageNotFoundError, version
import inspect
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def check_scheduler(scheduler):
    # The AReaL 2.1.1 bridge imports these only inside the scheduler child.
    # Importing the bridge alone succeeds even with an incompatible SGLang.
    try:
        if not callable(scheduler.Scheduler):
            raise TypeError("Scheduler is not callable")
        inspect.signature(scheduler.configure_scheduler).bind(*([None] * 7))
    except (AttributeError, TypeError, ValueError) as error:
        raise RuntimeError(
            "AReaL 2.1.1 needs the seven-argument SGLang configure_scheduler API. "
            "Use the upstream SGLang 0.5.10.post1 build and its compatible kernels."
        ) from error


def check_cutlass():
    # CUTLASS first calls this wrapper during GPU JIT compilation. Older
    # DSL releases do not need the dataclass argument.
    try:
        release = version("nvidia-cutlass-dsl")
    except PackageNotFoundError:
        return
    from packaging.version import Version

    if Version(release) < Version("4.9"):
        return
    try:
        wrapper = import_module("tvm_ffi.utils.kwargs_wrapper").make_kwargs_wrapper
        inspect.signature(wrapper).bind_partial(map_dataclass_to_tuple=[])
    except (ImportError, AttributeError, TypeError, ValueError) as error:
        raise RuntimeError(
            f"CUTLASS DSL {release} needs apache-tvm-ffi with map_dataclass_to_tuple support "
            "(tested with 0.1.16). Check the training interpreter's package paths."
        ) from error


def check_compiler():
    """Compile without touching a GPU. SGLang JITs C++20 code on the first request."""
    root = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
    nvcc = str(Path(root) / "bin/nvcc") if root else shutil.which("nvcc")
    if not nvcc:
        raise RuntimeError("SGLang JIT needs nvcc. Set CUDA_HOME in the training environment.")
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / "probe.cu"
        source.write_text("#include <concepts>\nstatic_assert(std::integral<int>);\n")
        try:
            subprocess.run([nvcc, "-std=c++20", "-c", str(source), "-o", str(source.with_suffix(".o"))],
                           check=True, timeout=60)
        except (OSError, subprocess.SubprocessError) as error:
            raise RuntimeError(
                "SGLang JIT requires nvcc with a C++20 host compiler and <concepts>. "
                "Check CUDA_HOME, NVCC_CCBIN and the training worker's PATH."
            ) from error


def check(profile):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("Run this check in a fresh process with CUDA_VISIBLE_DEVICES=''")
    from areal.api.cli_args import GRPOConfig, SGLangConfig, parse_cli_args, to_structured_cfg
    from omegaconf import OmegaConf
    from roboareal.trainer.sglang import server_config
    from sglang.srt.server_args import ServerArgs

    raw, _ = parse_cli_args(["--config", profile])
    config = OmegaConf.to_object(to_structured_cfg(raw, GRPOConfig))
    command = SGLangConfig.build_cmd(server_config(config.sglang), tp_size=1, base_gpu_id=0,
                                    host="127.0.0.1", port=23333)
    parser = argparse.ArgumentParser(allow_abbrev=False)
    ServerArgs.add_cli_args(parser)
    parser.parse_args(command[command.index("-m") + 2:])
    # Both find_spec and --help succeed even when the kernel cannot link to
    # PyTorch. Exercise the imports used by AReaL's server without starting it.
    check_scheduler(import_module("sglang.srt.managers.scheduler"))
    check_cutlass()
    check_compiler()
    for module in (
        "sgl_kernel",
        "sglang.srt.entrypoints.http_server",
        "sglang.srt.models.qwen3_5",
        "areal.v2.inference_service.sglang.scheduler",
        "areal.experimental.openai.proxy.proxy_rollout_server",
    ):
        import_module(module)


if __name__ == "__main__":
    check(sys.argv[1])
