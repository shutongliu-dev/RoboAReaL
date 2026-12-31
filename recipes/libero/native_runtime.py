"""Import the training server and parse the actual study profile without launching it."""

import argparse
from importlib import import_module
from importlib.metadata import PackageNotFoundError, version
from importlib.util import find_spec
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
            "(tested with 0.1.11). Check the training interpreter's package paths."
        ) from error


def check_offload():
    """The actor preload library must link before PyTorch can load the CUDA runtime."""
    from areal.utils.offload import get_tms_env_vars

    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", **get_tms_env_vars())
    try:
        subprocess.run(
            [sys.executable, "-c", "import torch_memory_saver"],
            env=env,
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError) as error:
        detail = getattr(error, "stderr", None) or str(error)
        raise RuntimeError(
            f"Cannot preload torch_memory_saver. Check LD_LIBRARY_PATH for libcudart: {detail}"
        ) from error


def check_tilelang(hopper):
    """FLA selects TileLang lazily in the gated delta rule backward pass."""
    enabled = os.environ.get("FLA_TILELANG")
    if enabled == "0" or (enabled is None and not hopper):
        return
    if find_spec("fla") is None or find_spec("tilelang") is None:
        return
    if enabled is None:
        from packaging.version import Version

        if Version(version("triton")) < Version("3.4"):
            return
    try:
        import_module("tilelang")
    except Exception as error:
        raise RuntimeError(
            "Qwen3.5 FLA backward cannot import TileLang. Check apache-tvm-ffi compatibility "
            "with both TileLang and CUTLASS (tested TileLang 0.1.9 with apache-tvm-ffi 0.1.11)."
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
            subprocess.run(
                [nvcc, "-std=c++20", "-c", str(source), "-o", str(source.with_suffix(".o"))],
                check=True,
                timeout=60,
            )
        except (OSError, subprocess.SubprocessError) as error:
            raise RuntimeError(
                "SGLang JIT requires nvcc with a C++20 host compiler and <concepts>. "
                "Check CUDA_HOME, NVCC_CCBIN and the training worker's PATH."
            ) from error


def check_lora_shapes(attention, dimensions):
    """Compare the actor's unpacked projections to the serving pool's (in, out) sizes."""
    expected = {
        "qkv_proj": (
            attention.q_proj.in_features,
            sum(layer.out_features for layer in (attention.q_proj, attention.k_proj, attention.v_proj)),
        ),
        "o_proj": (attention.o_proj.in_features, attention.o_proj.out_features),
    }
    for name, shape in expected.items():
        actual = dimensions(name)
        if actual != shape:
            raise RuntimeError(f"LoRA {name} dimensions differ between actor {shape} and SGLang {actual}")


def check_qwen_lora(path):
    # SGLang ignores import errors for external model classes. Probe the class
    # selected by its registry and the exact helper used to allocate the pool.
    import torch
    from sglang.srt.lora.utils import get_hidden_dim
    from sglang.srt.models.registry import ModelRegistry
    from transformers import AutoConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Attention

    cfg = AutoConfig.from_pretrained(path)
    cls, _ = ModelRegistry.resolve_model_cls(cfg.architectures)
    model = cls.__new__(cls)
    torch.nn.Module.__init__(model)
    model.config = cfg.text_config
    model.model = None
    layer = model.config.layer_types.index("full_attention")
    for suffix in ("qkv_proj", "o_proj"):
        name = f"model.layers.{layer}.{suffix}"
        if not model.should_apply_lora(name):
            raise RuntimeError(f"SGLang would skip the Qwen3.5 LoRA projection {name}")
    with torch.device("meta"):
        attention = Qwen3_5Attention(model.config, layer)
    check_lora_shapes(attention, lambda name: get_hidden_dim(name, model.config, model, layer))


def server_args(profile):
    from areal.api.cli_args import GRPOConfig, SGLangConfig, parse_cli_args, to_structured_cfg
    from omegaconf import OmegaConf
    from roboareal.trainer.sglang import configure_server

    raw, _ = parse_cli_args(["--config", profile])
    config = OmegaConf.to_object(to_structured_cfg(raw, GRPOConfig))
    extra = configure_server(config)
    os.environ.update(extra)
    from sglang.srt.server_args import ServerArgs

    command = SGLangConfig.build_cmd(config.sglang, tp_size=1, base_gpu_id=0, host="127.0.0.1", port=23333)
    parser = argparse.ArgumentParser(allow_abbrev=False)
    ServerArgs.add_cli_args(parser)
    return config, extra, parser.parse_args(command[command.index("-m") + 2 :])


def check(profile, *, hopper=False):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("Run this check in a fresh process with CUDA_VISIBLE_DEVICES=''")
    config, extra, _ = server_args(profile)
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
    if extra:
        check_qwen_lora(config.sglang.model_path)
        check_tilelang(hopper)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile")
    parser.add_argument("--hopper", action="store_true")
    args = parser.parse_args()
    check(args.profile, hopper=args.hopper)
