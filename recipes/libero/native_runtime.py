"""Import the training server and parse the actual study profile without launching it."""

import argparse
from importlib import import_module
import os
import sys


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
    for module in (
        "sgl_kernel",
        "sglang.srt.entrypoints.http_server",
        "sglang.srt.managers.scheduler",
        "sglang.srt.models.qwen3_5",
        "areal.v2.inference_service.sglang.scheduler",
    ):
        import_module(module)


if __name__ == "__main__":
    check(sys.argv[1])
