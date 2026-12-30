"""Launch one loopback-only policy service for a training run."""

from contextlib import contextmanager
import json
import logging
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
from urllib.error import URLError

from roboareal.backends import child_guard
from roboareal.backends.publication import verify_model_path, weight_kind, weight_path


def distributed_launch_keys(env):
    return {
        key
        for key in env
        if key
        in {
            "RANK",
            "LOCAL_RANK",
            "GROUP_RANK",
            "ROLE_RANK",
            "WORLD_SIZE",
            "LOCAL_WORLD_SIZE",
            "GROUP_WORLD_SIZE",
            "ROLE_WORLD_SIZE",
            "MASTER_ADDR",
            "MASTER_PORT",
            "AREAL_SPMD_MODE",
        }
        or key.startswith("TORCHELASTIC_")
    }


def served_aliases(args, binding):
    """Names pre-registered at the OpenAI server for an in-place full-weight run."""
    alias = binding["alias"]
    if weight_kind(binding) != "full":
        return [alias]
    import re

    match = re.fullmatch(r"(.*-v)(\d+)", alias)
    if match:
        prefix, first = match.group(1), int(match.group(2))
        return [prefix + str(first + i) for i in range(1 + int(getattr(args, "steps", 0)))]
    return [alias]


def engine_config(args, *, full, experiment, trial, concurrency):
    """One AReaL backend and proxy configuration for training and evaluation."""
    from areal.api.cli_args import InferenceEngineConfig

    opts = args.backend_options or {}
    provider = opts.get("provider", "vllm")
    if provider not in ("vllm", "areal-sglang"):
        raise ValueError(f"Unsupported model provider {provider}")
    proxy = provider == "areal-sglang"
    extra = {}
    if proxy:
        from areal.api.cli_args import AgentConfig
        import secrets

        if full:
            raise ValueError("The AReaL proxy requires LoRA")
        agent = AgentConfig(
            agent_cls_path="roboareal.inference.areal_proxy._Agent",
            admin_api_key=secrets.token_urlsafe(32),
            engine_max_tokens=args.max_model_len,
            **opts.get("proxy", {}),
        )
        extra = {"agent": agent, "tokenizer_path": str(args.model)}
    return InferenceEngineConfig(
        backend="sglang:d1" if proxy else "vllm:d1",
        **extra,
        experiment_name=experiment,
        trial_name=trial,
        use_lora=not full,
        lora_name="roboareal",
        request_timeout=120 if full else 60,
        request_retries=1,
        consumer_batch_size=1,
        max_head_offpolicyness=args.max_lag,
        max_concurrent_rollouts=concurrency,
        check_trajectory_format=False,
        queue_size=max(4, args.max_lag + 2),
    )


def sglang_text_dimensions(config):
    """Expose missing text dimensions to SGLang 0.5.10.post1's LoRA manager."""
    fields = (
        "vocab_size",
        "hidden_size",
        "head_dim",
        "num_attention_heads",
        "num_key_value_heads",
        "intermediate_size",
        "num_hidden_layers",
    )
    text = config.get("text_config", {})
    return {k: text[k] for k in fields if k not in config and k in text}


def sglang_lora_env(env):
    """Register the Qwen3.5 LoRA hook before the server imports SGLang."""
    key = "SGLANG_EXTERNAL_MODEL_PACKAGE"
    package = "roboareal.inference.sglang_models"
    if env.get(key, os.environ.get(key)) not in (None, "", package):
        raise ValueError(f"{key} conflicts with the Qwen3.5 LoRA model package")
    # TokenizerManager imports multimodal extensions in the HTTP process
    # after the class is defined. Leave an operator's processor package alone.
    extra = {key: package}
    processor = "SGLANG_EXTERNAL_MM_PROCESSOR_PACKAGE"
    extension = "roboareal.inference.sglang_processors"
    if env.get(processor, os.environ.get(processor)) in (None, "", extension):
        extra[processor] = extension
    else:
        logging.getLogger(__name__).warning(
            "%s is already configured. Skipping the SGLang 0.5.10.post1 LoRA cleanup hook.", processor
        )
    # Scope the native encoder cache and GPU feature pool to the rollout workers.
    for name, default in (
        ("SGLANG_VLM_CACHE_SIZE_MB", "256"),
        ("SGLANG_USE_CUDA_IPC_TRANSPORT", "0"),
        ("SGLANG_MM_FEATURE_CACHE_MB", "128"),
    ):
        extra[name] = env.get(name, os.environ.get(name, default))
    return extra


def sglang_options(args, options):
    words = list(options.get("sglang_options", []))
    if options.get("sglang_text_dimensions"):
        # SGLang 0.5.10.post1's LoRA manager looks up text dimensions on
        # the outer HF config. Use its documented override switch and leave
        # both the multimodal checkpoint and the installed library unchanged.
        if "--json-model-override-args" in words:
            raise ValueError("Choose either text dimension forwarding or an explicit override")
        config = json.loads((Path(args.model) / "config.json").read_text(encoding="utf-8"))
        overrides = sglang_text_dimensions(config)
        if overrides:
            words.extend(["--json-model-override-args", json.dumps(overrides)])
    return words


def server_command(args, binding, names=None):
    """Build the recorder command. Full-weight runs swap weights in place via XCCL."""
    options = getattr(args, "backend_options", None) or {}
    slots = options.get("max_loras_per_batch")
    seed = getattr(args, "seed", None)
    if slots is not None and (type(slots) is not int or slots < 1 or weight_kind(binding) == "full"):
        raise ValueError("max_loras_per_batch must be a positive integer for LoRA serving")
    if options.get("provider") == "areal-sglang":
        if weight_kind(binding) != "lora":
            raise ValueError("The SGLang proxy currently requires LoRA bindings")
        python = options.get("sglang_python") or sys.executable
        return [
            python,
            "-m",
            "sglang.launch_server",
            "--host",
            "127.0.0.1",
            "--port",
            str(args.port),
            "--model-path",
            str(args.model),
            "--dtype",
            "bfloat16",
            "--context-length",
            str(args.max_model_len),
            "--mem-fraction-static",
            str(args.memory_fraction),
            "--disable-cuda-graph",
            "--max-running-requests",
            str(max(4, getattr(args, "max_sequences", 0))),
            "--lora-paths",
            binding["alias"] + "=" + binding["adapter"],
            "--max-loras-per-batch",
            str(slots or max(2, args.max_lag + 1)),
            *(["--random-seed", str(seed)] if seed is not None else []),
            *sglang_options(args, options),
        ]
    model = weight_path(binding) if weight_kind(binding) == "full" and binding.get("path") else args.model
    common = [
        sys.executable,
        "-m",
        "roboareal.inference.recorder",
        "--host",
        "127.0.0.1",
        "--port",
        str(args.port),
        "--model",
        str(model),
        "--max-num-seqs",
        str(getattr(args, "max_sequences", 0) or max(4, len(args.render_gpus))),
        "--gpu-memory-utilization",
        str(args.memory_fraction),
        "--max-model-len",
        str(args.max_model_len),
        "--mm-processor-cache-gb",
        str(getattr(args, "processor_cache", 0)),
        "--generation-config",
        "vllm",
        "--dtype",
        "bfloat16",
    ]
    if seed is not None:
        common.extend(["--seed", str(seed)])
    ipc = options.get("mm_tensor_ipc", "direct_rpc")
    if ipc not in ("direct_rpc", "torch_shm"):
        raise ValueError("Use direct_rpc or torch_shm for vLLM mm_tensor_ipc")
    if ipc == "torch_shm":
        common.extend(["--mm-tensor-ipc", ipc])
    compilation = options.get("vllm_compilation")
    if compilation is None:
        common.append("--enforce-eager")
    elif isinstance(compilation, dict):
        common.extend(["--compilation-config", json.dumps(compilation, allow_nan=False)])
    else:
        raise ValueError("vllm_compilation must be an object")
    if "prefix_caching" in options:
        enabled = options["prefix_caching"]
        if type(enabled) is not bool or (enabled and weight_kind(binding) == "full"):
            raise ValueError("Set prefix_caching to a boolean and enable it only for immutable LoRA policies")
        common.append("--enable-prefix-caching" if enabled else "--no-enable-prefix-caching")
    if weight_kind(binding) == "full":
        names = list(names or served_aliases(args, binding))
        return [
            *common,
            "--served-model-name",
            *names,
            "--worker-extension-cls",
            "areal.engine.vllm_ext.vllm_worker_extension.VLLMWorkerExtension",
        ]
    return [
        *common,
        "--served-model-name",
        "roboareal-base",
        "--enable-lora",
        "--lora-modules",
        binding["alias"] + "=" + binding["adapter"],
        "--max-loras",
        str(slots or 1),
        "--max-cpu-loras",
        str(max(4, args.max_lag + 2, slots or 1)),
    ]


def check_loopback_port(port):
    """Refuse occupied endpoints before the first readiness request."""
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", port))


@contextmanager
def serve_policy(args, logs, traces, registry, binding):
    check_loopback_port(args.port)
    env = os.environ.copy()
    for name in distributed_launch_keys(env):
        del env[name]
    env.setdefault("VLLM_USE_DEEP_GEMM", "0")
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", "")
    env.update(
        CUDA_VISIBLE_DEVICES=str(args.policy_gpu),
        ROBOAREAL_POLICY_REGISTRY=str(registry),
        ROBOAREAL_TRACES=str(traces),
        VLLM_SERVER_DEV_MODE="1",
        VLLM_ALLOW_RUNTIME_LORA_UPDATING="1",
    )
    if weight_kind(binding) == "full":
        env["ROBOAREAL_AREAL_SERVER"] = "1"
    env["ROBOAREAL_FEATURES"] = "1" if getattr(args, "processor_cache", 0) else "0"
    env["ROBOAREAL_PAIRED_DRAWS"] = "1" if getattr(args, "evaluation_sampling", None) is not None else "0"
    command = server_command(args, binding)
    if (getattr(args, "backend_options", None) or {}).get("provider") == "areal-sglang":
        # A serving environment can have a different Torch and CUDA build.
        env.pop("PYTHONPATH", None)
        env.pop("VIRTUAL_ENV", None)
        env["PATH"] = str(Path(command[0]).parent) + os.pathsep + env["PATH"]
        if args.backend_options.get("sglang_text_dimensions"):
            model = json.loads((Path(args.model) / "config.json").read_text(encoding="utf-8"))
            if model.get("model_type") == "qwen3_5":
                env.update(sglang_lora_env(env))
                env["PYTHONPATH"] = str(Path(__file__).resolve().parents[2])
    else:
        if "--mm-tensor-ipc" in command:
            # vLLM's shared tensor queue requires spawn and a single rank per replica.
            env["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
        if getattr(args, "external_capture", False):
            env["ROBOAREAL_EXTERNAL_CAPTURE"] = "1"
            if getattr(args, "scoped_capture", False):
                env["ROBOAREAL_SCOPED_CAPTURE"] = "1"
            command.extend(args.chat_options)
    command = child_guard.guarded_command(command)
    log = logs / "policy.log"
    endpoint = f"http://127.0.0.1:{args.port}"
    with log.open("wb") as stream:
        proc = subprocess.Popen(
            command, env=env, start_new_session=True, stdout=stream, stderr=subprocess.STDOUT
        )
        try:
            deadline = time.monotonic() + args.startup_timeout
            while True:
                if proc.poll() is not None:
                    raise RuntimeError(f"Policy server exited, see {log}")
                try:
                    verify_model_path(endpoint, binding["alias"], weight_path(binding))
                    break
                except (URLError, TimeoutError) as error:
                    if time.monotonic() >= deadline:
                        raise TimeoutError(f"Policy server failed to start, see {log}") from error
                    time.sleep(1)
            yield
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
