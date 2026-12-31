"""Paired SGLang prefix-cache probe with two immutable robot policies."""

import argparse
import base64
from concurrent.futures import ProcessPoolExecutor
from io import BytesIO
from multiprocessing import get_context
import json
from math import isfinite
import os
from pathlib import Path

from .native_runtime import server_args


def measure(profile, adapters, enabled):
    _, _, args = server_args(profile)
    from PIL import Image
    from sglang.srt.entrypoints.engine import Engine
    from sglang.srt.server_args import ServerArgs

    args.disable_radix_cache = not enabled
    args.enable_deterministic_inference = True
    if enabled:
        args.mamba_scheduler_strategy = "extra_buffer"
    args.lora_paths = [f"{name}={path}" for name, path in zip(("old", "new"), adapters, strict=True)]
    server = ServerArgs.from_cli_args(args)
    if server.disable_radix_cache == enabled:
        raise RuntimeError("The engine changed the requested cache setting")
    engine = Engine(server_args=server)
    try:

        def frame(color):
            buf = BytesIO()
            Image.new("RGB", (224, 224), color).save(buf, format="JPEG")
            return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()

        images = [frame("navy"), frame("red")]
        prompt = (
            "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>\n"
            + "Observe the bowl. Reach, grasp and lift. " * 64
            + "What action should the robot take next?<|im_end|>\n<|im_start|>assistant\n"
        )
        rows = []
        for name, view in (("old", 0), ("new", 0), ("old", 0), ("new", 0), ("new", 1)):
            for temperature in (0.0, 0.0, 1.0, 1.0):
                seed = 812 + len(rows)
                out = engine.generate(
                    prompt=prompt,
                    image_data=images[view],
                    lora_path=name,
                    sampling_params=dict(temperature=temperature, max_new_tokens=16, sampling_seed=seed),
                    return_logprob=True,
                )
                meta = out["meta_info"]
                probs = meta["output_token_logprobs"]
                rows.append(
                    dict(
                        adapter=name,
                        temperature=temperature,
                        seed=seed,
                        view=view,
                        cached=meta["cached_tokens"],
                        prompt_tokens=meta["prompt_tokens"],
                        tokens=[t for _, t, _ in probs],
                        logp=[p for p, _, _ in probs],
                    )
                )
        return rows
    finally:
        engine.shutdown()


def compare(baseline, cached):
    seen = set()
    cold_hits = warm_hits = mismatches = reused = possible = 0
    delta = 0.0
    greedy_mismatches = 0
    for left, right in zip(baseline, cached, strict=True):
        if left["cached"] or any(
            left[k] != right[k] for k in ("adapter", "view", "seed", "temperature", "prompt_tokens")
        ):
            raise ValueError("Expected paired requests with a cache-free baseline")
        key = right["adapter"], right["view"]
        if not 0 <= right["cached"] <= right["prompt_tokens"]:
            raise ValueError("Invalid cached token count")
        if key not in seen:
            cold_hits += int(right["cached"] > 0)
            seen.add(key)
        else:
            warm_hits += int(right["cached"] > 0)
            possible += right["prompt_tokens"]
            reused += right["cached"]
        if not left["tokens"] or left["tokens"] != right["tokens"]:
            mismatches += 1
            greedy_mismatches += int(left["temperature"] == 0)
            continue
        for _, a, b in zip(left["tokens"], left["logp"], right["logp"], strict=True):
            if not (isfinite(a) and isfinite(b)):
                raise ValueError("Nonfinite token log probability")
            delta = max(delta, abs(a - b))
    return dict(
        requests=len(cached),
        cold_requests=len(seen),
        cold_hits=cold_hits,
        warm_hits=warm_hits,
        reused_tokens=reused,
        warm_prompt_tokens=possible,
        token_mismatches=mismatches,
        greedy_mismatches=greedy_mismatches,
        max_matched_abs_logp_delta=delta if mismatches < len(cached) else None,
        exact_reuse=bool(warm_hits and not (cold_hits or mismatches or delta)),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile")
    parser.add_argument("adapters", nargs=2, type=Path, metavar="ADAPTER")
    args = parser.parse_args()
    if not os.environ.get("CUDA_VISIBLE_DEVICES", "").isdecimal():
        parser.error("Select one available GPU via CUDA_VISIBLE_DEVICES")
    if args.adapters[0].samefile(args.adapters[1]):
        parser.error("Provide two distinct published LoRA directories")
    runs = []
    for enabled in (False, True):
        # Fresh processes reset RNG state, CUDA graphs and all engine caches.
        with ProcessPoolExecutor(1, mp_context=get_context("spawn")) as pool:
            runs.append(pool.submit(measure, args.profile, args.adapters, enabled).result())
    print(json.dumps(compare(*runs), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
