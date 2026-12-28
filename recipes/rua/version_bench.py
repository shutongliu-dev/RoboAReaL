"""Controlled mixed-version vLLM admission with real pinned robot adapters and views."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import time
from urllib.request import Request, urlopen

from roboareal.backends.publication import (
    binding_path,
    read_binding,
    restore_served_binding,
    store_json,
    verify_weight,
)
from roboareal.inference.launch import serve_policy
from roboareal.metrics import percentiles

from .env_adapter import ManiSkillWorkerAdapter


def scene(args):
    env = ManiSkillWorkerAdapter(
        python=args.python,
        root=Path(__file__).resolve().parents[2],
        gpu=args.policy_gpu,
        verified_replay=True,
        log_path=args.output / "scene.log",
    )
    try:
        obs = env.reset(args.seed)
        x, y, z = obs["fixture"]
        views = [obs["image"]]
        for h, n in [(0.125, 11), (0.0, 10)]:
            views.append(env.step(dict(target=[x, y, z + h], steps=n))["image"])
        return views
    finally:
        env.close()


def request(endpoint, binding, images, name, length):
    content = [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + im}} for im in images]
    content.append(
        {
            "type": "text",
            "text": "Describe the motion of the robot, then plan how to push the cube to the goal.",
        }
    )
    data = dict(
        model=binding["alias"],
        messages=[dict(role="user", content=content)],
        request_id=name,
        temperature=0,
        seed=7,
        logprobs=True,
        top_logprobs=0,
        return_token_ids=True,
        max_tokens=length,
        min_tokens=length,
        ignore_eos=True,
        chat_template_kwargs={"enable_thinking": False},
    )
    call = Request(
        endpoint + "/v1/chat/completions",
        data=json.dumps(data).encode(),
        headers={"Content-Type": "application/json"},
    )
    start = time.perf_counter_ns()
    with urlopen(call, timeout=180) as response:
        body = json.load(response)
    end = time.perf_counter_ns()
    if body["model"] != binding["alias"] or body["usage"]["completion_tokens"] != length:
        raise RuntimeError("The requested behavior policy or decode length was not honored")
    return dict(
        start=start,
        end=end,
        request=name,
        latency_ms=(end - start) / 1e6,
        tokens=length,
        prompt=body["usage"]["prompt_tokens"],
        revision=binding["revision"],
    )


def read_trace(root, req, expected):
    import torch

    saved = torch.load(root / (req["request"] + ".pt"), weights_only=True, map_location="cpu")
    if (
        saved["policy_revision"] != req["revision"]
        or saved["model_alias"] != expected["alias"]
        or saved["policy_version"] != expected["weight_sha256"][:16]
        or len(saved["old_logps"]) != req["tokens"]
        or len(saved["vision_layout"]["image"]) != 3
        or len(saved["response_ids"]) != req["tokens"]
        or not all(math.isfinite(v) and v <= 1e-5 for v in saved["old_logps"])
    ):
        raise RuntimeError("A trace does not match its admitted model, images or behavior probabilities")
    return saved


def audit(root, bindings, rows):
    reference = {}
    for req in rows:
        saved = read_trace(root, req, bindings[req["revision"]])
        ids = saved["response_ids"]
        ref = reference.setdefault(req["revision"], ids)
        common = next((i for i, (a, b) in enumerate(zip(ids, ref)) if a != b), min(len(ids), len(ref)))
        req["greedy_prefix_matches"] = common
        req["tokens_sha256"] = hashlib.sha256(json.dumps(ids).encode()).hexdigest()
        req["processor_hits"] = saved["processor_hits"]


def paired_audit(output):
    """Compare only tokens conditioned on identical prefixes against a single-slot run."""
    summary = json.loads((output / "results.json").read_text())
    trials = summary["trials"]
    baseline = next(i for i, trial in enumerate(trials) if trial["width"] == 1)
    labels = [read_binding(output / "registry", name) for name in summary["versions"]]
    bindings = {label["revision"]: label for label in labels}
    reference = {}
    reports = []
    for i in [baseline, *(k for k in range(len(trials)) if k != baseline)]:
        trial = trials[i]
        root = output / f"trial-{i}-slots-{trial['width']}" / "traces"
        deltas, differences = [], []
        count = 0
        for row in trial["rows"]:
            for req in [row["long"], *row["short"]]:
                alias = bindings[req["revision"]]
                if alias["weight_sha256"] != summary["versions"][alias["alias"]]:
                    raise ValueError("Changed binding")
                saved = read_trace(root, req, alias)
                name = req["request"]
                if i == baseline:
                    reference[name] = saved
                ref = reference[name]
                if any(
                    saved[k] != ref[k]
                    for k in (
                        "prompt_ids",
                        "vision_layout",
                        "vision_refs",
                        "policy_version",
                        "policy_revision",
                        "model_alias",
                    )
                ):
                    raise ValueError("Different inputs or behavior version")
                for j, (a, b) in enumerate(zip(ref["response_ids"], saved["response_ids"], strict=True)):
                    if a != b:
                        differences.append(
                            dict(
                                request=name,
                                revision=req["revision"],
                                common=j,
                                token_ids=[a, b],
                                chosen_logps=[ref["old_logps"][j], saved["old_logps"][j]],
                            )
                        )
                        break
                    deltas.append(abs(ref["old_logps"][j] - saved["old_logps"][j]))
                count += 1
        if count != len(reference):
            raise ValueError("Unpaired requests")
        reports.append(
            dict(
                index=i,
                slots=trial["width"],
                requests=count,
                differences=differences,
                compared_tokens=len(deltas),
                max_abs_logp=max(deltas, default=None),
                mean_abs_logp=sum(deltas) / len(deltas) if deltas else None,
            )
        )
    store_json(output / "audit.json", dict(reference=baseline, comparisons=reports))


def measure(args, width, images, entries, iteration):
    args.backend_options = dict(max_loras_per_batch=width)
    if iteration in args.graph_trials:
        args.backend_options["vllm_compilation"] = dict(
            mode=0, cudagraph_mode="FULL_DECODE_ONLY", cudagraph_capture_sizes=list(range(1, args.fanout + 2))
        )
    if args.prefix_trials is not None:
        args.backend_options["prefix_caching"] = iteration in args.prefix_trials
    folder = args.output / f"trial-{iteration}-slots-{width}"
    traces = folder / "traces"
    traces.mkdir(parents=True)
    endpoint = f"http://127.0.0.1:{args.port}"
    rows, warmups = [], []
    launch = time.monotonic()
    with serve_policy(args, folder, traces, args.output / "registry", entries[0]):
        restore_served_binding(endpoint, entries[1])
        startup = time.monotonic() - launch
        for idx, entry in enumerate(entries):
            warmups.append(request(endpoint, entry, images, f"warm-{idx}", args.short))
        with ThreadPoolExecutor(max_workers=args.fanout + 1) as pool:
            for repeat in range(args.repeats):
                first = repeat % 2
                slow = pool.submit(request, endpoint, entries[first], images, f"long-{repeat}", args.long)
                time.sleep(args.delay_ms / 1000)
                fast = [
                    pool.submit(
                        request, endpoint, entries[1 - first], images, f"short-{repeat}-{i}", args.short
                    )
                    for i in range(args.fanout)
                ]
                head = slow.result()
                tail = [item.result() for item in fast]
                if (
                    min(x["start"] for x in tail) < head["start"]
                    or max(x["start"] for x in tail) >= head["end"]
                ):
                    raise RuntimeError("The comparison requests did not overlap")
                wall = (max([head["end"], *[v["end"] for v in tail]]) - head["start"]) / 1e6
                rows.append(
                    dict(
                        long=head,
                        short=tail,
                        makespan_ms=wall,
                        short_finished_first=sum(x["end"] < head["end"] for x in tail),
                    )
                )
                print(
                    width,
                    repeat,
                    round(head["latency_ms"]),
                    [round(x["latency_ms"]) for x in tail],
                    flush=True,
                )
    audit(
        traces,
        {e["revision"]: e for e in entries},
        warmups + [x for r in rows for x in (r["long"], *r["short"])],
    )
    data = dict(
        width=width,
        options=args.backend_options,
        startup_s=startup,
        rows=rows,
        warmups=warmups,
        long_ms=percentiles(r["long"]["latency_ms"] for r in rows),
        short_ms=percentiles(req["latency_ms"] for r in rows for req in r["short"]),
        short_finished_first=sum(r["short_finished_first"] for r in rows),
        decode_tokens_s=(args.long + args.short * args.fanout)
        * len(rows)
        * 1000
        / sum(r["makespan_ms"] for r in rows),
    )
    store_json(folder / "trial.json", data)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--python", required=True, help="ManiSkill interpreter")
    parser.add_argument("--model", required=True)
    parser.add_argument("--aliases", nargs=2, required=True)
    parser.add_argument("--policy-gpu", type=int, required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--memory-fraction", type=float, default=0.4)
    parser.add_argument("--order", type=int, nargs="+", default=[1, 2, 2, 1])
    parser.add_argument("--repeats", type=int, default=6)
    parser.add_argument("--long", type=int, default=160)
    parser.add_argument("--short", type=int, default=16)
    parser.add_argument("--fanout", type=int, default=3)
    parser.add_argument("--delay-ms", type=int, default=200)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument(
        "--graph-trials", nargs="*", type=int, default=[], help="Zero-based CUDA graph trials"
    )
    parser.add_argument("--prefix-trials", nargs="*", type=int, help="Zero-based trials with prefix caching")
    args = parser.parse_args()
    if set(args.graph_trials + (args.prefix_trials or [])) - set(range(len(args.order))):
        parser.error("A trial index is outside --order")
    if len(set(args.aliases)) != 2 or not (
        args.long > args.short > 0 and args.fanout > 0 and args.repeats > 0
    ):
        parser.error("Provide two distinct aliases and positive sizes")
    args.max_lag, args.render_gpus, args.max_sequences = 2, [args.policy_gpu], args.fanout + 1
    args.startup_timeout, args.max_model_len, args.processor_cache = 360, 4096, 0.5
    registry = args.output / "registry"
    args.output.mkdir(parents=True)
    entries = [read_binding(args.run / "registry", alias) for alias in args.aliases]
    if len({verify_weight(entry) for entry in entries}) != 2:
        raise ValueError("Require two different LoRA checkpoints")
    registry.mkdir()
    for entry in entries:
        store_json(binding_path(registry, entry["alias"]), entry, immutable=True)
    images = scene(args)
    results = []
    for index, slots in enumerate(args.order):
        results.append(measure(args, slots, images, entries, index))
        summary = dict(
            versions={e["alias"]: e["weight_sha256"] for e in entries},
            scene=[hashlib.sha256(im.encode()).hexdigest() for im in images],
            timings=dict(
                long=args.long,
                short=args.short,
                delay_ms=args.delay_ms,
                fanout=args.fanout,
                repeats=args.repeats,
                order=args.order,
            ),
            trials=results,
        )
        store_json(args.output / "results.json", summary)
    if 1 in args.order:
        paired_audit(args.output)


if __name__ == "__main__":
    main()
