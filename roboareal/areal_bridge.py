"""Reuse AReaL's OpenAI proxy / black-box agent workflow and adapt its exports.

RoboAReaL does not replace the LLM proxy. AReaL owns session keys, OpenAI /
Anthropic protocol translation, token+logprob recording, reward propagation and
multi-turn interaction trees. This module is the thin boundary: it probes the
installed AReaL version, constructs upstream OpenAIProxyWorkflow objects, and
converts exported InteractionWithTokenLogpReward records into RoboAReaL's
portable multimodal trace format when a recipe needs it.
"""

from __future__ import annotations

import importlib
import importlib.util
import inspect
import json
import re
import time
import uuid


def _present(name):
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ModuleNotFoundError):
        return False


def probe_areal():
    """Return a machine-readable compatibility report for the installed AReaL."""
    report = {
        "installed": False,
        "version": None,
        "components": {},
        "missing": [],
        "proxy_modes": [],
        "workflow_instantiation": {},
    }
    if not _present("areal"):
        report["missing"].append("areal")
        return report
    report["installed"] = True
    try:
        from importlib.metadata import version

        report["version"] = version("areal")
    except Exception:
        try:
            import areal

            report["version"] = getattr(areal, "__version__", None)
        except Exception:
            pass
    required = {
        "OpenAIProxyWorkflow": "areal.experimental.openai.proxy.workflow",
        "OpenAIProxyClient": "areal.experimental.openai.proxy.client_session",
        "proxy_rollout_server": "areal.experimental.openai.proxy.proxy_rollout_server",
        "ArealOpenAI": "areal.experimental.openai.client",
        "InteractionWithTokenLogpReward": "areal.experimental.openai.types",
        "RemotevLLMEngine": "areal.engine.vllm_remote",
        "VLLMWorkerExtension": "areal.engine.vllm_ext.vllm_worker_extension",
    }
    for name, module in required.items():
        try:
            loaded = importlib.import_module(module)
            # AReaL 2.1.1 exports a FastAPI app from this module.
            present = hasattr(loaded, "app" if name == "proxy_rollout_server" else name)
        except Exception as exc:
            present = False
            report.setdefault("import_errors", {})[module] = f"{type(exc).__name__}: {exc}"
        report["components"][name] = present
        if not present:
            report["missing"].append(name)
    if report["components"].get("OpenAIProxyWorkflow"):
        cls = importlib.import_module("areal.experimental.openai.proxy.workflow").OpenAIProxyWorkflow
        signature = inspect.signature(cls.__init__)
        report["workflow_signature"] = list(signature.parameters)
        if "mode" in signature.parameters:
            report["proxy_modes"] = ["inline", "subproc"]
            if "proxy_gateway_addr" in signature.parameters:
                report["proxy_modes"].append("online")

        class Dummy:
            async def run(self, data, **kwargs):
                return 0.0

        for mode in report["proxy_modes"]:
            try:
                if mode == "online":
                    cls(mode=mode, proxy_gateway_addr="http://127.0.0.1:1")
                else:
                    cls(mode=mode, agent=Dummy(), proxy_addr="http://127.0.0.1:1")
                report["workflow_instantiation"][mode] = "ok"
            except Exception as exc:
                report["workflow_instantiation"][mode] = f"{type(exc).__name__}: {exc}"
    return report


def make_openai_proxy_workflow(
    *,
    mode="subproc",
    agent=None,
    proxy_addr="",
    proxy_gateway_addr=None,
    admin_api_key="roboareal-local-key",
    **kwargs,
):
    """Build upstream OpenAIProxyWorkflow without forking its implementation."""
    if mode == "online":
        from areal.experimental.openai.proxy import OpenAIProxyWorkflow

        return OpenAIProxyWorkflow(
            mode=mode, proxy_gateway_addr=proxy_gateway_addr, admin_api_key=admin_api_key, **kwargs
        )
    if agent is None:
        raise ValueError("inline/subproc proxy mode needs an agent with async run()")
    from areal.experimental.openai.proxy import OpenAIProxyWorkflow

    return OpenAIProxyWorkflow(
        mode=mode, agent=agent, proxy_addr=proxy_addr, admin_api_key=admin_api_key, **kwargs
    )


def _safe_id(value):
    value = re.sub(r"[^a-zA-Z0-9_-]", "_", str(value or ""))
    return value[:180] or uuid.uuid4().hex


def interaction_to_trace(
    interaction,
    trace_dir,
    *,
    alias,
    revision,
    policy_version,
    image_token_id=None,
    request_id=None,
    capture=None,
    session_digest=None,
):
    """Convert one upstream token+logp interaction to a portable multimodal trace.

    Returns the trace dict and writes <trace_dir>/<request_id>.pt.  The
    conversion preserves actual prompt/output token IDs, old log probabilities,
    image tensor payloads, image span layout and policy identity.
    """
    from pathlib import Path
    from .inference.features import archive_images, write_trace
    from .trajectory import Turn

    trace_dir = Path(trace_dir)
    trace_dir.mkdir(parents=True, exist_ok=True)
    tensor = interaction.to_tensor_dict()
    ids = tensor["input_ids"].squeeze(0).tolist()
    mask = tensor["loss_mask"].squeeze(0).tolist()
    logps = tensor["logprobs"].squeeze(0).tolist()
    split = next((i for i, flag in enumerate(mask) if flag), None)
    if split is None or split == 0 or split == len(ids):
        raise ValueError("Interaction has no prompt/output boundary")
    prompt_ids, response_ids = ids[:split], ids[split:]
    old_logps = logps[split:]
    if len(old_logps) != len(response_ids) or any(flag == 0 for flag in mask[split:]):
        raise ValueError("Interaction loss mask is not a pure response suffix")
    Turn(tuple(prompt_ids), tuple(response_ids), tuple(old_logps), policy_version)
    versions = tensor.get("versions")
    if versions is not None:
        values = versions.flatten().tolist()
        if len(values) != len(ids) or any(v != revision for v in values[split:]):
            raise ValueError("Proxy export contains unpinned response tokens")
    elif capture is not None:
        raise ValueError("Missing token versions in proxy export")
    mm_types = tensor.get("mm_token_type_ids")
    spans = []
    if mm_types is not None or image_token_id is not None:
        if mm_types is not None and mm_types.numel() != len(ids):
            raise ValueError("Invalid multimodal token mask length")
        values = (
            mm_types.flatten().tolist()[:split]
            if mm_types is not None
            else [int(token == image_token_id) for token in prompt_ids]
        )
        if any(x not in (0, 1) for x in values):
            raise ValueError("Only image payloads are supported by this trace format")
        start = None
        for i, flag in enumerate(values + [0]):
            if flag and start is None:
                start = i
            elif not flag and start is not None:
                spans.append([start, i - start])
                start = None
        if image_token_id is not None:
            visual = [int(token == image_token_id) for token in prompt_ids]
            expected = [0] * split
            for off, length in spans:
                expected[off : off + length] = [1] * length
            if visual != expected:
                raise ValueError("AReaL mm_token_type_ids disagree with image_token_id positions")
    mm = None
    if tensor.get("multi_modal_input"):
        candidate = tensor["multi_modal_input"][0]
        if isinstance(candidate, dict) and candidate:
            mm = {
                k: v.detach().cpu().clone()
                for k, v in candidate.items()
                if k in ("pixel_values", "image_grid_thw")
            }
    if spans:
        if not mm or set(mm) != {"pixel_values", "image_grid_thw"}:
            raise ValueError("Image spans need pixel_values and image_grid_thw")
        if len(mm["image_grid_thw"]) != len(spans):
            raise ValueError("Image grid count does not match spans")
    elif mm:
        raise ValueError("Proxy exported image tensors without image tokens")
    else:
        mm = {}
    request_id = _safe_id(request_id or interaction.interaction_id)
    created = getattr(interaction, "created_at", None)
    now = time.time_ns()
    captured = int(created * 1e9) if created is not None else now
    trace = dict(
        request_id=request_id,
        prompt_ids=prompt_ids,
        response_ids=response_ids,
        old_logps=old_logps,
        vision_layout={"image": spans},
        vision=mm,
        processor_hit=False,
        policy_revision=int(revision),
        policy_version=str(policy_version),
        model_alias=str(alias),
        captured_at_ns=captured,
        completed_at_ns=max(now, captured),
        finish_reason=getattr(getattr(interaction, "completion", None), "choices", [None])[0].finish_reason
        if getattr(interaction, "completion", None) is not None
        and getattr(interaction.completion, "choices", None)
        else "stop",
    )
    if capture is not None:
        trace["captured_at_ns"], trace["completed_at_ns"] = capture.consume(
            prompt_ids, response_ids, old_logps
        )
    if session_digest is not None:
        if trace_dir.parent.name != "sessions" or trace_dir.name != session_digest:
            raise ValueError("Trace directory does not match its scoped session")
        trace["session_digest"] = session_digest
        if mm:
            trace["vision_refs"] = archive_images(trace_dir.parents[1], trace.pop("vision"))
    destination = trace_dir / (request_id + ".pt")
    write_trace(destination, trace)
    return trace, destination


def interactions_to_episode(
    interactions,
    trace_dir,
    *,
    identity,
    case,
    alias,
    revision,
    policy_version,
    image_token_id=None,
    reward=None,
):
    """Turn an ordered AReaL interaction export into one RoboAReaL episode row."""
    if isinstance(interactions, dict):
        ordered = list(interactions.values())
    else:
        ordered = list(interactions)
    paths, rewards = [], []
    for index, interaction in enumerate(ordered):
        trace, path = interaction_to_trace(
            interaction,
            trace_dir,
            alias=alias,
            revision=revision,
            policy_version=policy_version,
            image_token_id=image_token_id,
            request_id=f"{identity}-t{index}",
        )
        paths.append(str(path))
        if interaction.reward is not None:
            rewards.append(float(interaction.reward))
    total = float(reward) if reward is not None else (rewards[-1] if rewards else 0.0)
    return dict(identity=str(identity), case=case, reward=total, turns=paths, policy_version=policy_version)


if __name__ == "__main__":
    print(json.dumps(probe_areal(), indent=2))
