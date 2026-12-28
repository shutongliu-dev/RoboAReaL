"""Request-local token capture for native calls and opt-in external clients."""

from contextvars import ContextVar
import hashlib
import math
import os
from pathlib import Path
import re
import time

from roboareal.backends.publication import active_binding, read_binding, weight_kind
from roboareal.inference.streamed_tools import serving_view


def extract_input(engine_input, root=None):
    ids = list(engine_input["prompt_token_ids"])
    layout = engine_input.get("mm_placeholders") or {}
    if set(layout) - {"image"}:
        raise ValueError("Expected text and images only")
    spans = [[int(p.offset), int(p.length)] for p in layout.get("image", [])]
    kwargs = engine_input.get("mm_kwargs")
    if spans and root is not None:
        from .features import archive

        hashes = (engine_input.get("mm_hashes") or {}).get("image", [])
        if not all(hashes) or len(spans) != len(hashes) or len(kwargs["image"]) != len(spans):
            raise ValueError("Require one processor hash and item per image span")
        refs = {}
        hits = []
        # A repeated image can be a placeholder before its one materialized
        # occurrence in this prompt. Archive misses before resolving references.
        for key, item in zip(hashes, kwargs["image"], strict=True):
            hits.append(item is None)
            if item is None or key in refs:
                continue
            payload = item.get_data()
            if set(payload) != {"pixel_values", "image_grid_thw"}:
                raise ValueError("Unexpected image payload")
            grid = payload["image_grid_thw"].detach().cpu().reshape(1, 3)
            pixels = payload["pixel_values"].detach().cpu()
            if pixels.ndim != 2 or pixels.shape[0] != int(grid.prod()):
                raise ValueError("Processor rows do not match the image patch grid")
            refs[key] = archive(root, [key], dict(pixel_values=pixels.clone(), image_grid_thw=grid.clone()))
        keys = [refs[key] if key in refs else archive(root, [key], None) for key in hashes]
        stored = {"vision_ref": keys[0]} if len(keys) == 1 else {"vision_refs": keys}
        return dict(
            prompt_ids=ids,
            vision_layout={"image": spans},
            processor_hit=all(hits),
            processor_hits=sum(hits),
            **stored,
        )
    tensors = kwargs.get_data(device="cpu") if kwargs else {}
    if set(tensors) != ({"pixel_values", "image_grid_thw"} if spans else set()):
        raise ValueError("Incomplete image tensors. Disable multimodal processor caching")
    return dict(
        prompt_ids=ids,
        vision_layout={"image": spans},
        vision={k: v.detach().cpu().clone() for k, v in tensors.items()},
    )


def record_response(root, entry, trace, response):
    # vLLM echoes the first served-model-name for in-place full-weight servers
    # while LoRA responses echo the pinned adapter name. Identity is already
    # resolved from request.model and persisted in the trace.
    if len(response.choices) != 1 or (weight_kind(entry) == "lora" and response.model != entry["alias"]):
        raise ValueError(
            f"Unexpected completion for pinned policy: model={response.model!r}, choices={len(response.choices)}"
        )
    if response.prompt_token_ids != trace["prompt_ids"]:
        raise ValueError("Rendered and served prompt tokens differ")
    choice = response.choices[0]
    ids = list(choice.token_ids or ())
    logps = [float(row.logprob) for row in choice.logprobs.content]
    save_tokens(root, entry, trace, ids, logps, choice.finish_reason)


def save_tokens(root, entry, trace, ids, logps, reason):
    from .features import write_trace

    if not ids or len(logps) != len(ids) or not all(map(math.isfinite, logps)):
        raise ValueError("Expected one finite log probability per generated token")
    trace.update(
        response_ids=ids,
        old_logps=logps,
        finish_reason=reason,
        policy_version=entry["weight_sha256"][:16],
        policy_revision=entry["revision"],
        model_alias=entry["alias"],
        completed_at_ns=time.time_ns(),
    )
    directory = root
    if trace.get("session_digest") and os.getenv("ROBOAREAL_SCOPED_CAPTURE") == "1":
        directory = root / "sessions" / trace["session_digest"]
    destination = directory / (trace["request_id"] + ".pt")
    write_trace(destination, trace)


async def capture_deltas(source, trace, commit):
    """Observe vLLM DELTA outputs before reasoning and tool parsers rewrite text."""
    ids, logps = [], []
    terminal = False
    async for chunk in source:
        if terminal or len(chunk.outputs) != 1:
            raise ValueError("Expected one continuous response")
        if chunk.prompt_token_ids is not None and list(chunk.prompt_token_ids) != trace["prompt_ids"]:
            raise ValueError("Stream prompt mismatch")
        output = chunk.outputs[0]
        for token, scores in zip(output.token_ids, output.logprobs or (), strict=True):
            ids.append(int(token))
            logps.append(float(scores[token].logprob))
        if chunk.finished:
            if output.finish_reason not in ("stop", "length"):
                raise ValueError("Unsuccessful completion")
            terminal = True
            commit(ids, logps, output.finish_reason)
        yield chunk
    if not terminal:
        raise ValueError("Incomplete stream")


def install(chat, registry, traces):
    """Instrument only the policy server process. Concurrent requests keep separate captures."""
    original_render, original_complete = chat.render_chat_request, chat.create_chat_completion
    active = ContextVar("roboareal_request", default=None)
    external = os.environ.get("ROBOAREAL_EXTERNAL_CAPTURE") == "1"
    if external:
        original_stream = chat.chat_completion_stream_generator

        def stream(self, request, result_generator, request_id, model_name, *args, **kwargs):
            trace = active.get()
            entry = trace.pop("_binding")
            if weight_kind(entry) == "lora" and entry["alias"] != model_name:
                raise ValueError("Unexpected streaming adapter")
            # Sampling parameters already contain logprobs. Preserve client-facing fields.
            request.logprobs, request.top_logprobs = trace.pop("_requested")

            def commit(ids, logps, reason):
                save_tokens(traces, entry, trace, ids, logps, reason)

            source = capture_deltas(result_generator, trace, commit)
            return original_stream(
                serving_view(self, request), request, source, request_id, model_name, *args, **kwargs
            )

        chat.chat_completion_stream_generator = stream

    async def render(self, request):
        trace = active.get()
        try:
            rendered = await original_render(self, request)
        except ValueError as exc:
            # The renderer rejects oversized prompts before the engine can sample.
            # Do not classify failures during generation, streaming or persistence.
            if trace is not None and "draw" in trace and getattr(exc, "parameter", None) == "input_tokens":
                from vllm.exceptions import VLLMValidationError
                from .draws import record_context_rejection

                if isinstance(exc, VLLMValidationError):
                    record_context_rejection(traces / "sessions" / trace["session_digest"], trace)
            raise
        if trace is not None and isinstance(rendered, tuple):
            _, inputs = rendered
            if len(inputs) != 1:
                raise ValueError("Exactly one rendered prompt required")
            trace.update(extract_input(inputs[0], traces if os.getenv("ROBOAREAL_FEATURES") == "1" else None))
        return rendered

    async def complete(self, request, raw_request=None):
        name = request.request_id
        if not isinstance(name, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,200}", name):
            raise ValueError("Invalid trace identifier")
        if not external and (
            request.stream
            or not request.return_token_ids
            or not request.logprobs
            or request.top_logprobs is None
        ):
            raise ValueError("Collect non-streaming token IDs and log probabilities")
        # Fence publication: old full-weight aliases are not allowed to start a
        # new request while/after the single resident model is rewritten.
        if (registry / "updating.json").exists():
            raise ValueError("Policy publication in progress; retry")
        entry = read_binding(registry, request.model)
        if weight_kind(entry) == "full":
            current = active_binding(registry)
            if current["alias"] != entry["alias"] or current["weight_sha256"] != entry["weight_sha256"]:
                raise ValueError("Stale full-weight policy alias")
        trace = dict(request_id=name, captured_at_ns=time.time_ns())
        if external:
            auth = raw_request.headers.get("authorization", "")
            if not auth.startswith("Bearer ") or (request.n or 1) != 1:
                raise ValueError("Require a scoped client and one completion")
            trace.update(session_digest=hashlib.sha256(auth.encode()).hexdigest(), stream=request.stream)
            if os.getenv("ROBOAREAL_SCOPED_CAPTURE") == "1":
                admission = traces / "sessions" / trace["session_digest"] / "alias"
                if not admission.is_file() or admission.read_text() != entry["alias"]:
                    raise ValueError("Unknown session or mismatched policy alias")
                if os.getenv("ROBOAREAL_PAIRED_DRAWS") == "1":
                    from .draws import reserve

                    trace.update(reserve(admission.parent, request))
            if request.stream:
                trace.update(_binding=entry, _requested=(request.logprobs, request.top_logprobs))
            else:
                request.return_token_ids = True
            request.logprobs = True
            request.top_logprobs = request.top_logprobs or 0
        token = active.set(trace)
        try:
            response = await original_complete(self, request, raw_request)
            if getattr(response, "choices", None):
                record_response(traces, entry, trace, response)
            return response
        finally:
            active.reset(token)

    chat.render_chat_request = render
    chat.create_chat_completion = complete


def main():
    from vllm.entrypoints.openai.chat_completion.serving import OpenAIServingChat

    install(
        OpenAIServingChat, Path(os.environ["ROBOAREAL_POLICY_REGISTRY"]), Path(os.environ["ROBOAREAL_TRACES"])
    )
    if os.environ.get("ROBOAREAL_AREAL_SERVER") == "1":
        # Reuse AReaL's vLLM worker extension and /areal_* weight-update routes
        # for full-parameter NCCL/XCCL publication; our recorder hooks stay active.
        import runpy

        runpy.run_module("areal.engine.vllm_ext.areal_vllm_server", run_name="__main__")
        return
    import uvloop
    from vllm.entrypoints.openai import api_server

    api_server.cli_env_setup()
    parser = api_server.make_arg_parser(api_server.FlexibleArgumentParser())
    args = parser.parse_args()
    api_server.validate_parsed_serve_args(args)
    uvloop.run(api_server.run_server(args))


if __name__ == "__main__":
    main()
