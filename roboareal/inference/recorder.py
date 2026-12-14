"""Request-local trace recording for vLLM's non-streaming OpenAI chat API."""
from contextvars import ContextVar
import math
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
import time

from roboareal.backends.publication import active_binding, read_binding, weight_kind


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
        if len(hashes)!=1 or len(spans)!=1 or not hashes[0]:
            raise ValueError("The cached recorder requires a single processor image hash")
        missing = kwargs["image"][0] is None
        payload = None
        if not missing:
            payload = {k:v.detach().cpu().clone() for k,v in kwargs.get_data(device="cpu").items()}
            if set(payload)!={"pixel_values","image_grid_thw"}:
                raise ValueError("Unexpected image payload")
        return dict(prompt_ids=ids,vision_layout={"image":spans},
                    vision_ref=archive(root,hashes,payload),processor_hit=missing)
    tensors = kwargs.get_data(device="cpu") if kwargs else {}
    if set(tensors) != ({"pixel_values", "image_grid_thw"} if spans else set()):
        raise ValueError("Incomplete image tensors. Disable multimodal processor caching")
    return dict(prompt_ids=ids, vision_layout={"image": spans},
                vision={k: v.detach().cpu().clone() for k, v in tensors.items()})


def record_response(root, entry, trace, response):
    import torch

    # vLLM echoes the first served-model-name for in-place full-weight servers
    # while LoRA responses echo the pinned adapter name. Identity is already
    # resolved from request.model and persisted in the trace.
    if len(response.choices) != 1 or (weight_kind(entry) == "lora" and response.model != entry["alias"]):
        raise ValueError(f"Unexpected completion for pinned policy: model={response.model!r}, choices={len(response.choices)}")
    if response.prompt_token_ids != trace["prompt_ids"]:
        raise ValueError("Rendered and served prompt tokens differ")
    choice = response.choices[0]
    ids = list(choice.token_ids or ())
    logps = [float(row.logprob) for row in choice.logprobs.content]
    if not ids or len(logps) != len(ids) or not all(map(math.isfinite, logps)):
        raise ValueError("Expected one finite log probability per generated token")
    trace.update(response_ids=ids, old_logps=logps, finish_reason=choice.finish_reason,
                 policy_version=entry["weight_sha256"][:16], policy_revision=entry["revision"],
                 model_alias=entry["alias"], completed_at_ns=time.time_ns())
    destination = root / (trace["request_id"] + ".pt")
    with NamedTemporaryFile(dir=root, delete=False) as output:
        tmp = Path(output.name)
        try:
            torch.save(trace, output)
            output.flush()
            os.fsync(output.fileno())
            output.close()
            destination.hardlink_to(tmp)
        finally:
            tmp.unlink(missing_ok=True)


def install(chat, registry, traces):
    """Instrument only the policy server process. Concurrent requests keep separate captures."""
    original_render, original_complete = chat.render_chat_request, chat.create_chat_completion
    active = ContextVar("roboareal_request", default=None)

    async def render(self, request):
        rendered = await original_render(self, request)
        trace = active.get()
        if trace is not None and isinstance(rendered, tuple):
            _, inputs = rendered
            if len(inputs) != 1:
                raise ValueError("Exactly one rendered prompt required")
            trace.update(extract_input(inputs[0],traces if os.getenv("ROBOAREAL_FEATURES")=="1" else None))
        return rendered

    async def complete(self, request, raw_request=None):
        name = request.request_id
        if not isinstance(name, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,200}", name):
            raise ValueError("Invalid trace identifier")
        if request.stream or not request.return_token_ids or not request.logprobs or request.top_logprobs is None:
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

    install(OpenAIServingChat, Path(os.environ["ROBOAREAL_POLICY_REGISTRY"]),
            Path(os.environ["ROBOAREAL_TRACES"]))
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
