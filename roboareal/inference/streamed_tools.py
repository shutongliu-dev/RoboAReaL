"""Deliver complete Qwen tool calls when vLLM merges streaming outputs.

vLLM 0.20.2 concatenates pending DELTA outputs whenever the API event loop falls
behind the engine. Its qwen3_coder parser advances one state per delta (start,
name, brace, parameters, end), so a merged delta can finish the stream with
arguments still unsent. We keep that parser and feed it every step it needs.
"""

import copy
from functools import lru_cache
import re

TAGS = ("<think>", "</think>", "<tool_call>", "</tool_call>")
_TAG = re.compile("|".join(TAGS))


def split_delta(text, ids, tags):
    """Isolate control tokens. `tags` maps their token IDs to their text."""
    marks = list(_TAG.finditer(text))
    at = [i for i, token in enumerate(ids) if token in tags]
    if [m.group() for m in marks] != [tags[ids[i]] for i in at]:
        return [(text, ids)]  # A tag spelled with ordinary tokens has no safe cut.
    pieces, char, token = [], 0, 0
    for mark, i in zip(marks, at):
        pieces += [(text[char : mark.start()], ids[token:i]), (mark.group(), ids[i : i + 1])]
        char, token = mark.end(), i + 1
    pieces.append((text[char:], ids[token:]))
    return [p for p in pieces if p[0] or p[1]] or [(text, ids)]


def merge_messages(messages):
    """Combine native deltas so that each engine output still yields one chunk."""
    messages = [m for m in messages if m is not None]
    if not messages:
        return None
    merged = messages[0]
    for message in messages[1:]:
        for field in ("reasoning", "content"):
            if value := getattr(message, field):
                setattr(merged, field, (getattr(merged, field) or "") + value)
        for call in message.tool_calls:
            known = next((c for c in merged.tool_calls if c.index == call.index), None)
            if known is None:
                merged.tool_calls = [*merged.tool_calls, call]
            else:
                known.function.arguments = (known.function.arguments or "") + (call.function.arguments or "")
    return merged


class MergedDeltaParser:
    """Mixin over vLLM's DelegatingParser for the qwen3_coder tool parser."""

    @property
    def tool_parser(self):
        # The serving layer uses this only to patch unsent arguments into the last
        # chunk. It keeps one call and can append "{}", so it would damage a chunk
        # holding several calls. Nothing is unsent here. finish_reason is still
        # "tool_calls" because the serving layer also tracks streamed tool deltas.
        return None

    def parse_delta(self, delta_text, delta_token_ids, request, prompt_token_ids=None):
        vocab = self._tool_parser.vocab
        tags = {vocab[tag]: tag for tag in TAGS if tag in vocab}
        return merge_messages(
            [
                super(MergedDeltaParser, self).parse_delta(text, ids, request, prompt_token_ids)
                for text, ids in split_delta(delta_text, delta_token_ids, tags)
            ]
        )

    def extract_tool_calls_streaming(
        self,
        previous_text,
        current_text,
        delta_text,
        previous_token_ids,
        current_token_ids,
        delta_token_ids,
        request,
    ):
        step = super().extract_tool_calls_streaming
        messages = [
            step(
                previous_text,
                current_text,
                delta_text,
                previous_token_ids,
                current_token_ids,
                delta_token_ids,
                request,
            )
        ]
        # Every tool message advances the native state, so this ends once the parser
        # needs more text. The nonempty previous text prevents a state reset.
        while messages[-1] is not None and messages[-1].tool_calls:
            # One header, opening brace, parameter fragment and closing brace
            # per call. Never spin on an unexpected non-advancing parser.
            if len(messages) > 4 * (current_text.count("<tool_call>") + 1):
                raise RuntimeError("Qwen streaming tool parser did not settle")
            messages.append(
                step(
                    current_text,
                    current_text,
                    delta_text,
                    current_token_ids,
                    current_token_ids,
                    delta_token_ids,
                    request,
                )
            )
        return merge_messages(messages)


@lru_cache(maxsize=16)
def _parser_class(native):
    return type("MergedDelta" + native.__name__.lstrip("_"), (MergedDeltaParser, native), {})


def serving_view(chat, request):
    """Return `chat`, or a request-local view of it for automatic Qwen tool calls."""
    native = getattr(chat, "parser_cls", None)
    tool_parser = getattr(native, "tool_parser_cls", None)
    # Stop strings delay text relative to token IDs, so those requests stay native.
    if tool_parser is None or not request.tools or request.tool_choice not in (None, "auto") or request.stop:
        return chat
    # This adapter uses 0.20.2 parser internals. Leave other releases alone.
    import vllm

    if vllm.__version__.split("+")[0] != "0.20.2":
        return chat
    from vllm.tool_parsers.qwen3coder_tool_parser import Qwen3CoderToolParser

    if tool_parser is not Qwen3CoderToolParser:
        return chat
    view = copy.copy(chat)
    view.parser_cls = _parser_class(native)
    return view
