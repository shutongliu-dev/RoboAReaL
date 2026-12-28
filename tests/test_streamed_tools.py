"""Merged vLLM deltas must carry the same message as one-token deltas."""

import asyncio
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import random
import re
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from roboareal.inference.streamed_tools import serving_view, split_delta

try:
    HAS_VLLM = version("vllm").split("+")[0] == "0.20.2"
except PackageNotFoundError:
    HAS_VLLM = False
if HAS_VLLM:  # A broken installation must fail here instead of skipping.
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
    from vllm.entrypoints.openai.chat_completion.serving import OpenAIServingChat
    from vllm.logprobs import Logprob
    from vllm.outputs import CompletionOutput, RequestOutput
    from vllm.parser import ParserManager
    from vllm.sampling_params import RequestOutputKind
    from vllm.v1.engine.output_processor import RequestOutputCollector
else:
    OpenAIServingChat = object

EOS = "<|im_end|>"
PROGRAM = 'import json\nfor i in range(3):\n    print(json.dumps({"i": i}), "<b>")'
ARGUMENTS = {"program": PROGRAM, "timeout_s": 20}


def call_text(program=PROGRAM, timeout=20):
    return (
        f"<tool_call>\n<function=run_program>\n<parameter=program>\n{program}\n</parameter>\n"
        f"<parameter=timeout_s>\n{timeout}\n</parameter>\n</function>\n</tool_call>"
    )


TWO_CALLS = call_text() + "\n" + call_text("print('second')", 5)
TWO_ARGUMENTS = [ARGUMENTS, {"program": "print('second')", "timeout_s": 5}]
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "run_program",
            "parameters": {
                "type": "object",
                "properties": {"program": {"type": "string"}, "timeout_s": {"type": "integer"}},
            },
        },
    }
]


class Tokenizer:
    """Word tokens, with Qwen's control tags as single tokens."""

    def __init__(self):
        self.vocab = {}
        self.encode("<think></think><tool_call></tool_call>" + EOS)

    def encode(self, text):
        words = re.findall(r"</?(?:think|tool_call)>|<\|im_end\|>|\w+|\s|[^\w\s]", text)
        return [self.vocab.setdefault(word, len(self.vocab) + 100) for word in words]

    def get_vocab(self):
        return dict(self.vocab)

    def decode(self, ids):
        ids = [ids] if isinstance(ids, int) else ids
        words = {i: word for word, i in self.vocab.items()}
        return "".join(words[i] for i in ids)


class SelectionTests(unittest.TestCase):
    def test_tags_are_isolated_with_their_own_tokens(self):
        tags = {1: "<think>", 2: "</think>", 3: "<tool_call>", 4: "</tool_call>"}
        self.assertEqual(
            split_delta("why</think>\n\n<tool_call>body", [9, 2, 8, 3, 7, 6], tags),
            [("why", [9]), ("</think>", [2]), ("\n\n", [8]), ("<tool_call>", [3]), ("body", [7, 6])],
        )
        self.assertEqual(split_delta("</tool_call>", [4, 5], tags), [("</tool_call>", [4]), ("", [5])])
        for text, ids in (("", []), ("plain", [9]), ("spelled <tool_call>", [9, 8, 7])):
            with self.subTest(text=text):
                self.assertEqual(split_delta(text, ids, tags), [(text, ids)])

    def test_unaffected_requests_keep_the_original_serving_object(self):
        qwen = type("Parser", (), {"tool_parser_cls": object})
        affected = dict(tools=TOOLS, tool_choice="auto", stop=[])
        named = {"type": "function", "function": {"name": "run_program"}}
        for parser, change in (
            (None, {}),
            (NS(tool_parser_cls=None), {}),
            (qwen, dict(tools=None)),
            (qwen, dict(tool_choice="none")),
            (qwen, dict(tool_choice="required")),
            (qwen, dict(tool_choice=named)),
            (qwen, dict(stop=["END"])),
        ):
            with self.subTest(parser=parser, change=change):
                chat = NS(parser_cls=parser)
                self.assertIs(serving_view(chat, NS(**dict(affected, **change))), chat)
        bare = NS()
        self.assertIs(serving_view(bare, NS(**affected)), bare)


@unittest.skipUnless(HAS_VLLM, "requires vLLM 0.20.2, CPU is sufficient")
class NativeStreamTests(unittest.TestCase):
    """Run vLLM's own collector, parsers and SSE generator. Only the engine is absent."""

    def setUp(self):
        self.tokenizer = Tokenizer()

    def chat(self, cls=OpenAIServingChat, tool="qwen3_coder"):
        chat = object.__new__(cls)
        chat.__dict__.update(
            use_harmony=False,
            enable_auto_tools=True,
            tool_call_id_type="random",
            response_role="assistant",
            tool_parser=ParserManager.get_tool_parser(tool, True),
            reasoning_parser_cls=ParserManager.get_reasoning_parser("qwen3"),
            parser_cls=ParserManager.get_parser(tool, "qwen3", True),
            enable_force_include_usage=False,
            enable_prompt_tokens_details=False,
            enable_log_outputs=False,
            enable_log_deltas=False,
            request_logger=None,
            return_tokens_as_token_ids=False,
        )
        return chat

    def request(self, **changes):
        return ChatCompletionRequest(
            **dict(
                dict(
                    model="v0",
                    messages=[{"role": "user", "content": "go"}],
                    tools=TOOLS,
                    stream=True,
                    stream_options={"include_usage": True},
                ),
                **changes,
            )
        )

    def prompt(self, thinking):
        return self.tokenizer.encode("<think>" if thinking else "<think></think>")

    async def source(self, ids, cuts, thinking, reason="stop"):
        """Queue one-token outputs in vLLM's collector, and drain it only at `cuts`."""
        queue = RequestOutputCollector(RequestOutputKind.DELTA, "r")
        for i, token in enumerate(ids, 1):
            text = self.tokenizer.decode(token)
            last = i == len(ids)
            queue.put(
                RequestOutput(
                    "r",
                    None,
                    self.prompt(thinking),
                    None,
                    [
                        CompletionOutput(
                            0,
                            "" if text == EOS else text,
                            [token],
                            None,
                            [{token: Logprob(-0.25, 1, text)}],
                            finish_reason=reason if last else None,
                        )
                    ],
                    last,
                )
            )
            if last or i in cuts:
                yield queue.get_nowait()

    def generate(self, chat, request, source, thinking):
        kwargs = {"enable_thinking": thinking}
        return chat.chat_completion_stream_generator(
            request,
            source,
            "chatcmpl-r",
            "v0",
            [],
            self.tokenizer,
            NS(),
            chat.reasoning_parser_cls(self.tokenizer, chat_template_kwargs=kwargs),
            chat_template_kwargs=kwargs,
        )

    async def assemble(self, stream):
        """Accumulate chunks as an OpenAI streaming client does."""
        result = dict(reasoning="", content="", calls={}, finish=None, token_ids=[], usage=None)
        async for event in stream:
            data = event.removeprefix("data: ").strip()
            if data == "[DONE]":
                return result
            chunk = json.loads(data)
            self.assertNotIn("error", chunk)
            result["usage"] = chunk.get("usage") or result["usage"]
            for choice in chunk["choices"]:
                self.assertIsNone(result["finish"], "delta after finish_reason")
                delta = choice["delta"]
                for field in ("reasoning", "content"):
                    result[field] += delta.get(field) or ""
                for part in delta.get("tool_calls") or ():
                    call = result["calls"].setdefault(part["index"], dict(id=None, name=None, arguments=""))
                    for field, value in (("id", part.get("id")), ("name", part["function"].get("name"))):
                        if value:
                            self.assertIsNone(call[field], "repeated " + field)
                            call[field] = value
                    call["arguments"] += part["function"].get("arguments") or ""
                result["token_ids"] += choice.get("token_ids") or []
                result["finish"] = choice.get("finish_reason")
        self.fail("Stream ended without [DONE]")

    def run_stream(self, ids, cuts, *, thinking=False, fixed=True, reason="stop", **changes):
        chat, request = self.chat(), self.request(**changes)
        serving = serving_view(chat, request) if fixed else chat
        return asyncio.run(
            self.assemble(self.generate(serving, request, self.source(ids, cuts, thinking, reason), thinking))
        )

    def message(self, result):
        """Everything except the random call IDs, whose form is checked here."""
        calls = [result["calls"][i] for i in sorted(result["calls"])]
        self.assertEqual(sorted(result["calls"]), list(range(len(calls))))
        self.assertEqual(len({c["id"] for c in calls}), len(calls))
        for call in calls:
            self.assertRegex(call["id"], r"^call_[0-9a-f]{24}$")
        return dict(result, calls=[(c["name"], c["arguments"]) for c in calls])

    def partitions(self, count):
        yield set()
        for i in range(1, count):
            yield {i}
        for size in range(2, 12):
            yield set(range(size, count, size))
        rng = random.Random(0)
        for _ in range(50):
            yield set(rng.sample(range(1, count), rng.randrange(1, count)))

    def assert_partition_independent(self, ids, **kwargs):
        # vLLM's parser is correct for single tokens, so it provides the reference.
        reference = self.message(self.run_stream(ids, set(range(len(ids))), fixed=False, **kwargs))
        for cuts in self.partitions(len(ids)):
            with self.subTest(cuts=sorted(cuts)):
                self.assertEqual(self.message(self.run_stream(ids, cuts, **kwargs)), reference)
        return reference

    def test_unpatched_vllm_loses_arguments(self):
        """If this fails after a vLLM upgrade, check whether the workaround is obsolete."""
        ids = self.tokenizer.encode(call_text() + EOS)
        self.assertEqual(self.run_stream(ids, set(), fixed=False)["calls"], {})
        lost = self.run_stream(ids, {1}, fixed=False)
        self.assertEqual((lost["calls"][0]["name"], lost["calls"][0]["arguments"]), ("run_program", "{}"))
        self.assertEqual(lost["finish"], "tool_calls")

    def test_every_partition_preserves_the_message(self):
        cases = {
            "parallel calls": (False, "Moving now.\n" + TWO_CALLS, "", "Moving now.\n", TWO_ARGUMENTS),
            "closed reasoning": (
                True,
                "Look first.</think>\n\n" + TWO_CALLS,
                "Look first.",
                "\n\n",
                TWO_ARGUMENTS,
            ),
            "implicit reasoning end": (True, "Look first." + call_text(), "Look first.", "", [ARGUMENTS]),
            "plain text": (False, "The <b>cube</b> is placed.", "", "The <b>cube</b> is placed.", []),
            "reasoned text": (True, "Check it.</think>Done.", "Check it.", "Done.", []),
        }
        for name, (thinking, text, reasoning, content, arguments) in cases.items():
            with self.subTest(name):
                ids = self.tokenizer.encode(text + EOS)
                result = self.assert_partition_independent(ids, thinking=thinking, return_token_ids=True)
                self.assertEqual((result["reasoning"], result["content"]), (reasoning, content))
                self.assertEqual([json.loads(a) for _, a in result["calls"]], arguments)
                self.assertEqual(result["finish"], "tool_calls" if arguments else "stop")
                self.assertEqual(result["token_ids"], ids)
                self.assertEqual(result["usage"]["completion_tokens"], len(ids))

    def test_arguments_match_the_native_final_parser(self):
        parser = ParserManager.get_tool_parser("qwen3_coder", True)(self.tokenizer, self.request().tools)
        final = parser.extract_tool_calls(TWO_CALLS, self.request())
        result = self.message(self.run_stream(self.tokenizer.encode(TWO_CALLS + EOS), set()))
        self.assertEqual(result["calls"], [(c.function.name, c.function.arguments) for c in final.tool_calls])

    @unittest.skipUnless(os.environ.get("ROBOAREAL_TEST_PROCESSOR"), "requires Qwen tokenizer")
    def test_qwen_tokenizer_preserves_program_with_merged_output(self):
        from transformers import AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(
            os.environ["ROBOAREAL_TEST_PROCESSOR"], local_files_only=True
        )
        ids = self.tokenizer.encode(TWO_CALLS + EOS, add_special_tokens=False)
        self.assertEqual(self.tokenizer.decode(ids), TWO_CALLS + EOS)
        for cuts in (set(), {1}, {len(ids) - 1}, set(range(0, len(ids), 3))):
            with self.subTest(cuts=cuts):
                result = self.message(self.run_stream(ids, cuts, return_token_ids=True))
                self.assertEqual([json.loads(a) for _, a in result["calls"]], TWO_ARGUMENTS)
                self.assertEqual(result["token_ids"], ids)

    def test_truncated_program_is_never_completed(self):
        ids = self.tokenizer.encode(call_text().partition("range")[0])
        result = self.assert_partition_independent(ids, reason="length")
        self.assertEqual(result["calls"], [("run_program", "{")])

    def test_other_tool_parsers_and_shared_state_are_untouched(self):
        request = self.request()
        hermes = self.chat(tool="hermes")
        self.assertIs(serving_view(hermes, request), hermes)
        qwen = self.chat()
        native, view = qwen.parser_cls, serving_view(qwen, request)
        self.assertIsNot(view, qwen)
        self.assertIs(qwen.parser_cls, native)
        self.assertIs(view.tool_parser, qwen.tool_parser)
        self.assertIs(view.parser_cls, serving_view(qwen, request).parser_cls)
        with patch("vllm.__version__", "0.21.0"):
            self.assertIs(serving_view(qwen, request), qwen)

    def test_recorder_streams_arguments_and_keeps_sampled_tokens_and_draw(self):
        from roboareal.backends.publication import binding_path, make_binding, store_json
        from roboareal.inference.draws import case_key, draw_seed, schedule
        from roboareal.inference.episodes import scoped_capture
        from roboareal.inference.features import load_trace
        from roboareal.inference.recorder import install

        case = self
        ids = self.tokenizer.encode("Moving now.\n" + TWO_CALLS + EOS)

        class Chat(OpenAIServingChat):
            async def render_chat_request(self, request):
                return [], [{"prompt_token_ids": case.prompt(False)}]

            async def create_chat_completion(self, request, raw_request=None):
                await self.render_chat_request(request)
                return case.generate(self, request, case.source(ids, {5}, False), False)

        async def exchange(secret):
            raw = NS(headers={"authorization": "Bearer " + secret})
            stream = await self.chat(Chat).create_chat_completion(self.request(request_id="turn"), raw)
            return await self.assemble(stream)

        key = case_key(schedule(0), dict(seed=18))
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(
                os.environ,
                ROBOAREAL_EXTERNAL_CAPTURE="1",
                ROBOAREAL_SCOPED_CAPTURE="1",
                ROBOAREAL_PAIRED_DRAWS="1",
                ROBOAREAL_FEATURES="0",
            ),
        ):
            root = Path(tmp)
            store_json(binding_path(root, "v0"), make_binding("v0", 0, "a" * 64, root))
            install(Chat, root, root)
            with scoped_capture(root, "v0", draw_key=key) as (secret, sid):
                result = self.message(asyncio.run(exchange(secret)))
            trace = load_trace(root / "sessions" / sid / "turn.pt")
        self.assertEqual([json.loads(a) for _, a in result["calls"]], TWO_ARGUMENTS)
        self.assertEqual(result["content"], "Moving now.\n")
        self.assertEqual(trace["response_ids"], ids)
        self.assertEqual(trace["old_logps"], [-0.25] * len(ids))
        self.assertEqual(trace["finish_reason"], "stop")
        self.assertEqual((trace["draw"], trace["sampling_seed"]), (0, draw_seed(key, 0)))


if __name__ == "__main__":
    unittest.main()
