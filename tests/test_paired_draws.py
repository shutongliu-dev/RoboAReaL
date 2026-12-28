from concurrent.futures import ThreadPoolExecutor
import asyncio
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from roboareal.inference.draws import audit, case_key, draw_seed, reserve, schedule, validate
from roboareal.inference.episodes import scoped_capture


class DrawTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.task = dict(seed=18, agent="a", params=[1, 2])
        self.plan = schedule(0)
        self.key = case_key(self.plan, self.task)

    def capture(self, alias):
        with scoped_capture(self.root, alias, draw_key=self.key) as (_, sid):
            directory = self.root / "sessions" / sid

            def request(_):
                req = SimpleNamespace(seed=None)
                data = reserve(directory, req)
                self.assertEqual(req.seed, data["sampling_seed"])
                return None, dict(
                    **data,
                    prompt_ids=[1, 2],
                    response_ids=[3],
                    vision_layout={"image": [[1, 1]]},
                    vision_ref="a" * 64,
                )

            with ThreadPoolExecutor(max_workers=4) as pool:
                calls = list(pool.map(request, range(10)))
        return directory, calls

    def test_draws_are_version_worker_and_task_order_independent(self):
        x, calls = self.capture("v0")
        y, more = self.capture("v200")
        left, right = audit(calls, self.key, x), audit(reversed(more), self.key, y)
        self.assertEqual(left, right)
        self.assertEqual(len({r["seed"] for r in left["draws"]}), 10)
        self.assertNotEqual(x, y)
        self.assertEqual(self.key, case_key(self.plan, dict(reversed(list(self.task.items())))))
        self.assertNotEqual(self.key, case_key(self.plan, dict(self.task, agent="b")))
        self.assertNotEqual(self.key, case_key(schedule(1), self.task))
        validate(json.loads(json.dumps(left)), self.plan, self.task)
        with self.assertRaisesRegex(ValueError, "schedule"):
            validate(left, schedule(1), self.task)
        with self.assertRaisesRegex(ValueError, "Unexpected"):
            validate(left, None, self.task)
        left["draws"][1]["seed"] += 1
        with self.assertRaisesRegex(ValueError, "receipt"):
            validate(left, self.plan, self.task)

    def test_reject_missing_duplicate_and_explicit_seeds(self):
        folder, calls = self.capture("v0")
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            audit(calls[1:], self.key, folder)
        with self.assertRaisesRegex(ValueError, "mismatched"):
            audit(calls[1:] + calls[1:2], self.key, folder)
        with self.assertRaisesRegex(ValueError, "explicit"):
            reserve(folder, SimpleNamespace(seed=0))
        for invalid in (-1, True, 2**63, "1"):
            with self.assertRaises(ValueError):
                schedule(invalid)
        with self.assertRaises(ValueError):
            draw_seed(self.key, -1)

    def test_rejections_must_be_a_proven_post_terminal_suffix(self):
        from roboareal.inference.draws import record_context_rejection

        directory, calls = self.capture("v0")
        for t in (200, 250):
            draw = reserve(directory, SimpleNamespace(seed=None))
            record_context_rejection(directory, dict(draw, captured_at_ns=t, session_digest=directory.name))
        for terminal in (None, 201):
            with self.assertRaisesRegex(ValueError, "post-terminal"):
                audit(calls, self.key, directory, terminal_ns=terminal)
        receipt = audit(calls, self.key, directory, terminal_ns=150)
        validate(receipt, self.plan, self.task)
        self.assertEqual(len(receipt["draws"]), 10)
        self.assertEqual([r["draw"] for r in receipt["rejected_after_terminal"]], [10, 11])
        receipt["rejected_after_terminal"][0]["sampling_seed"] += 1
        with self.assertRaises(ValueError):
            validate(receipt, self.plan, self.task)
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            audit(calls[:-1], self.key, directory, terminal_ns=150)
        draw = reserve(directory, SimpleNamespace(seed=None))
        calls.append((None, dict(calls[0][1], **draw)))
        with self.assertRaises(ValueError):
            audit(calls, self.key, directory, terminal_ns=150)

    def test_recorder_marks_only_input_validation_before_generation(self):
        from roboareal.backends.publication import binding_path, make_binding, store_json
        from roboareal.inference.recorder import install

        class Validation(ValueError):
            parameter = "input_tokens"

        class Chat:
            chat_completion_stream_generator = None

            async def render_chat_request(self, request):
                if request.stage == "render":
                    raise Validation()
                if request.stage == "other":
                    raise ValueError()
                return [], [{"prompt_token_ids": [1]}]

            async def create_chat_completion(self, request, raw_request):
                await self.render_chat_request(request)
                raise Validation()

        store_json(binding_path(self.root, "v0"), make_binding("v0", 0, "a" * 64, self.root))
        with (
            patch.dict(
                os.environ,
                ROBOAREAL_EXTERNAL_CAPTURE="1",
                ROBOAREAL_SCOPED_CAPTURE="1",
                ROBOAREAL_PAIRED_DRAWS="1",
            ),
            patch.dict("sys.modules", {"vllm.exceptions": SimpleNamespace(VLLMValidationError=Validation)}),
            scoped_capture(self.root, "v0", draw_key=self.key) as (secret, sid),
        ):
            install(Chat, self.root, self.root)
            raw = SimpleNamespace(headers={"authorization": "Bearer " + secret})
            for stage in ("render", "generation", "other"):
                req = SimpleNamespace(
                    request_id=stage, stage=stage, model="v0", n=1, seed=None, stream=False, top_logprobs=None
                )
                with self.assertRaises(ValueError):
                    asyncio.run(Chat().create_chat_completion(req, raw))
            files = list((self.root / "sessions" / sid).glob("rejected-*.json"))
            self.assertEqual([p.name for p in files], ["rejected-0.json"])
            self.assertEqual(json.loads(files[0].read_bytes())["sampling_seed"], draw_seed(self.key, 0))

    def test_prompt_hash_checks_vision_and_never_compares_unknown_pixels(self):
        folder, calls = self.capture("v0")
        rows = [c for _, c in sorted(calls, key=lambda x: x[1]["draw"])]
        rows[1]["vision_ref"] = "b" * 64
        rows[2].pop("vision_ref")
        receipt = audit(calls, self.key, folder)
        self.assertNotEqual(receipt["draws"][0]["prompt"], receipt["draws"][1]["prompt"])
        self.assertIsNone(receipt["draws"][2]["prompt"])
        with scoped_capture(self.root, "v0") as (_, sid):
            path = self.root / "sessions" / sid
            self.assertFalse((path / "draws").exists())
            self.assertFalse((path / "draw-key").exists())
