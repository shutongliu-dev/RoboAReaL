import asyncio
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from roboareal.inference.areal_proxy import (
    Capture,
    PinnedEngine,
    ProxyRoutes,
    check_robot_sampling,
    serve_proxy,
)


class CaptureTests(unittest.TestCase):
    def test_sampling_requires_untruncated_policy_probabilities(self):
        defaults = dict(temperature=1.0, top_p=1.0, top_k=100_000_000, frequency_penalty=0.0, greedy=False)
        check_robot_sampling(NS(**defaults))
        for key, value in dict(
            temperature=0.2, top_p=0.85, top_k=10, frequency_penalty=0.1, greedy=True
        ).items():
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "untruncated"):
                check_robot_sampling(NS(**dict(defaults, **{key: value})))

    def test_token_provenance_and_complete_export(self):
        track = Capture(3)
        result = NS(input_tokens=[1, 2], output_tokens=[3], output_logprobs=[-0.1], output_versions=[2])
        with self.assertRaisesRegex(ValueError, "versions"):
            track.append(result, 4, 5)
        result.output_versions = [3]
        track.append(result, 4, 5)
        with self.assertRaisesRegex(ValueError, "unexported"):
            track.check()
        with self.assertRaisesRegex(ValueError, "match"):
            track.consume([1, 2], [4], [-0.1])
        self.assertEqual(track.consume([1, 2], [3], [-0.1]), (4, 5))
        track.check()

    @unittest.skipUnless(importlib.util.find_spec("starlette"), "requires ASGI dependencies")
    def test_generation_capability_separation(self):
        async def exercise():
            class Service:
                def get_version(self):
                    return 77

            class Bound(PinnedEngine, Service):
                pass

            engine = Bound()

            async def upstream(scope, recv, send):
                self.assertEqual(engine.get_version(), 3)
                self.assertEqual(dict(scope["headers"])[b"x-session-id"], b"trusted")
                self.assertEqual(dict(scope["headers"])[b"authorization"], b"Bearer upstream")
                await send({"type": "http.response.start", "status": 200})

            async def request(path, key):
                sent = []

                async def send(row):
                    sent.append(row)

                await routes(
                    dict(
                        type="http",
                        method="POST",
                        path=path,
                        headers=[(b"authorization", b"Bearer " + key.encode()), (b"x-session-id", b"wrong")],
                    ),
                    None,
                    send,
                )
                return sent[0]["status"]

            routes = ProxyRoutes(upstream)
            capture = Capture(3)
            with routes.grant(capture, "trusted", "upstream", "session-token") as key:
                self.assertEqual(await request("/v1/chat/completions", key), 200)
                self.assertEqual(await request("/v1/messages", key), 200)
                self.assertEqual(await request("/call", key), 404)
                self.assertEqual(await request("/set_env", key), 404)
                self.assertEqual(await request("/v1/responses", "unissued"), 401)
            self.assertEqual(await request("/v1/chat/completions", key), 401)
            self.assertEqual(engine.get_version(), 77)
            capture.check()

        asyncio.run(exercise())

    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires torch")
    def test_strict_export_rejects_mixed_versions_and_missing_pixels(self):
        import torch
        from roboareal.areal_bridge import interaction_to_trace

        tensors = {
            "input_ids": torch.tensor([[2, 1, 5]]),
            "versions": torch.tensor([[-1, -1, 4]]),
            "logprobs": torch.tensor([[0.0, 0.0, -0.8]]),
            "loss_mask": torch.tensor([[0, 0, 1]]),
        }
        item = NS(to_tensor_dict=lambda: tensors, interaction_id="row")
        with TemporaryDirectory() as tmp:

            def convert():
                return interaction_to_trace(
                    item, tmp, alias="v5", revision=5, policy_version="v", image_token_id=2
                )

            with self.assertRaisesRegex(ValueError, "unpinned"):
                convert()
            tensors["versions"][0, 2] = 5
            tensors["loss_mask"] = torch.tensor([[0, 0, 1, 1]])
            with self.assertRaisesRegex(ValueError, "suffix"):
                convert()
            tensors["loss_mask"] = torch.tensor([[0, 0, 1]])
            with self.assertRaisesRegex(ValueError, "spans"):
                convert()
            tensors["multi_modal_input"] = [
                {"pixel_values": torch.zeros(4, 3), "image_grid_thw": torch.tensor([[1, 2, 2]])}
            ]
            trace, _ = convert()
            self.assertEqual(trace["vision_layout"]["image"], [[0, 1]])
            with self.assertRaises(FileExistsError):
                convert()


@unittest.skipUnless(os.getenv("ROBOAREAL_TEST_PROCESSOR"), "set ROBOAREAL_TEST_PROCESSOR for upstream proxy")
class UpstreamProxyTests(unittest.TestCase):
    def _lost_start(self, proxy, engine, invoke):
        """Drop the first successful HTTP reply from each of three peers."""
        from areal.experimental.openai.proxy import client_session
        import aiohttp

        post = client_session.post_json
        first, attempts, invocations = {}, [], []

        async def lose(*args, **kwargs):
            if not kwargs.get("url", "").endswith("/rl/start_session"):
                return await post(*args, **kwargs)
            request = kwargs["payload"]
            task = request.task_id
            reply = await post(*args, **kwargs)
            attempts.append(task)
            if task not in first:
                first[task] = reply
                # A second request still needs admin authorization and the
                # identical payload, even while a reply is pending.
                with self.assertRaises(aiohttp.ClientResponseError) as denied:
                    await post(*args, **dict(kwargs, headers={"Authorization": "Bearer not-admin"}))
                self.assertEqual(denied.exception.status, 403)
                changed = request.model_copy(update={"metadata": {"attempt": 2}})
                with self.assertRaises(aiohttp.ClientResponseError) as conflict:
                    await post(*args, **dict(kwargs, payload=changed))
                self.assertEqual(conflict.exception.status, 409)
                raise asyncio.TimeoutError("Simulated loss after native allocation")
            self.assertTrue(reply == first[task], "The retry allocated a new session")
            return reply

        def counted(url, key):
            invocations.append(1)
            return invoke(url, key)

        async def exercise():
            async with asyncio.timeout(45):
                return await asyncio.gather(*(proxy.interactions(counted, 5) for _ in range(3)))

        with (
            patch.object(client_session, "post_json", lose),
            patch.object(proxy.server, "start_session", wraps=proxy.server.start_session) as start,
        ):
            results = asyncio.run(exercise())
            self.assertEqual(start.call_count, 3)
        self.assertEqual([len(items) for items, _, _ in results], [2, 2, 2])
        self.assertEqual(len(first), 3)
        self.assertEqual(sorted(attempts), sorted(list(first) * 2))
        self.assertEqual(len(invocations), 3)
        self.assertFalse(proxy.routes.starts.pending)
        self.assertFalse(proxy.server._session_cache)
        self.assertFalse(proxy.server._session_to_api_key)
        self.assertEqual(proxy.server._capacity, 0)

        async def never_ack(*args, **kwargs):
            reply = await post(*args, **kwargs)
            if kwargs.get("url", "").endswith("/rl/start_session"):
                await asyncio.sleep(15)
            return reply

        # A caller that never learns its session ID must still release the
        # allocation. The setup timeout ends before any agent process runs.
        with (
            patch.object(client_session, "post_json", never_ack),
            patch.object(engine.config, "setup_timeout", 1),
            patch.object(proxy.server, "start_session", wraps=proxy.server.start_session) as start,
        ):
            with self.assertRaises(TimeoutError):
                asyncio.run(proxy.interactions(counted, 5))
            self.assertEqual(start.call_count, 1)
        self.assertEqual(len(invocations), 3)
        self.assertFalse(proxy.routes.starts.pending)
        self.assertFalse(proxy.server._session_cache)
        self.assertFalse(proxy.server._session_to_api_key)
        self.assertEqual(proxy.server._capacity, 0)

        def slow(url, key):
            import time

            time.sleep(1.25)
            return invoke(url, key)

        with patch.object(engine.config, "setup_timeout", 1):
            items, _, _ = asyncio.run(proxy.interactions(slow, 5))
        self.assertEqual(len(items), 2)
        self.assertFalse(proxy.routes.starts.pending)
        self.assertFalse(proxy.server._session_cache)

    def test_concurrent_session_export_with_real_processor(self):
        """Exercise stock HTTP, preprocessing, scopes and export with a deterministic token source."""
        from areal.api.cli_args import AgentConfig, InferenceEngineConfig
        from areal.api.io_struct import ModelResponse
        import base64
        import io
        import requests
        from roboareal.inference.features import load_trace
        from PIL import Image
        from transformers import AutoConfig

        model = os.environ["ROBOAREAL_TEST_PROCESSOR"]
        image_token = AutoConfig.from_pretrained(model).image_token_id
        buffer = io.BytesIO()
        Image.new("RGB", (128, 128), "orange").save(buffer, format="PNG")
        image = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()

        class StaticSource:
            answer = "complete"
            config = InferenceEngineConfig(
                backend="sglang:d1",
                tokenizer_path=model,
                experiment_name="test",
                trial_name="proxy",
                use_lora=True,
                lora_name="robot",
                agent=AgentConfig(
                    agent_cls_path="roboareal.inference.areal_proxy._Agent",
                    tool_call_parser="qwen3_coder",
                    admin_api_key=os.urandom(32).hex(),
                    chat_template_kwargs={"enable_thinking": False},
                    engine_max_tokens=4096,
                ),
            )

            def get_version(self):
                return 99

            async def agenerate(self, req):
                answer = req.tokenizer.encode(self.answer, add_special_tokens=False)
                answer.append(req.tokenizer.eos_token_id)
                await asyncio.sleep(0.01)
                return ModelResponse(
                    input_tokens=req.input_ids,
                    input_images=req.image_data,
                    output_tokens=answer,
                    output_versions=[self.get_version()] * len(answer),
                    latency=0.01,
                    ttft=0.01,
                    output_logprobs=[-0.1] * len(answer),
                    tokenizer=req.tokenizer,
                    processor=req.processor,
                )

        class Bound(PinnedEngine, StaticSource):
            pass

        def collect(revision):
            binding = dict(alias=f"robot-v{revision}", revision=revision, weight_sha256=str(revision) * 64)

            def invoke(url, key):
                headers = {"Authorization": "Bearer " + key}
                denied = requests.post(url[:-3] + "/rl/end_session", headers=headers, timeout=10)
                self.assertIn(denied.status_code, {401, 403})
                content = [
                    {"type": "text", "text": "Look at the robot."},
                    {"type": "image_url", "image_url": {"url": image}},
                ]
                for _ in range(2):
                    reply = requests.post(
                        url + "/chat/completions",
                        headers=headers,
                        timeout=60,
                        json={
                            "model": binding["alias"],
                            "max_tokens": 12,
                            "messages": [{"role": "user", "content": content}],
                        },
                    )
                    self.assertEqual(reply.status_code, 200, reply.text[:200])
                return {"reward": float(revision)}

            outcome, digest, calls = proxy.collect(
                invoke, binding, str(revision) * 32, Path(tmp), image_token
            )
            self.assertEqual(outcome["reward"], revision)
            self.assertEqual(len(calls), 2)
            for path, row in calls:
                self.assertEqual(row["policy_revision"], revision)
                self.assertEqual(row["session_digest"], digest)
                self.assertEqual(len(row["vision_layout"]["image"]), 1)
                self.assertTrue(path.is_file())
                self.assertEqual(load_trace(path)["vision"]["image_grid_thw"].shape[0], 1)
            return digest

        def history(url, key):
            import time

            start = time.time_ns()
            tool = dict(
                type="function",
                function=dict(
                    name="inspect_scene",
                    description="Read a scene",
                    parameters=dict(type="object", properties={}),
                ),
            )
            messages = [
                dict(
                    role="user",
                    content=[
                        dict(type="text", text="Inspect the robot twice."),
                        dict(type="image_url", image_url={"url": image}),
                    ],
                )
            ]
            for _ in range(2):
                reply = requests.post(
                    url + "/chat/completions",
                    headers={"Authorization": "Bearer " + key},
                    json=dict(model="robot-v5", max_tokens=64, tools=[tool], messages=messages),
                    timeout=60,
                )
                reply.raise_for_status()
                message = reply.json()["choices"][0]["message"]
                (call,) = message["tool_calls"]
                messages.extend([message, dict(role="tool", content="OK", tool_call_id=call["id"])])
            end = time.time_ns()
            return dict(reward=1.0, timing=dict(start_ns=start, terminal_ns=end, end_ns=end))

        engine = Bound()
        with TemporaryDirectory() as tmp, serve_proxy(engine) as proxy, ThreadPoolExecutor(2) as pool:
            self.assertEqual(len(set(pool.map(collect, [3, 4]))), 2)
            from roboareal.rollout.pinned import select_interactions

            engine.answer = "<tool_call>\n<function=inspect_scene>\n</function>\n</tool_call>"
            exports, capture, outcome = asyncio.run(proxy.interactions(history, 5))
            self.assertEqual(len(exports), 2)
            before = sum(int(x.to_tensor_dict()["loss_mask"].sum()) for x in exports.values())
            packed = select_interactions(exports, capture, outcome, dispatch="e" * 32, prefix_budget=64)
            self.assertEqual(len(packed), 1)
            final = next(iter(packed.values())).to_tensor_dict()
            self.assertEqual(int(final["loss_mask"].sum()), before)
            self.assertEqual(set(final["turn_ids"].flatten().tolist()), {-1, 0, 1})
            self.assertFalse(proxy.routes.keys)
            self.assertFalse(proxy.server._session_cache)
            self.assertEqual(len(list((Path(tmp) / "features").glob("*.pt"))), 1)
            self._lost_start(proxy, engine, history)
