"""SGLang must release an unsubmitted adapter without touching live requests."""

import asyncio
import os
from types import SimpleNamespace as NS
import unittest
from unittest.mock import AsyncMock, patch

from roboareal.inference.launch import sglang_lora_env
from roboareal.inference.sglang_processors import install


class RejectionTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        class Manager:
            def __init__(self):
                self.rid_to_state = {}
                self.lora_registry = NS(release=AsyncMock())
                self.entered = asyncio.Event()
                self.resume = asyncio.Event()

            async def _tokenize_one_request(self, obj):
                if obj.error is not None:
                    raise obj.error
                self.entered.set()
                await self.resume.wait()
                return obj

        self.manager = Manager()
        self.request = NS(
            rid="refused", lora_path="v15", lora_id="uid", is_single=True, error=ValueError("context length")
        )
        self.manager.rid_to_state[self.request.rid] = NS(obj=self.request)
        self.cls = Manager

    def test_version_and_worker_scope(self):
        original = self.cls._tokenize_one_request
        install(self.cls, "0.5.11")
        self.assertIs(self.cls._tokenize_one_request, original)
        install(self.cls, "0.5.10.post1")
        applied = self.cls._tokenize_one_request
        self.assertIsNot(applied, original)
        install(self.cls, "0.5.10.post1")
        self.assertIs(self.cls._tokenize_one_request, applied)
        key = "SGLANG_EXTERNAL_MM_PROCESSOR_PACKAGE"
        with patch.dict(os.environ, {}, clear=True):
            env = sglang_lora_env({})
            self.assertEqual(env[key], "roboareal.inference.sglang_processors")
            self.assertEqual(sglang_lora_env(env), env)
            with self.assertLogs("roboareal.inference.launch", "WARNING"):
                self.assertNotIn(key, sglang_lora_env({key: "operator.processors"}))
                os.environ[key] = "worker.processors"
                self.assertNotIn(key, sglang_lora_env({}))

    def test_native_vision_settings_respect_replica_overrides(self):
        with patch.dict(os.environ, {"SGLANG_USE_CUDA_IPC_TRANSPORT": "1"}, clear=True):
            worker = {"SGLANG_VLM_CACHE_SIZE_MB": "64"}
            env = sglang_lora_env(worker)
            self.assertEqual(env["SGLANG_USE_CUDA_IPC_TRANSPORT"], "1")
            self.assertEqual(env["SGLANG_VLM_CACHE_SIZE_MB"], "64")
            self.assertEqual(env["SGLANG_MM_FEATURE_CACHE_MB"], "128")
            self.assertNotIn("SGLANG_MM_FEATURE_CACHE_MB", worker)

    async def test_cancelled_preprocessing_releases_only_the_owned_request(self):
        m, obj = self.manager, self.request
        install(self.cls, "0.5.10.post1")
        obj.error = None
        pending = asyncio.create_task(m._tokenize_one_request(obj))
        await asyncio.wait_for(m.entered.wait(), timeout=2)
        pending.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await pending
        self.assertEqual(m.rid_to_state, {})
        m.lora_registry.release.assert_awaited_once_with("uid")

    async def test_preserves_processor_errors(self):
        m, obj = self.manager, self.request
        install(self.cls, "0.5.10.post1")
        obj.error = OSError("invalid image")
        with self.assertRaises(OSError) as raised:
            await m._tokenize_one_request(obj)
        self.assertIs(raised.exception, obj.error)
        self.assertEqual(m.rid_to_state, {})
        m.lora_registry.release.assert_awaited_once_with("uid")

    async def test_rejected_sibling_leaves_the_live_reference_alone(self):
        m, obj = self.manager, self.request
        install(self.cls, "0.5.10.post1")
        live = NS(**{**vars(obj), "rid": "live", "error": None})
        m.rid_to_state[live.rid] = NS(obj=live)
        pending = asyncio.create_task(m._tokenize_one_request(live))
        await asyncio.wait_for(m.entered.wait(), timeout=2)
        with self.assertRaises(ValueError) as rejected:
            await m._tokenize_one_request(obj)
        self.assertIs(rejected.exception, obj.error)
        self.assertEqual(list(m.rid_to_state), ["live"])
        m.resume.set()
        self.assertIs(await pending, live)
        m.lora_registry.release.assert_awaited_once_with("uid")

    async def test_unowned_or_batched_rejections_do_not_release(self):
        m, obj = self.manager, self.request
        install(self.cls, "0.5.10.post1")
        for changes in (
            dict(is_single=False),
            dict(lora_id=None),
            dict(lora_path=None),
            dict(lora_id=["uid"]),
        ):
            with self.subTest(**changes), patch.multiple(obj, **changes), self.assertRaises(ValueError):
                await m._tokenize_one_request(obj)
        del obj.is_single
        with self.assertRaises(ValueError):
            await m._tokenize_one_request(obj)
        obj.is_single = True
        m.rid_to_state[obj.rid] = NS(obj=NS())
        with self.assertRaises(ValueError):
            await m._tokenize_one_request(obj)
        m.lora_registry.release.assert_not_awaited()
        self.assertIn(obj.rid, m.rid_to_state)
