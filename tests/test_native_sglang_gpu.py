"""Opt-in hardware regression for Qwen3.5 LoRA publication and memory release.

Set ROBOAREAL_TEST_SGLANG_TRIAL to a native LIBERO trial with at least one
update, MODEL to its base model and CUDA_VISIBLE_DEVICES to one assigned ID.
"""

import base64
from contextlib import contextmanager
from io import BytesIO
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import tempfile
import time
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from recipes.libero import devices
from roboareal.backends.publication import restore_served_binding, verify_model_path, verify_weight
from roboareal.rollout.policies import published_policies
from roboareal.rollout.training_report import load_trial
from roboareal.rollout.trial import model_manifest, read_trial


def request(endpoint, route, body=None, timeout=90):
    data = None if body is None else json.dumps(body).encode()
    req = Request(endpoint + route, data, headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=timeout) as response:
        return response.read()


@contextmanager
def serving(gpu, initial, locks):
    from areal.api.cli_args import GRPOConfig, SGLangConfig, parse_cli_args, to_structured_cfg
    from omegaconf import OmegaConf

    from roboareal.trainer.sglang import configure_server

    profile = Path(__file__).resolve().parents[1] / "configs/cluster/libero-1gpu.yaml"
    raw, _ = parse_cli_args(["--config", str(profile)])
    config = OmegaConf.to_object(to_structured_cfg(raw, GRPOConfig))
    env = {**os.environ, **configure_server(config)}
    config.sglang.lora_paths = [initial["alias"] + "=" + initial["adapter"]]
    host = "127.0.0.1"
    with socket.socket() as sock:
        sock.bind((host, 0))
        port = sock.getsockname()[1]
    endpoint = f"http://{host}:{port}"
    cmd = SGLangConfig.build_cmd(config.sglang, tp_size=1, base_gpu_id=0, host=host, port=port)
    if busy := devices.busy(devices.inspect([gpu])):
        raise devices.DeviceError(str(busy))
    child = subprocess.Popen(cmd, env=env, start_new_session=True, pass_fds=locks)
    try:
        deadline = time.monotonic() + 600
        while child.poll() is None:
            try:
                request(endpoint, "/v1/models", timeout=2)
                break
            except OSError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(1)
        if child.poll() is not None:
            raise RuntimeError(f"SGLang exited with status {child.returncode}")
        verify_model_path(endpoint, initial["alias"], Path(initial["adapter"]))
        yield endpoint
    finally:
        if child.poll() is None:
            os.killpg(child.pid, signal.SIGTERM)
            try:
                child.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()


def sample(endpoint, alias, tokenizer, max_new_tokens=8):
    from PIL import Image

    frame = BytesIO()
    Image.new("RGB", (128, 128), (253, 50, 30)).save(frame, format="PNG")
    data = "data:image/png;base64," + base64.b64encode(frame.getvalue()).decode()
    prompt = (
        "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>"
        "What color is this? Give a one word answer.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
    response = request(
        endpoint,
        "/generate",
        dict(
            input_ids=tokenizer.encode(prompt, add_special_tokens=False),
            image_data=[data],
            lora_path=alias,
            sampling_params=dict(max_new_tokens=max_new_tokens, temperature=0.0),
            return_logprob=True,
            top_logprobs_num=12,
            logprob_start_len=-1,
            stream=False,
        ),
    )
    info = json.loads(response)["meta_info"]
    text = tokenizer.decode([token[1] for token in info["output_token_logprobs"]], skip_special_tokens=True)
    return text.strip().lower(), {token[1]: token[0] for token in info["output_top_logprobs"][0]}


@unittest.skipUnless(os.environ.get("ROBOAREAL_TEST_SGLANG_TRIAL"), "explicit GPU and native trial required")
class ServingTests(unittest.TestCase):
    def test_round_trip_preserves_both_policies_and_the_update_has_an_effect(self):
        gpu = int(os.environ["CUDA_VISIBLE_DEVICES"])
        devices.select([gpu], os.environ["CUDA_VISIBLE_DEVICES"])
        root = Path(os.environ["ROBOAREAL_TEST_SGLANG_TRIAL"])
        self.assertEqual(read_trial(root)["experiment"]["model"], model_manifest(os.environ["MODEL"]))
        initial, updated = published_policies(root, load_trial(root))[:2]
        self.assertNotEqual(verify_weight(initial), verify_weight(updated))
        with (
            devices.reserve(devices.inspect([gpu])) as locks,
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(os.environ, AREAL_ROOT=tmp, CUDA_DEVICE_ORDER="PCI_BUS_ID"),
            serving(gpu, initial, locks) as endpoint,
        ):
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(os.environ["MODEL"])
            before = self.round_trip(endpoint, initial["alias"], tokenizer, gpu)
            restore_served_binding(endpoint, updated, sglang=True)
            after = self.round_trip(endpoint, updated["alias"], tokenizer, gpu)
            self.assertNotEqual(before, after, "No measurable effect of the first LoRA update on this prompt")
            self.assertEqual(sample(endpoint, initial["alias"], tokenizer), before)
            # Replay the lengths of a real rejected request without storing its contents.
            # Prove both admission and generation, since a scheduler can clip an
            # accepted request below the requested token count.
            info = json.loads(
                request(
                    endpoint,
                    "/generate",
                    dict(
                        input_ids=[42] * 23617,
                        lora_path=initial["alias"],
                        stream=False,
                        sampling_params=dict(max_new_tokens=959, temperature=0.0, ignore_eos=True),
                    ),
                    timeout=180,
                )
            )["meta_info"]
            self.assertEqual((info["prompt_tokens"], info["completion_tokens"]), (23617, 959))
            # A real rejection must not block the next AReaL weight publication.
            # Use the serving boundary directly, bypassing the lower client limit.
            with self.assertRaises(HTTPError) as rejected:
                request(
                    endpoint,
                    "/generate",
                    dict(
                        input_ids=[42] * 23680,
                        lora_path=initial["alias"],
                        stream=False,
                        sampling_params=dict(max_new_tokens=1024, temperature=0.0),
                    ),
                )
            with rejected.exception as error:
                self.assertEqual(error.code, 400)
                self.assertIn(b"context length", error.read())
            with self.assertRaises(HTTPError) as image_rejected:
                sample(endpoint, initial["alias"], tokenizer, max_new_tokens=24704)
            with image_rejected.exception as error:
                self.assertEqual(error.code, 400)
                self.assertIn(b"context length", error.read())
            result = json.loads(
                request(endpoint, "/unload_lora_adapter", dict(lora_name=initial["alias"]), timeout=15)
            )
            self.assertTrue(result["success"])
            self.assertNotIn(
                initial["alias"], {x["id"] for x in json.loads(request(endpoint, "/v1/models"))["data"]}
            )
            self.assertEqual(sample(endpoint, updated["alias"], tokenizer), after)

    def round_trip(self, endpoint, alias, tokenizer, gpu):
        before = sample(endpoint, alias, tokenizer)
        self.assertIn("red", before[0])
        self.assertEqual(len(before[1]), 12)
        # A completed HTTP response can still have pending scheduler work.
        self.assertIn(b"Cache flushed", request(endpoint, "/flush_cache?timeout=10"))
        request(endpoint, "/release_memory_occupation", {})
        released = devices.inspect([gpu])[0].used_mib
        request(endpoint, "/resume_memory_occupation", {})
        self.assertGreater(devices.inspect([gpu])[0].used_mib, released)
        self.assertEqual(sample(endpoint, alias, tokenizer), before)
        return before
