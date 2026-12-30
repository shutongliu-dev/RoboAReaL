import asyncio
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest

from roboareal.backends.publication import binding_path, make_binding, store_json
from roboareal.inference.launch import server_command
from roboareal.inference.recorder import install
from roboareal.trainer.__main__ import parse_args


class StandaloneTests(unittest.TestCase):
    def test_proxy_dimensions_leave_nested_model_unchanged(self):
        from roboareal.inference.launch import sglang_options

        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "config.json"
            content = json.dumps(
                {
                    "hidden_size": 12,
                    "text_config": {"hidden_size": 11, "vocab_size": 7, "max_position_embeddings": 4096},
                }
            )
            model.write_text(content)
            args = NS(model=tmp)
            self.assertEqual(sglang_options(args, {}), [])
            settings = {"sglang_text_dimensions": True}
            words = sglang_options(args, settings)
            self.assertEqual(words[0], "--json-model-override-args")
            self.assertEqual(json.loads(words[1]), {"vocab_size": 7})
            self.assertEqual(model.read_text(), content)
            with self.assertRaisesRegex(ValueError, "either"):
                sglang_options(args, dict(settings, sglang_options=words))

    def test_no_site_imports(self):
        # Run in a new interpreter so imports from other tests cannot mask dependencies.
        subprocess.run(
            [
                sys.executable,
                "-c",
                """
import importlib.util, sys
class Guard:
    def find_spec(self, name, *args):
        if name.startswith("recipes.") and name.split(".")[1] not in {"libero", "maniskill", "rua"}:
            raise AssertionError(name)
sys.meta_path.insert(0, Guard())
from recipes.rua.learning import DecisionGroups
from recipes.maniskill.groups import ManiSkillGroups
from roboareal.trainer.__main__ import parse_args
if importlib.util.find_spec("areal"):
    from roboareal.trainer.async_train import AgentTrainer
""",
            ],
            check=True,
            timeout=120,
        )

    def test_cli_requires_no_site_configuration_or_previous_checkpoint(self):
        args = parse_args(
            [
                "--environment",
                "recipes.rua.learning:DecisionGroups",
                "--output",
                "new-run",
                "--policy-gpu",
                "1",
                "--render-gpus",
                "0",
                "1",
                "--model",
                ".",
            ]
        )
        self.assertIsNone(args.initial)
        self.assertIsNone(args.config)
        cmd = server_command(args, dict(alias="policy", adapter="weights"))
        self.assertIn("roboareal.inference.recorder", cmd)
        self.assertIn("127.0.0.1", cmd)
        self.assertIn("policy=weights", cmd)
        self.assertEqual(cmd[cmd.index("--max-loras") + 1], "1")
        self.assertIn("--enforce-eager", cmd)
        self.assertNotIn("--seed", cmd)
        args.seed = 0
        cmd = server_command(args, dict(alias="test", adapter="weights"))
        self.assertEqual(cmd[cmd.index("--seed") + 1], "0")
        args.backend_options = {"provider": "areal-sglang"}
        cmd = server_command(args, dict(alias="test", adapter="weights"))
        self.assertEqual(cmd[cmd.index("--random-seed") + 1], "0")
        args.max_sequences = 1
        args.backend_options = {"mm_tensor_ipc": "torch_shm"}
        cmd = server_command(args, dict(alias="test", adapter="weights"))
        self.assertEqual(cmd[cmd.index("--mm-tensor-ipc") + 1], "torch_shm")
        self.assertEqual(cmd[cmd.index("--max-num-seqs") + 1], "1")
        args.backend_options = {"vllm_compilation": {"mode": 0}, "prefix_caching": False}
        cmd = server_command(args, dict(alias="test", adapter="weights"))
        self.assertNotIn("--enforce-eager", cmd)
        self.assertEqual(json.loads(cmd[cmd.index("--compilation-config") + 1]), {"mode": 0})
        self.assertIn("--no-enable-prefix-caching", cmd)
        for settings in ({"prefix_caching": "false"}, {"vllm_compilation": True}, {"mm_tensor_ipc": "other"}):
            args.backend_options = settings
            with self.assertRaises(ValueError):
                server_command(args, dict(alias="test", adapter="weights"))
        for slots in [2, 6]:
            args.backend_options = {"max_loras_per_batch": slots}
            cmd = server_command(args, dict(alias="test", adapter="weights"))
            self.assertEqual(cmd[cmd.index("--max-loras") + 1], str(slots))
            self.assertGreaterEqual(int(cmd[cmd.index("--max-cpu-loras") + 1]), slots)
        for bad in [0, False, "2", -1]:
            args.backend_options = {"max_loras_per_batch": bad}
            with self.assertRaisesRegex(ValueError, "max_loras_per_batch"):
                server_command(args, dict(alias="test", adapter="weights"))


@unittest.skipUnless(
    importlib.util.find_spec("torch") and importlib.util.find_spec("safetensors"),
    "requires torch and safetensors",
)
class TraceTests(unittest.TestCase):
    def test_zero_delta_adapter(self):
        import torch
        from safetensors.torch import save_file, load_file
        from roboareal.trainer.initialize import bootstrap
        from roboareal.backends.publication import adapter_digest

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "config.json").write_text(
                json.dumps(dict(text_config=dict(layer_types=["full_attention"])))
            )
            save_file(
                {
                    "model.language_model.layers.0.self_attn." + key + ".weight": torch.ones(6, 4)
                    for key in ("q_proj", "v_proj")
                },
                root / "model.safetensors",
            )
            output = bootstrap(root, root / "new")
            state = json.loads((output / "native-update.json").read_text())
            self.assertEqual(state["parameter_sha256_after"], adapter_digest(output / "adapter"))
            tensors = load_file(output / "adapter" / "adapter_model.safetensors")
            for name, weight in tensors.items():
                if ".lora_A." in name:
                    self.assertTrue(torch.count_nonzero(weight))
                    self.assertFalse(
                        torch.count_nonzero(tensors[name.replace(".lora_A.", ".lora_B.")] @ weight)
                    )
            with self.assertRaises(FileExistsError):
                bootstrap(root, output)

    def test_concurrent_visual_trace_and_alias_checks(self):
        import torch
        from roboareal.trainer.native import training_batch

        class Chat:
            async def render_chat_request(self, req):
                vision = dict(
                    pixel_values=torch.full((4, 3), req.index), image_grid_thw=torch.tensor([[1, 2, 2]])
                )
                return [], [
                    dict(
                        prompt_token_ids=[req.index, 88, 9],
                        mm_placeholders={"image": [NS(offset=1, length=1)]},
                        mm_kwargs=NS(get_data=lambda device: vision),
                    )
                ]

            async def create_chat_completion(self, req, raw_request):
                _, inputs = await self.render_chat_request(req)
                await asyncio.sleep(0)
                scores = NS(content=[NS(logprob=-0.25)])
                item = NS(token_ids=[req.index + 10], logprobs=scores, finish_reason="stop")
                return NS(model=req.reply, choices=[item], prompt_token_ids=inputs[0]["prompt_token_ids"])

        async def run(root):
            binding = make_binding("agent", 3, "f" * 64, root)
            store_json(binding_path(root, "agent"), binding)
            install(Chat, root, root)
            chat = Chat()

            async def request(i, reply="agent"):
                req = NS(
                    model="agent",
                    request_id=f"r{i}",
                    stream=False,
                    return_token_ids=True,
                    logprobs=True,
                    top_logprobs=0,
                    index=i,
                    reply=reply,
                )
                return await chat.create_chat_completion(req)

            await asyncio.gather(request(1), request(2))
            with self.assertRaises(ValueError):
                await request(3, "wrong")
            self.assertFalse((root / "r3.pt").exists())
            with self.assertRaises(FileExistsError):
                await request(1)
            rows = [
                dict(
                    identity=str(i),
                    case="sample",
                    policy_version="f" * 16,
                    reward=i,
                    turns=[str(root / f"r{i}.pt")],
                )
                for i in (1, 2)
            ]
            batch, stats, adv = training_batch(rows, 88, 3, alias="agent")
            self.assertEqual(stats["context_tokens_in_loss"], 0)
            self.assertEqual(stats["vision_turns"], 2)
            self.assertLess(adv["1"], adv["2"])
            for i, b in enumerate(batch, 1):
                self.assertEqual(b["input_ids"].tolist(), [[i, 88, 9, i + 10]])
                self.assertTrue((b["multi_modal_input"][0]["pixel_values"] == i).all())

        with tempfile.TemporaryDirectory() as directory:
            asyncio.run(run(Path(directory)))
