import unittest
import importlib.util
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

from recipes.rua.env_adapter import ManiSkillWorkerAdapter
from roboareal.inference.episodes import episode_from_calls
from roboareal.inference.recorder import capture_deltas


class TokenStreamTests(unittest.IsolatedAsyncioTestCase):
    async def test_tool_tokens_preserved(self):
        def chunk(token, final):
            output = NS(
                token_ids=[token],
                logprobs=[{token: NS(logprob=-0.3)}],
                finish_reason="stop" if final else None,
            )
            return NS(prompt_token_ids=[42], finished=final, outputs=[output])

        async def source():
            yield chunk(1, False)
            yield chunk(2, True)

        commit = Mock()
        chunks = [c async for c in capture_deltas(source(), {"prompt_ids": [42]}, commit)]
        self.assertEqual(len(chunks), 2)
        commit.assert_called_once_with([1, 2], [-0.3, -0.3], "stop")

    async def test_incomplete_stream_never_commits(self):
        async def source():
            yield NS(
                prompt_token_ids=[42],
                finished=False,
                outputs=[NS(token_ids=[1], logprobs=[{1: NS(logprob=-0.1)}])],
            )

        commit = Mock()
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            async for _ in capture_deltas(source(), {"prompt_ids": [42]}, commit):
                pass
        commit.assert_not_called()


class EpisodeTests(unittest.TestCase):
    def setUp(self):
        self.row = dict(
            session_digest="f" * 64,
            policy_version="a" * 16,
            model_alias="v0",
            policy_revision=0,
            captured_at_ns=10,
            completed_at_ns=20,
            prompt_ids=[2],
            response_ids=[3],
            old_logps=[-0.1],
            vision_layout={"image": [[0, 1]]},
        )
        self.kwargs = dict(
            binding=dict(alias="v0", revision=0, weight_sha256="a" * 64),
            session_digest="f" * 64,
            identity="one",
            case="fixture",
            reward=0.0,
            start_ns=5,
            end_ns=50,
            terminal_ns=30,
        )

    def test_session_and_terminal_fence(self):
        calls = [
            ("other", dict(self.row, session_digest="b" * 64)),
            ("first", self.row),
            ("summary", dict(self.row, captured_at_ns=31, completed_at_ns=35)),
        ]
        result = episode_from_calls(calls, **self.kwargs)
        self.assertEqual(result["turns"], ["first"])
        self.assertEqual(result["image_counts"], [1])
        self.assertEqual(
            result["model_calls"], [dict(started_ns=10, ended_ns=20, images=1, inputs=1, outputs=1)]
        )
        self.assertEqual(result["terminal_ns"], 30)

    def test_bad_provenance_rejected(self):
        for change in (
            dict(policy_revision=1),
            dict(model_alias="v1"),
            dict(completed_at_ns=33),
            dict(old_logps=[]),
            dict(session_digest="c" * 64),
            dict(captured_at_ns=1),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                episode_from_calls([("trace", dict(self.row, **change))], **self.kwargs)

    def test_parallel_late_completion_has_no_effect_on_terminal_reward(self):
        late = dict(self.row, captured_at_ns=22, completed_at_ns=34, stream=False)
        later = dict(late, captured_at_ns=31)
        result = episode_from_calls([("first", self.row), ("late", late), ("later", later)], **self.kwargs)
        self.assertEqual(result["turns"], ["first"])
        self.assertEqual(result["undelivered_at_terminal"], 1)
        self.assertEqual(result["post_terminal_calls"], 1)
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            episode_from_calls([("first", self.row), ("late", dict(late, stream=True))], **self.kwargs)
        with self.assertRaisesRegex(ValueError, "Mixed behavior"):
            episode_from_calls([("first", self.row), ("late", dict(late, policy_revision=4))], **self.kwargs)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires PyTorch")
    def test_mixed_cache_hit_repeated_camera_order_and_scoped_session(self):
        import torch
        from roboareal.inference.episodes import scoped_capture, trace_index
        from roboareal.inference.features import load_trace
        from roboareal.inference.recorder import extract_input

        def image(value):
            return NS(
                get_data=lambda: {
                    "pixel_values": torch.full((4, 8), value),
                    "image_grid_thw": torch.tensor([1, 2, 2]),
                }
            )

        def render(keys, items):
            return extract_input(
                dict(
                    prompt_token_ids=[2, 88, 3] * len(items),
                    mm_placeholders={"image": [NS(offset=3 * i + 1, length=1) for i in range(len(items))]},
                    mm_kwargs={"image": items},
                    mm_hashes={"image": keys},
                ),
                root,
            )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with scoped_capture(root, "v0") as (token, sid):
                folder = root / "sessions" / sid
                self.assertNotIn(token, (folder / "alias").read_text())
                render(["a"], [image(1)])
                row = render(["b", "a", "b"], [None, None, image(2)])
                self.assertEqual(row["processor_hits"], 2)
                torch.save(dict(row, session_digest=sid), folder / "turn.pt")
            self.assertFalse((folder / "alias").exists())
            self.assertEqual(len(list((root / "features").glob("*.pt"))), 2)
            (root / "other.pt").write_bytes(b"not a trace")
            [(path, meta)] = trace_index(root, {sid})
            self.assertNotIn("vision", meta)
            pixels = load_trace(path)["vision"]["pixel_values"]
            self.assertEqual(pixels[:, 0].tolist(), [2] * 4 + [1] * 4 + [2] * 4)
            pixels[0].zero_()
            self.assertTrue(load_trace(path)["vision"]["pixel_values"][0].eq(2).all())
            with self.assertRaisesRegex(ValueError, "cache hit"):
                render(["unknown"], [None])

    def test_worker_target_survives_observation_and_restore(self):
        with tempfile.TemporaryDirectory() as tmp, patch("recipes.rua.env_adapter.WorkerClient"):
            env = ManiSkillWorkerAdapter(
                python="python", root=tmp, gpu=0, headless=True, task="abc", log_path=Path(tmp) / "worker.log"
            )
        target = [0.0, 0.0, 0.1]
        contract = {"task": "abc"}
        env._call = Mock(
            side_effect=[
                dict(contract=contract, fixture=target),
                dict(tcp=target),
                dict(tcp=target),
                dict(contract=contract, physical={"elapsed": 3}),
                dict(contract=contract),
                dict(tcp=target),
            ]
        )
        env.reset(17)
        self.assertEqual(env.observe()["fixture"], target)
        state = env.snapshot()
        env.fixture = None
        env.restore(state)
        self.assertEqual(env.observe()["fixture"], target)
        with self.assertRaises(ValueError):
            env.step(dict(target=target, steps=50))
        self.assertEqual(env._call.call_count, 6)

    def test_pose_chunks_have_private_rgb_and_cannot_reuse_observation_after_restore(self):
        target = [0.0, 0.0, 0.1]
        contract = {"task": "PushCube-v1"}
        frame = dict(
            image="tiny jpeg",
            tcp=target,
            rgb_slot=2,
            rgb_hash="digest",
            task=contract["task"],
            qpos=[0.0] * 9,
        )
        with tempfile.TemporaryDirectory() as tmp, patch("recipes.rua.env_adapter.WorkerClient"):
            env = ManiSkillWorkerAdapter(
                python="python",
                root=tmp,
                gpu=0,
                pose=True,
                rgb_dir=tmp,
                slot=2,
                log_path=Path(tmp) / "worker.log",
            )
            env._call = Mock(
                side_effect=[
                    dict(contract=contract, fixture=target),
                    frame,
                    frame,
                    dict(elapsed=10, count=10),
                    frame,
                    dict(contract=contract),
                ]
            )
            self.assertNotIn("rgb_slot", env.reset(17))
            native = env.native_observation()
            self.assertNotIn("fixture", native)
            self.assertEqual(native["rgb_hash"], "digest")
            self.assertEqual(env.native_observation(), native)
            self.assertEqual(
                [call.args[0].get("view") for call in env._call.call_args_list], [None, "agent", "native"]
            )
            with self.assertRaisesRegex(ValueError, "finite"):
                env.step({"op": "chunk", "actions": [[float("nan")] * 7] * 10})
            self.assertEqual(env.step({"op": "chunk", "actions": [[0.0] * 7] * 10})["step"], 10)
            env.restore(dict(contract=contract, physical={}))
            with self.assertRaisesRegex(ValueError, "Render"):
                env.native_observation()
