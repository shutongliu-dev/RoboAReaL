import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock

from recipes.rua.env_adapter import ManiSkillWorkerAdapter
from roboareal.inference.episodes import episode_from_calls
from roboareal.inference.recorder import capture_deltas


class TokenStreamTests(unittest.IsolatedAsyncioTestCase):
    async def test_tool_tokens_preserved(self):
        def chunk(token, final):
            output = NS(token_ids=[token], logprobs=[{token: NS(logprob=-0.3)}],
                        finish_reason="stop" if final else None)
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
            yield NS(prompt_token_ids=[42], finished=False, outputs=[
                NS(token_ids=[1], logprobs=[{1: NS(logprob=-0.1)}])])

        commit = Mock()
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            async for _ in capture_deltas(source(), {"prompt_ids": [42]}, commit):
                pass
        commit.assert_not_called()


class EpisodeTests(unittest.TestCase):
    def setUp(self):
        self.row = dict(session_digest="f"*64, policy_version="a"*16, model_alias="v0",
                        policy_revision=0, captured_at_ns=10, completed_at_ns=20, prompt_ids=[2],
                        response_ids=[3], old_logps=[-0.1], vision_layout={"image": [[0, 1]]})
        self.kwargs = dict(binding=dict(alias="v0", revision=0, weight_sha256="a"*64),
                           session_digest="f"*64, identity="one", case="fixture", reward=0.,
                           start_ns=5, end_ns=50, terminal_ns=30)

    def test_session_and_terminal_fence(self):
        calls = [("other", dict(self.row, session_digest="b"*64)), ("first", self.row),
                 ("summary", dict(self.row, captured_at_ns=31, completed_at_ns=35))]
        result = episode_from_calls(calls, **self.kwargs)
        self.assertEqual(result["turns"], ["first"])
        self.assertEqual(result["image_counts"], [1])

    def test_bad_provenance_rejected(self):
        for change in (dict(policy_revision=1), dict(model_alias="v1"), dict(completed_at_ns=33),
                       dict(old_logps=[]), dict(session_digest="c"*64), dict(captured_at_ns=1)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                episode_from_calls([("trace", dict(self.row, **change))], **self.kwargs)

    def test_worker_target_survives_observation_and_restore(self):
        env = object.__new__(ManiSkillWorkerAdapter)
        env.task, env.headless = "abc", True
        target = [0., 0., 0.1]
        contract = {"task": "abc"}
        env._call = Mock(side_effect=[dict(contract=contract, fixture=target),
                                     dict(tcp=target), dict(tcp=target),
                                     dict(contract=contract, physical={"elapsed": 3}),
                                     dict(contract=contract), dict(tcp=target)])
        env.reset(17)
        self.assertEqual(env.observe()["fixture"], target)
        state = env.snapshot()
        env.fixture = None
        env.restore(state)
        self.assertEqual(env.observe()["fixture"], target)
        with self.assertRaises(ValueError):
            env.step(dict(target=target, steps=50))
        self.assertEqual(env._call.call_count, 6)
