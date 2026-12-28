"""Exact history sharing on AReaL's individual, serialized HF responses."""

from copy import deepcopy
from importlib.util import find_spec
from types import SimpleNamespace
import unittest


def episode(requests, *, step=0, reward=1.0, dispatch="f" * 32, budget=None, terminal=200, change=None):
    from areal.experimental.openai.types import InteractionWithTokenLogpReward
    from roboareal.inference.areal_proxy import Capture
    from roboareal.rollout.pinned import select_interactions

    capture, records = Capture(step), {}
    for idx, (prompt, response, image) in enumerate(requests):
        result = SimpleNamespace(
            input_tokens=prompt,
            output_tokens=response,
            output_versions=[step] * len(response),
            output_logprobs=[-(idx + 1) / 8] * len(response),
            routed_experts=None,
            input_len=len(prompt),
            output_len=len(response),
            stop_reason="stop",
        )
        capture.append(result, idx * 4 + 1, idx * 4 + 3)
        original = InteractionWithTokenLogpReward(
            model_response=result,
            multi_modal_input=deepcopy(image),
            reward=reward,
            mm_token_type_ids=[int(t == 10) for t in prompt] if image else None,
        )
        # The proxy sends only the tensor dictionary to the rollout worker.
        records[idx] = InteractionWithTokenLogpReward(_cache=original.to_tensor_dict())
    if change:
        change(records)
    return select_interactions(
        records,
        capture,
        dict(timing=dict(start_ns=0, end_ns=210, terminal_ns=terminal), reward=reward),
        dispatch=dispatch,
        prefix_budget=budget,
    )


def visual_group(rank, step, packed):
    """Unequal visual histories across ranks, with a prefix in the second episode."""
    import torch
    from areal.experimental.openai.types import concat_tensor_interactions

    inputs = [2, 11, 10, 10, 10, 10, 12, 3 + rank, 4 + step]
    records = {}
    for index in range(2):
        image = dict(pixel_values=torch.randn(16, 1536) + rank, image_grid_thw=torch.tensor([[1, 4, 4]]))
        requests = [(inputs, [5 + index], image)]
        if rank == index == 1:
            requests.append(([*inputs, 6, 21, 22], [7], image))
        selected = episode(
            requests,
            step=step,
            reward=float(index),
            dispatch=f"{2 * step + rank:032x}",
            budget=8 if packed else None,
        )
        for key, row in selected.items():
            row.rollout_index = index
            records[f"{index}-{key}"] = row
    return concat_tensor_interactions(records)


@unittest.skipUnless(find_spec("areal") and find_spec("torch"), "requires AReaL and torch")
class PrefixTests(unittest.TestCase):
    requests = [
        ([1, 2], [3, 4], None),
        ([1, 2, 3, 4, 7], [6], None),
        ([1, 2, 3, 4, 7, 6, 8], [5, 9], None),
    ]

    def test_inherits_each_verified_response_once_and_keeps_tool_tokens_masked(self):
        from roboareal.rollout.prefixes import prefix_counts

        independent = episode(self.requests, step=3)
        self.assertEqual(len(independent), 3)
        folded = episode(self.requests, step=3, budget=5)
        self.assertEqual(list(folded), [2])
        row = folded[2].to_tensor_dict()
        self.assertEqual(row["input_ids"].tolist(), [[1, 2, 3, 4, 7, 6, 8, 5, 9]])
        self.assertEqual(row["loss_mask"].tolist(), [[0, 0, 1, 1, 0, 1, 0, 1, 1]])
        self.assertEqual(row["versions"].tolist(), [[-1, -1, 3, 3, -1, 3, -1, 3, 3]])
        self.assertEqual(row["turn_ids"].tolist(), [[-1, -1, 0, 0, -1, 1, -1, 2, 2]])
        self.assertEqual(
            row["logprobs"].tolist(), [[0.0, 0.0, -0.125, -0.125, 0.0, -0.25, 0.0, -0.375, -0.375]]
        )
        self.assertEqual(
            prefix_counts(dict(input_token_loss_mask=row["loss_mask"])),
            dict(learner_rows=1, calls=3, unpacked_input_tokens=19),
        )

    def test_only_exact_complete_prefixes_inside_the_projection_budget(self):
        self.assertEqual(list(episode(self.requests, budget=3)), [1, 2])
        self.assertEqual(list(episode(self.requests, budget=5, terminal=9)), [1])
        first = self.requests[0]
        for prompt in ([1, 2, 3, 7, 5], [1, 2, 3, 4], [1, 2, 3], [9, 2, 3, 4, 7]):
            self.assertEqual(len(episode([first, (prompt, [6], None)], budget=5)), 2)
        for change in (
            lambda r: r[0].to_tensor_dict()["is_truncated"].fill_(True),
            lambda r: r[1].to_tensor_dict().update(token_rewards=0),
            lambda r: r[0].to_tensor_dict()["attention_mask"].fill_(False),
        ):
            self.assertEqual(len(episode(self.requests[:2], budget=5, change=change)), 2)
        with self.assertRaisesRegex(ValueError, "version"):
            episode(self.requests, budget=5, change=lambda r: r[0].to_tensor_dict()["versions"].fill_(2))

    def test_placeholders_only_match_with_the_same_pixels_grid_and_modality(self):
        import torch

        image = dict(pixel_values=torch.ones(4, 2), image_grid_thw=torch.tensor([[1, 2, 2]]))
        first = ([10, 2], [3], image)
        second = ([10, 2, 3, 4], [5], image)
        self.assertEqual(len(episode([first, second], budget=4)), 1)
        for payload in (
            dict(image, pixel_values=image["pixel_values"] + 1),
            dict(image, image_grid_thw=torch.tensor([[1, 4, 1]])),
            dict(image, pixel_values=image["pixel_values"].half()),
            None,
        ):
            self.assertEqual(len(episode([first, (*second[:2], payload)], budget=4)), 2)
        self.assertEqual(
            len(
                episode(
                    [first, second],
                    budget=4,
                    change=lambda r: r[0].to_tensor_dict()["mm_token_type_ids"].zero_(),
                )
            ),
            2,
        )
