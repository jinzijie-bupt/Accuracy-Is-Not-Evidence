"""Prompts, answer formats, parsers and IoU against the research code (no model weights needed)."""
import itertools

import pytest

from evidence_audit import models as M

TEXTS = [
    "<answer> 12.54 to 17.83 </answer>", "<answer>[(3.10, 9.95)]</answer>", "The event happens in 4.0 - 11.5 seconds.",
    "From 12.5 to 40 seconds.", "no event", "", "<answer>start: 3.2, end: 8.9</answer>", "start=5 end=1",
    "<think>first 1.0 to 2.0</think><answer> 30.00 to 20.00 </answer>", "between 7 and 9", "-3 to 200",
    "<answer>There are none.</answer>", "12.5,13.25", "5 - 7 seconds", "about 4 seconds, maybe 6",
    "<answer>17.83 to 12.54</answer> and 1 to 2", "one number 3.5", "<ANSWER> 2 to 3 </ANSWER>",
]
DURS = [0.0, 10.0, 31.6, 150.0]


@pytest.mark.parametrize("text,dur", list(itertools.product(TEXTS, DURS)))
def test_parsers(old, text, dur):
    assert old.audit.parse_native(text, dur) == M.parse_answer(text, dur)
    assert old.tl_eval.parse_native(text, dur) == M.parse_answer(text, dur)
    assert old.gen_eval.parse_native(text, dur) == M.parse_answer_generation(text, dur)
    assert old.acc_eval.parse_native(text, dur) == M.parse_answer_accuracy(text, dur)
    assert old.acc_eval.p4a.parse_window(text, dur) == M.parse_window(text, dur)


def test_iou(old):
    pairs = [((0.0, 10.0), (5.0, 15.0)), ((0.0, 1.0), (2.0, 3.0)), ((3.0, 3.0), (3.0, 3.0)), ((1.5, 7.25), (2.0, 30.0))]
    for a, b in pairs:
        assert old.audit.iou_1d(a, b) == M.interval_iou(a, b)
        assert old.gen_eval.iou_1d(a, b) == M.interval_iou(a, b)
        from evidence_audit.objective import overlap_iou
        assert old.grpo.iou_1d(a, b) == overlap_iou(a, b)


def test_prompts_and_answers(old):
    V = old.trainer
    for k, v in V.NATIVE_PROMPTS.items():
        assert M.PROMPTS[k] == v
    for k, v in old.acc_eval.PROMPTS.items():
        assert M.PROMPTS[k] == v
    for style in M.ANSWER_STYLES:
        for gs, ge in [(0.0, 3.456), (12.345, 17.835), (100.0, 100.05)]:
            assert V.native_completion(gs, ge, style) == M.answer_text(gs, ge, style)


def test_adapter_key_tree_and_remap():
    tool_keys = ["base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight",
                 "base_model.model.visual.blocks.0.mlp.up_proj.lora_B.weight"]
    assert M.adapter_key_tree(tool_keys) == "tf4"
    assert M.adapter_key_tree([M._remap_tf5(k) for k in tool_keys]) == "tf5"
    assert [M._remap_tf5(k) for k in tool_keys] == [
        "base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_A.weight",
        "base_model.model.model.visual.blocks.0.mlp.up_proj.lora_B.weight"]


def test_completion_mask_and_tiling(old):
    import torch
    ids = torch.tensor([[5, 7, 2, 9, 9], [5, 5, 5, 5, 5], [2, 1, 1, 1, 1]])
    a = old.grpo.completion_mask_from_ids(ids, [2])
    b = M.completion_mask_from_ids(ids, [2])
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])
    pin = {"input_ids": torch.arange(6).view(1, 6), "attention_mask": torch.ones(1, 6, dtype=torch.long),
           "mm_token_type_ids": torch.zeros(1, 6, dtype=torch.long), "video_grid_thw": torch.tensor([[2, 4, 4]]),
           "pixel_values_videos": torch.randn(8, 3), "second_per_grid_ts": [1.0]}
    comp = torch.tensor([[11, 12, 2], [13, 2, 0]]); cm = torch.tensor([[1, 1, 1], [1, 1, 0]])
    xa, pa = old.grpo.build_score_inputs(pin, comp, cm, 0)
    xb, pb = M.build_score_inputs(pin, comp, cm, 0)
    assert pa == pb and xa.keys() == xb.keys()
    for k in xa:
        assert (torch.equal(xa[k], xb[k]) if torch.is_tensor(xa[k]) else xa[k] == xb[k])
