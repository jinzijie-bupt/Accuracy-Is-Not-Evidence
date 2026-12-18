"""scripts/train.py against the research trainer, end to end on CPU.

The model is the small differentiable scorer of test_objective_equivalence.py and videos are synthetic; the
schedule, groups, edits, forward order, streamed backward, gradient accumulation and clipping, AdamW, Group-DRO
updates, separation check, checkpoints and the final adapter go through both programs unchanged."""
import importlib.util
import json
import os
import sys

import numpy as np
import pytest
import torch

from evidence_audit.data import DATA_IDS
from test_objective_equivalence import FakeModel as _Scorer, fake_decode, fake_logprob

HERE = os.path.dirname(os.path.abspath(__file__))
PAIRS = os.path.join(DATA_IDS, "training_pairs_pool_8434.jsonl")


class TrainModel(_Scorer):
    def print_trainable_parameters(self):
        pass

    def gradient_checkpointing_enable(self):
        pass

    def enable_input_require_grads(self):
        pass

    def save_pretrained(self, out):
        np.save(os.path.join(out, "theta.npy"), self.theta.detach().numpy())


def _load_script():
    spec = importlib.util.spec_from_file_location("train_script", os.path.join(os.path.dirname(HERE), "scripts", "train.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _strip(x):
    if isinstance(x, dict):
        return {k: _strip(v) for k, v in x.items() if k not in ("elapsed", "elapsed_seconds", "args", "trainer")}
    if isinstance(x, list):
        return [_strip(v) for v in x]
    return x


FLAGS = {
    "main": ["--objective", "groupdro", "--npole", "--dro-group-standardize", "--alpha", "0.5", "--beta", "0.1",
             "--rand-hinge", "1.0", "--separation-check-step", "3"],
    "sft": ["--objective", "mean", "--alpha", "1.0", "--beta", "1e-9"],
}


@pytest.mark.parametrize("name", sorted(FLAGS))
def test_train_script_identical(old, tmp_path, monkeypatch, name):
    import peft
    import transformers
    common = ["--pairs", PAIRS, "--limit", "150", "--model", "m", "--accum", "8", "--lr", "5e-3", "--save-every", "5",
              "--seed", "0"] + FLAGS[name]
    monkeypatch.setattr(torch.cuda, "set_device", lambda *a, **k: None)
    monkeypatch.setattr(torch.cuda, "get_rng_state_all", lambda: [])

    V = old.trainer
    monkeypatch.setattr(V, "native_decode", fake_decode)
    monkeypatch.setattr(V, "native_completion_logprob", fake_logprob)
    monkeypatch.setattr(V, "_fp_dtype_compat", lambda *a, **k: TrainModel(0))
    monkeypatch.setattr(transformers.AutoProcessor, "from_pretrained", staticmethod(lambda *a, **k: None))
    monkeypatch.setattr(peft, "get_peft_model", lambda m, cfg: m)
    out_old = os.path.join(str(tmp_path), "old")
    monkeypatch.setattr(sys, "argv", ["train"] + common + ["--out", out_old])
    V.main()

    S = _load_script()
    monkeypatch.setattr(S, "decode_video", fake_decode)
    monkeypatch.setattr(S, "answer_logprob", lambda *a: fake_logprob(*a[:8]))
    monkeypatch.setattr(S, "load_base_model", lambda *a, **k: (None, TrainModel(0)))
    monkeypatch.setattr(S, "add_lora", lambda m, r: m)
    out_new = os.path.join(str(tmp_path), "new")
    S.main(common + ["--out", out_new])

    th_o, th_n = np.load(os.path.join(out_old, "theta.npy")), np.load(os.path.join(out_new, "theta.npy"))
    assert np.array_equal(th_o, th_n) and not np.array_equal(th_n, TrainModel(0).theta.detach().numpy())
    assert open(os.path.join(out_old, "qcdro_v2_schedule.jsonl")).read() == open(os.path.join(out_new, "schedule.jsonl")).read()
    assert open(os.path.join(out_old, "train_videos.txt")).read() == open(os.path.join(out_new, "train_videos.txt")).read()
    so = _strip(json.load(open(os.path.join(out_old, "qcdro_v2_state.json"))))
    sn = _strip(json.load(open(os.path.join(out_new, "train_state.json"))))
    so.pop("groupdro_update_timing", None)
    assert so == sn and sn["step"] >= 15
    qo = [_strip(json.loads(l)) for l in open(os.path.join(out_old, "q_trace.jsonl"))]
    qn = [_strip(json.loads(l)) for l in open(os.path.join(out_new, "q_trace.jsonl"))]
    assert qo == qn
    if name == "main":
        assert len(qn) == sn["step"] and max(r["max_abs_dev_from_uniform"] for r in qn) > 0
    mo = json.load(open(os.path.join(out_old, "qcdro_v2_manifest.json")))
    mn = json.load(open(os.path.join(out_new, "manifest.json")))
    for k in ("groups", "group_scheme", "group_scheme_fallback", "group_exposure_selected", "schedule",
              "pairs_sha256", "train_video_sha256"):
        assert mo[k] == mn[k], k
    ro = torch.load(os.path.join(out_old, "resume_state.pt"), weights_only=False)
    rn = torch.load(os.path.join(out_new, "resume_state.pt"), weights_only=False)
    for k in ("step", "committed", "pos_next", "committed_positions", "grp_count", "grp_loss_sum", "grp_run_mean",
              "groupdro", "ident"):
        assert ro[k] == rn[k], k
