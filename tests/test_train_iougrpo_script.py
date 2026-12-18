"""scripts/train_iougrpo.py against the research IoU-GRPO (+ placebo term) trainer, end to end on CPU.

Sampling, answer log-probabilities and the evidence-term scores are replaced by deterministic differentiable
functions of a small parameter vector (policy) and a frozen copy (base); everything else -- question order,
rewards and parser, group advantages, k3 KL, token-level aggregation, the evidence plans and backward, Group-DRO
updates every 8 records, clipping, AdamW with warm-up, checkpoints -- runs unchanged in both programs."""
import importlib.util
import json
import os
import sys

import numpy as np
import pytest
import torch

from evidence_audit.data import DATA_IDS
from test_objective_equivalence import fake_decode, fake_logprob
from test_train_script import TrainModel

HERE = os.path.dirname(os.path.abspath(__file__))
PAIRS = os.path.join(DATA_IDS, "training_pairs_pool_8434.jsonl")
L = 7


class Tok:
    def decode(self, ids, skip_special_tokens=True):
        ids = [i for i in ids if i != 2]
        if len(ids) < 3 or ids[2] % 4 == 0:
            return "I cannot tell."
        return "<answer> %.2f to %.2f </answer>" % (ids[0] / 4.0, ids[0] / 4.0 + ids[1] / 3.0)


class Proc:
    tokenizer = Tok()


def fake_prompt(proc, frames, sfps, caption, style):
    P = 5 + len(caption) % 7
    return {"input_ids": torch.arange(P).view(1, P)}, caption


def fake_sample(model, pin, G, max_new_tokens, temperature, seed_int, eos_ids, pad_id):
    g = torch.Generator().manual_seed(int(seed_int) % (2 ** 62))
    comp = torch.randint(3, 80, (G, L), generator=g)
    lens = torch.randint(3, L + 1, (G,), generator=g)
    for i in range(G):
        if int(lens[i]) < L:
            comp[i, int(lens[i]) - 1] = 2
            comp[i, int(lens[i]):] = pad_id
    cmask = (torch.arange(L).unsqueeze(0) < lens.unsqueeze(1)).long()
    return comp, cmask, lens


def fake_score_inputs(pin, cids, cm, pad_id):
    return {"cids": cids}, int(pin["input_ids"].shape[1])


def fake_logps(model, inp, P, Lc, temperature, keep_name):
    c = inp["cids"].double()
    t = model.theta_ref if model._ref else model.theta
    k = torch.arange(Lc, dtype=torch.float64) / Lc
    return -torch.nn.functional.softplus(t[0] * c / 40.0 + t[1] * k + t[2] * (P / 10.0) + t[3] * c * k / 60.0)


def _load_script():
    spec = importlib.util.spec_from_file_location("train_iougrpo_script",
                                                  os.path.join(os.path.dirname(HERE), "scripts", "train_iougrpo.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


DROP = {"utc", "elapsed", "sec_step", "sec_decode_wait", "sec_generate", "sec_train", "sec_ev", "gpu_mem_max_gb",
        "gpu_mem_grpo_gb", "gpu_mem_ev_gb"}


def _trace(path):
    return [{k: v for k, v in json.loads(l).items() if k not in DROP} for l in open(path, encoding="utf-8")]


@pytest.mark.parametrize("lam", ["0", "0.01", "1.0"])
def test_train_iougrpo_identical(old, tmp_path, monkeypatch, lam):
    import peft
    import transformers
    common = ["--pairs", PAIRS, "--limit", "60", "--model", "m", "--cpu-debug", "--prefetch", "0", "--max-steps", "7",
              "--save-every", "3", "--lr", "1e-2", "--warmup-steps", "3", "--lam", lam]
    monkeypatch.setattr(transformers.AutoProcessor, "from_pretrained", staticmethod(lambda *a, **k: Proc()))
    monkeypatch.setattr(peft, "get_peft_model", lambda m, cfg: m)
    monkeypatch.setattr(peft, "get_peft_model_state_dict", lambda m: {"theta": m.theta})

    R = old.grpo_pc
    G29 = R.G29
    orig_load = R.load_trainer

    def load_trainer(path, sha):
        V, s = orig_load(path, sha)
        monkeypatch.setattr(V, "native_decode", fake_decode)
        monkeypatch.setattr(V, "native_completion_logprob", fake_logprob)
        monkeypatch.setattr(V, "_fp_dtype_compat", lambda *a, **k: TrainModel(0))
        return V, s

    monkeypatch.setattr(R, "load_trainer", load_trainer)
    monkeypatch.setattr(G29, "prompt_inputs_for", lambda V, *a: fake_prompt(*a))
    for mod in (G29,):
        monkeypatch.setattr(mod, "sample_group", fake_sample)
        monkeypatch.setattr(mod, "build_score_inputs", fake_score_inputs)
        monkeypatch.setattr(mod, "completion_logps", fake_logps)
        monkeypatch.setattr(mod, "gen_eos_pad", lambda proc, model: ([2], 0))
        monkeypatch.setattr(mod, "logits_keep_kwarg", lambda model: None)
    out_old = os.path.join(str(tmp_path), "old")
    monkeypatch.setattr(sys, "argv", ["grpo"] + common + ["--out", out_old])
    R.main()

    S = _load_script()
    monkeypatch.setattr(S, "decode_video", fake_decode)
    monkeypatch.setattr(S, "answer_logprob", lambda *a: fake_logprob(*a[:8]))
    monkeypatch.setattr(S, "load_base_model", lambda *a, **k: (Proc(), TrainModel(0)))
    monkeypatch.setattr(S, "add_lora", lambda m, r: m)
    monkeypatch.setattr(S, "prompt_inputs", fake_prompt)
    monkeypatch.setattr(S, "sample_group", fake_sample)
    monkeypatch.setattr(S, "build_score_inputs", fake_score_inputs)
    monkeypatch.setattr(S, "completion_logps", fake_logps)
    monkeypatch.setattr(S, "eos_and_pad", lambda proc, model: ([2], 0))
    monkeypatch.setattr(S, "logits_keep_kwarg", lambda model: None)
    out_new = os.path.join(str(tmp_path), "new")
    S.main(common + ["--out", out_new])

    th_o, th_n = np.load(os.path.join(out_old, "theta.npy")), np.load(os.path.join(out_new, "theta.npy"))
    assert np.array_equal(th_o, th_n) and not np.array_equal(th_n, TrainModel(0).theta.detach().numpy())
    for f in ("grpo_schedule.jsonl", "train_videos.txt"):
        assert open(os.path.join(out_old, f)).read() == open(os.path.join(out_new, f)).read(), f
    to, tn = _trace(os.path.join(out_old, "grpo_trace.jsonl")), _trace(os.path.join(out_new, "grpo_trace.jsonl"))
    assert to == tn and len(tn) == 7
    assert len({r for t in tn for x in t["rewards"] for r in x}) > 3          # rewards vary (advantages nonzero)
    if lam != "0":
        assert all(t["ev_n"] > 0 for t in tn) and tn[-1]["n_dro_updates"] >= 3
    ro = torch.load(os.path.join(out_old, "resume_state.pt"), weights_only=False)
    rn = torch.load(os.path.join(out_new, "resume_state.pt"), weights_only=False)
    for k in ("step", "n_q_done", "n_skipped", "n_method_degenerate", "ev"):
        assert ro[k] == rn[k], k
    assert ro["ident"] == rn["ident"]
