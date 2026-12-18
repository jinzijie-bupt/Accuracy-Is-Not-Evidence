"""The per-question audit loop against the research audit script, with a fake model, processor and decoder.

Everything that decides the audit's numbers -- evidence frames, hit test, donor videos, placebo draws, the seven
edits, the three replicates and the drop arithmetic -- runs unchanged in both; only the forward pass is replaced by
a deterministic function of the frames and the scored text."""
import hashlib
import json
import os
import sys

import numpy as np
import pytest
import torch

from evidence_audit import audit as A
from evidence_audit import data as D

VIDEOS = ["V%02d.mp4" % i for i in range(9)]


def fake_decode(path, *_a, **_k):
    name = os.path.basename(str(path))
    h = int(hashlib.sha256(name.encode()).hexdigest()[:8], 16)
    T = 40 + h % 20
    H = 24 if h % 2 else 28
    frames = np.random.default_rng(h).integers(0, 256, (T, H, 32, 3), dtype=np.uint8)
    return frames, [i / 2.0 for i in range(T)], T / 2.0, 2.0


def _anno(tmp):
    rng = np.random.default_rng(0)
    lines = []
    for q in range(36):
        v = VIDEOS[q % len(VIDEOS)]
        gs = float(np.round(rng.uniform(0, 14), 1)); ge = float(np.round(gs + rng.uniform(1.5, 8), 1))
        if q == 5:
            gs, ge = 40.0, 45.0          # window after the video ends -> no evidence frame (degenerate)
        lines.append(f"{v[:-4]} {gs} {ge}##caption number {q}.")
    p = os.path.join(tmp, "charades_sta_test.txt")
    open(p, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    return p, {f"caption number {q}.": (float(l.split()[1]), float(l.split()[2].split("#")[0])) for q, l in enumerate(lines)}


class Inputs(dict):
    def to(self, *_a, **_k):
        return self

    @property
    def input_ids(self):
        return self["input_ids"]


class FakeProc:
    def __init__(self, windows):
        self.windows = windows

    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True):
        parts = msgs[0]["content"]
        return "|".join(p.get("text", "<video>") for p in parts) + "|assistant:"

    def batch_decode(self, ids, skip_special_tokens=True):
        code = int(ids[0, -1])
        cap = self._last_caption
        gs, ge = self.windows[cap]
        if code % 4 == 0:
            return ["<answer> 0.00 to 0.50 </answer>"]               # a miss
        return ["<answer> %.2f to %.2f </answer>" % (gs + 0.1, ge - 0.1)]


def make_inputs(proc, text, vid, sample_fps):
    cap = [c for c in proc.windows if c in text][0]
    proc._last_caption = cap
    h = int(hashlib.sha256((text + str(int(vid.sum()))).encode()).hexdigest()[:6], 16)
    return Inputs(input_ids=torch.tensor([[1, 2, 3, h % 1000]]))


class FakeModel:
    device = "cpu"

    def eval(self):
        return self

    def generate(self, input_ids=None, **kw):
        return torch.cat([input_ids, input_ids[:, -1:] + 0], dim=1)


def fake_logprob(model, proc, frames, sfps, prompt_text, completion, device, cache, *_a):
    f = frames.astype(np.float64) / 255.0
    per = f.mean(axis=(1, 2, 3))
    w = np.linspace(-1, 1, len(per))
    s = -abs(float((per * w).sum()) + float(per.std()) * 3 + len(prompt_text) * 1e-3) - len(completion) * 0.01
    return torch.tensor(s, dtype=torch.float32), 7 + len(completion) % 3


@pytest.mark.parametrize("extra", [[], ["--legacy-rng"], ["--jitter", "shrink"], ["--R", "2", "--seed", "7"],
                                   ["--answer-style", "vchat", "--prompt-style", "vchat"]])
def test_audit_loop_identical(old, tmp_path, monkeypatch, extra):
    import transformers
    tmp = str(tmp_path)
    anno, windows = _anno(tmp)
    proc = FakeProc(windows)
    V = old.audit.V
    monkeypatch.setattr(V, "native_decode", fake_decode)
    monkeypatch.setattr(V, "_native_inputs", make_inputs)
    monkeypatch.setattr(V, "native_completion_logprob", fake_logprob)
    monkeypatch.setattr(V, "_fp_dtype_compat", lambda *a, **k: FakeModel())
    monkeypatch.setattr(transformers.AutoProcessor, "from_pretrained", staticmethod(lambda *a, **k: proc))
    monkeypatch.setattr(torch.cuda, "set_device", lambda *a, **k: None)
    ops = "mask,swap,noise,pscram,gblur,freeze,occlude"
    out = os.path.join(tmp, "old.json")
    monkeypatch.setattr(sys, "argv", ["audit", "--model", "m", "--anno", anno, "--ops", ops, "--out", out] + extra)
    old.audit.main()
    rows_old = json.load(open(out))

    monkeypatch.setattr(A, "processor_inputs", make_inputs)
    monkeypatch.setattr(A, "answer_logprob", fake_logprob)
    items = D.load_charades_sta(anno)
    opt = dict(zip(extra[::2], extra[1::2])) if "--legacy-rng" not in extra else {}
    seed = int(opt.get("--seed", 1000))
    rows_new = A.audit_model(
        FakeModel(), proc, items, video_dir="videos", all_videos=D.video_list(items), decode=fake_decode,
        ops=ops.split(","), R=int(opt.get("--R", 3)), seed=seed, jitter=opt.get("--jitter", "none"),
        prompt_style=opt.get("--prompt-style", "timer1_default"), answer_style=opt.get("--answer-style", "timer1"),
        legacy_seed=(seed + 0) if "--legacy-rng" in extra else None)
    assert json.loads(json.dumps(rows_new)) == rows_old
    hits = [r for r in rows_old if r.get("hit") == 1]
    assert len(hits) >= 10 and any(r.get("degenerate") for r in rows_old) and any(r.get("hit") == 0 for r in rows_old)


@pytest.mark.parametrize("extra", [[], ["--qid-file", "QIDS", "--n", "9", "--offset", "2"], ["--legacy-rng", "--R", "2"]])
def test_audit_script_identical(old, tmp_path, monkeypatch, extra):
    """scripts/audit.py (argument handling, item selection, output) against the research audit's main()."""
    import importlib.util
    import transformers
    tmp = str(tmp_path)
    anno, windows = _anno(tmp)
    qf = os.path.join(tmp, "qids.json")
    json.dump([30, 2, 17, 5, 8, 11, 23, 1, 0, 33, 34, 12, 6], open(qf, "w"))
    extra = [qf if x == "QIDS" else x for x in extra]
    proc = FakeProc(windows)
    V = old.audit.V
    monkeypatch.setattr(V, "native_decode", fake_decode)
    monkeypatch.setattr(V, "_native_inputs", make_inputs)
    monkeypatch.setattr(V, "native_completion_logprob", fake_logprob)
    monkeypatch.setattr(V, "_fp_dtype_compat", lambda *a, **k: FakeModel())
    monkeypatch.setattr(transformers.AutoProcessor, "from_pretrained", staticmethod(lambda *a, **k: proc))
    monkeypatch.setattr(torch.cuda, "set_device", lambda *a, **k: None)
    ops = "mask,swap,gblur,occlude"
    out_old = os.path.join(tmp, "old.json")
    monkeypatch.setattr(sys, "argv", ["audit", "--model", "m", "--anno", anno, "--ops", ops, "--out", out_old] + extra)
    old.audit.main()

    spec = importlib.util.spec_from_file_location(
        "audit_script", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts", "audit.py"))
    S = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(S)
    monkeypatch.setattr(S, "load_model", lambda *a, **k: (proc, FakeModel()))
    monkeypatch.setattr(A, "decode_video", fake_decode)
    monkeypatch.setattr(A, "processor_inputs", make_inputs)
    monkeypatch.setattr(A, "answer_logprob", fake_logprob)
    out_new = os.path.join(tmp, "new.json")
    S.main(["--model", "m", "--anno", anno, "--ops", ops, "--video-dir", "videos", "--out", out_new] + extra)
    assert json.load(open(out_new)) == json.load(open(out_old))
    g = S.main(["--gamma", out_old, out_new, "--ops", ops])
    assert g["per_op"]["mask"]["gamma"] == 0.0
