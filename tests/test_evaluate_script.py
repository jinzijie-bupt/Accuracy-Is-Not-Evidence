"""scripts/evaluate.py against the research evaluators (accuracy for both transformers stacks, TimeLens-Bench,
answers regenerated under edits), with a fake model, processor and decoder. Question selection, queries
(including the mismatched-query pairing), edits, placebo frames, donors, parsers, IoU and the output rows run
unchanged in both."""
import hashlib
import importlib.util
import json
import os
import sys

import numpy as np
import pytest
import torch

from conftest import load_file
from test_audit_loop import FakeModel, FakeProc, _anno, fake_decode, make_inputs

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROV = {"instrument", "instrument_sha16", "trainer_sha16"}


def _script():
    spec = importlib.util.spec_from_file_location("evaluate_script", os.path.join(ROOT, "scripts", "evaluate.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _rows(path):
    return [{k: v for k, v in r.items() if k not in PROV} for r in json.load(open(path, encoding="utf-8"))]


class AccProc(FakeProc):
    """Processor called directly with the frames of process_vision_info (accuracy path)."""

    def __call__(self, text, images=None, videos=None, padding=True, return_tensors="pt", **kw):
        cap = [c for c in self.windows if c in text[0]][0]
        self._last_caption = cap
        extra = json.dumps({k: (v if not isinstance(v, list) or not v or not isinstance(v[0], dict) else
                                [sorted(d.items()) for d in v]) for k, v in sorted(kw.items())}, default=str)
        h = int(hashlib.sha256((text[0] + str(float(videos[0].sum())) + extra).encode()).hexdigest()[:6], 16)
        from test_audit_loop import Inputs
        return Inputs(input_ids=torch.tensor([[1, 2, 3, h % 1000]]))


def fake_pvi(msgs, return_video_kwargs=False):
    v = [p for p in msgs[0]["content"] if p.get("type") == "video"][0]
    fr = fake_decode(v["video"])[0]
    vid = torch.from_numpy(fr).permute(0, 3, 1, 2).float()
    return (None, [vid], {"fps": [2.0]}) if return_video_kwargs else (None, [vid])


def _patch_hf(monkeypatch, proc):
    import transformers
    monkeypatch.setattr(transformers.AutoProcessor, "from_pretrained", staticmethod(lambda *a, **k: proc))
    monkeypatch.setattr(transformers.AutoModelForImageTextToText, "from_pretrained",
                        staticmethod(lambda *a, **k: FakeModel()))
    monkeypatch.setattr(torch.cuda, "set_device", lambda *a, **k: None)


@pytest.mark.parametrize("stack,extra", [("tf5", []), ("tf5", ["--query-op", "foreign", "--query-seed", "3"]),
                                         ("tf5", ["--video-op", "black", "--text-first"]),
                                         ("tf451", []), ("tf451", ["--video-op", "black"])])
def test_accuracy_identical(old, old_dir, tmp_path, monkeypatch, stack, extra):
    import types
    tmp = str(tmp_path)
    anno, windows = _anno(tmp)
    os.makedirs(os.path.join(tmp, "data", "anno"))
    os.replace(anno, os.path.join(tmp, "data", "anno", "charades_sta_test.txt"))
    anno = os.path.join(tmp, "data", "anno", "charades_sta_test.txt")
    proc = AccProc(windows)
    _patch_hf(monkeypatch, proc)
    monkeypatch.setitem(sys.modules, "qwen_vl_utils", types.SimpleNamespace(process_vision_info=fake_pvi))
    R = old.acc_eval if stack == "tf5" else load_file(os.path.join(old_dir, "code", "12p4n_native_acc_eval_tf451_r6.py"),
                                                      "acc_tf451_r6")
    monkeypatch.setattr(R.p4a, "DATA", os.path.join(tmp, "data"))
    monkeypatch.setattr(R.p4a, "VIDEO_DIR", os.path.join(tmp, "videos"))
    out_old = os.path.join(tmp, "old.json")
    monkeypatch.setattr(sys, "argv", ["acc", "--model", "m", "--out", out_old] + extra)
    R.main()

    S = _script()
    monkeypatch.setattr(S, "transformers_major", lambda: 5 if stack == "tf5" else 4)
    monkeypatch.setattr(S, "load_model", lambda *a, **k: (proc, FakeModel()))
    out_new = os.path.join(tmp, "new.json")
    S.main(["accuracy", "--model", "m", "--anno", anno, "--video-dir", os.path.join(tmp, "videos"),
            "--out", out_new] + extra)
    ro, rn = _rows(out_old), _rows(out_new)
    if stack == "tf451":                 # the research 4.51 evaluator did not write the query fields
        rn = [{k: v for k, v in r.items() if k in ro[0]} for r in rn]
    assert ro == rn
    hits = sum(1 for r in rn if "0.00 to 0.50" not in r["raw"])
    assert 0 < hits < len(rn)


@pytest.mark.parametrize("extra", [[], ["--video-op", "black"], ["--text-first", "--n", "7", "--offset", "3"]])
def test_timelens_bench_identical(old, tmp_path, monkeypatch, extra):
    tmp = str(tmp_path)
    rng = np.random.default_rng(1)
    d, windows = {}, {}
    for v in range(6):
        sp, qs = [], []
        for i in range(3 + v % 2):
            s = float(np.round(rng.uniform(0, 15), 1)); e = float(np.round(s + rng.uniform(1, 8), 1))
            cap = f"caption number {v * 10 + i}."
            sp.append([e, s] if i == 2 else [s, e]); qs.append(cap); windows[cap] = (min(s, e), max(s, e))
        if v == 4:
            qs = qs[:-1]
        d["V%02d" % v] = {"duration": 30.0, "spans": sp, "queries": qs}
    anno = os.path.join(tmp, "tl.json")
    json.dump(d, open(anno, "w"))
    proc = FakeProc(windows)
    _patch_hf(monkeypatch, proc)
    V = old.tl_eval.V
    monkeypatch.setattr(V, "native_decode", fake_decode)
    monkeypatch.setattr(V, "_native_inputs", make_inputs)
    monkeypatch.setattr(V, "_fp_dtype_compat", lambda *a, **k: FakeModel())
    out_old = os.path.join(tmp, "old.json")
    monkeypatch.setattr(sys, "argv", ["tl", "--model", "m", "--anno", anno, "--video-dir", tmp, "--out", out_old] + extra)
    old.tl_eval.main()

    S = _script()
    monkeypatch.setattr(S, "load_model", lambda *a, **k: (proc, FakeModel()))
    monkeypatch.setattr(S, "decode_video", fake_decode)
    monkeypatch.setattr(S, "processor_inputs", make_inputs)
    out_new = os.path.join(tmp, "new.json")
    S.main(["timelens-bench", "--model", "m", "--anno", anno, "--video-dir", tmp, "--out", out_new] + extra)
    assert _rows(out_old) == _rows(out_new)


@pytest.mark.parametrize("extra", [["--ops", "none,mask_evid,mask_rand,swap_evid,swap_rand,black"],
                                   ["--ops", "swap_rand,none,mask_rand", "--seed", "7", "--text-first"],
                                   ["--ops", "none,mask_evid,mask_rand", "--n", "11", "--offset", "4"]])
def test_generation_identical(old, tmp_path, monkeypatch, extra):
    tmp = str(tmp_path)
    anno, windows = _anno(tmp)
    proc = FakeProc(windows)
    _patch_hf(monkeypatch, proc)
    V = old.gen_eval.V
    monkeypatch.setattr(V, "native_decode", fake_decode)
    monkeypatch.setattr(V, "_native_inputs", make_inputs)
    monkeypatch.setattr(V, "_fp_dtype_compat", lambda *a, **k: FakeModel())
    out_old = os.path.join(tmp, "old.json")
    monkeypatch.setattr(sys, "argv", ["gen", "--model", "m", "--anno", anno, "--out", out_old] + extra)
    old.gen_eval.main()

    S = _script()
    monkeypatch.setattr(S, "load_model", lambda *a, **k: (proc, FakeModel()))
    monkeypatch.setattr(S, "decode_video", fake_decode)
    monkeypatch.setattr(S, "processor_inputs", make_inputs)
    out_new = os.path.join(tmp, "new.json")
    S.main(["generation", "--model", "m", "--anno", anno, "--video-dir", "videos", "--out", out_new] + extra)
    ro, rn = _rows(out_old), _rows(out_new)
    assert ro == rn
    assert any(r.get("degenerate") for r in rn) and any("swap_donor" in r for r in rn) == ("swap_rand" in extra[1])


def test_readout_commands(old, tmp_path):
    """The read-* subcommands give the research readers' numbers on the same files."""
    from test_readers import _acc_rows, _gen_rows, OPS
    S = _script()
    tmp = str(tmp_path)
    a, b = _acc_rows(300, 1), _acc_rows(300, 2)
    for x, y in zip(b, a):
        x["video"] = y["video"]; x["gsA"] = y["gsA"]; x["geA"] = y["geA"]
    fa, fb = os.path.join(tmp, "a.json"), os.path.join(tmp, "b.json")
    json.dump(a, open(fa, "w")); json.dump(b, open(fb, "w"))
    assert S.main(["read-accuracy", fa]) == old.read_acc.metrics(old.read_acc.load_rows([fa]), 2000, 0)
    assert S.main(["read-paired", "--base", fa, "--trained", fb]) == \
        old.read_sel.read_pair(old.read_acc.load_rows([fa]), old.read_acc.load_rows([fb]), B=4000, seed=0)
    base = _gen_rows(120, 1, {"mask_evid": 0.3}); arm = _gen_rows(120, 2, {"mask_evid": 0.1})
    for q in arm:
        for k in ("n_estar", "nframes", "swap_donor", "mask_rand_idx", "swap_rand_idx", "video", "degenerate"):
            arm[q][k] = base[q][k]
    gb, ga = os.path.join(tmp, "gb.json"), os.path.join(tmp, "ga.json")
    json.dump(list(base.values()), open(gb, "w")); json.dump(list(arm.values()), open(ga, "w"))
    o = old.read_gen2.analyse(old.read_gen1.load_rows([gb]), old.read_gen1.load_rows([ga]), OPS, 4000, 0)
    n = S.main(["read-evidence-share", "--base", gb, "--trained", ga])
    assert json.dumps(o, sort_keys=True, default=str) == json.dumps(n, sort_keys=True, default=str)
    assert S.main(["read-generation", ga]) == old.read_gen1.summarize(old.read_gen1.load_rows([ga]),
                                                                      ["none", "mask_evid", "mask_rand"], 2000, 0)
