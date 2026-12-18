"""Readers: the research readers and the package on the same synthetic per-question files give identical outputs."""
import argparse
import json
import os
import random

import numpy as np
import pytest

from evidence_audit import audit as A
from evidence_audit import readouts as R


# ============================================================================ likelihood audit -> Gamma
def _audit_pair(old, tmp_path, shift=0.3, seed=11, n=200, flip=7):
    base = old.read_audit._mk_rows(n, seed, jitter=0.0)
    rng = np.random.default_rng(seed + 5)
    arm = json.loads(json.dumps(base))
    for r in arm:
        if r.get("hit") == 1:
            for op in ("mask", "swap"):
                r[f"{op}_tokmean_drop_evid"] += float(shift + rng.normal(0, 0.2))
                r[f"{op}_drop_evid"] = r[f"{op}_tokmean_drop_evid"] * r["tgt_len"]
    for r in arm[::flip]:                       # some questions answered by only one of the two models
        r["hit"] = 1 - r["hit"]
        if r["hit"] == 1 and "mask_tokmean_drop_evid" not in r:
            r["hit"] = 0
    pb = os.path.join(tmp_path, "base.json"); pa = os.path.join(tmp_path, "trained.json")
    json.dump(base, open(pb, "w")); json.dump(arm, open(pa, "w"))
    return pb, pa, base, arm


@pytest.mark.parametrize("shift,seed,B", [(0.3, 11, 2000), (0.0, 3, 500), (-0.2, 5, 1000)])
def test_gamma_identical(old, tmp_path, shift, seed, B):
    pb, pa, base, arm = _audit_pair(old, str(tmp_path), shift, seed)
    ns = argparse.Namespace(base=pb, arm=pa, out=None, expect_n=200, ops="mask,swap", B=B, seed=0, machine=None,
                            transformers=None, text_first="false", fixed_cohort=None, strict_machine=False, label=None)
    ro = old.read_audit.analyse(ns)
    rn = A.gamma(base, arm, ops=("mask", "swap"), B=B, seed=0)
    assert ro["n_H_int"] == rn["n_H_cap"] and ro["n_hits_base"] == rn["n_hits_base"]
    assert ro["clean_R50_base"] == rn["clean_R50_base"] and ro["clean_R50_arm"] == rn["clean_R50_trained"]
    for op in ("mask", "swap"):
        o, n = ro["per_op"][op], rn["per_op"][op]
        for k in ("gamma", "gamma_ci95", "pos_frac", "gamma_seqsum", "gamma_seqsum_ci95", "n_cohort", "n_videos"):
            assert o[k] == n[k], (op, k)
        assert o["base_all_hits"] == n["base_all_hits"] and o["arm_all_hits"] == n["trained_all_hits"]
        assert o["base_on_cohort"] == n["base_on_cohort"] and o["arm_on_cohort"] == n["trained_on_cohort"]
    assert {op: d for op, d in A.model_drops(arm).items()} == {op: ro["per_op"][op]["arm_all_hits"] for op in ("mask", "swap")}


def test_gamma_fixed_cohort(old, tmp_path):
    pb, pa, base, arm = _audit_pair(old, str(tmp_path))
    cf = os.path.join(str(tmp_path), "cohort.txt")
    want = [0, 2, 4, 6, 8, 1, 10, 30, 44, 100]
    open(cf, "w").write("\n".join(map(str, want)))
    ns = argparse.Namespace(base=pb, arm=pa, out=None, expect_n=200, ops="mask,swap", B=800, seed=0, machine=None,
                            transformers=None, text_first="false", fixed_cohort=cf, strict_machine=False, label=None)
    ro = old.read_audit.analyse(ns)
    rn = A.gamma(base, arm, B=800, seed=0, cohort=want)
    for op in ("mask", "swap"):
        for k in ("gamma", "gamma_ci95", "n_cohort"):
            assert ro["per_op"][op][k] == rn["per_op"][op][k]


# ============================================================================ accuracy
def _acc_rows(n, seed, nvid=40, p_none=0.1):
    rng = random.Random(seed)
    rows = []
    for q in range(n):
        gs = rng.uniform(0, 20); ge = gs + rng.uniform(1, 10)
        r = rng.random()
        pred = None if r < p_none else sorted([gs + rng.gauss(0, 3), ge + rng.gauss(0, 3)])
        if pred is not None and rng.random() < 0.05:
            pred = pred[::-1]
        rows.append({"set": "orig", "qid": q, "video": "v%d.mp4" % rng.randrange(nvid), "caption": "c", "dur": 30.0,
                     "pred": pred, "gsA": gs, "geA": ge, "gsB": None, "geB": None,
                     "raw": "There are none." if pred is None else "<answer>x</answer>", "style": "timer1_default",
                     "fps": 2.0})
    return rows


def test_accuracy_identical(old, tmp_path):
    rows = _acc_rows(500, 1)
    f1, f2 = os.path.join(str(tmp_path), "a.json"), os.path.join(str(tmp_path), "b.json")
    json.dump(rows[:200], open(f1, "w")); json.dump({"rows": rows[200:]}, open(f2, "w"))
    lo, ln = old.read_acc.load_rows([f2, f1]), R.load_accuracy_rows([f2, f1])
    assert lo == ln
    for B, seed in ((2000, 0), (300, 4)):
        assert old.read_acc.metrics(lo, B, seed) == R.accuracy(ln, B, seed)


def test_paired_accuracy_identical(old):
    ref = _acc_rows(400, 2)
    arm = [dict(r) for r in _acc_rows(400, 3)]
    for a, r in zip(arm, ref):
        a["video"] = r["video"]; a["gsA"] = r["gsA"]; a["geA"] = r["geA"]
    for B in (4000, 500):
        assert old.read_sel.read_pair(ref, arm, B=B, seed=0) == R.paired_accuracy(ref, arm, B=B, seed=0)


# ============================================================================ readouts on generated answers
OPS = ["none", "mask_evid", "mask_rand", "swap_evid", "swap_rand", "black"]


def _gen_rows(n, seed, p_hit):
    rng = random.Random(seed)
    rows = {}
    for q in range(n):
        r = {"qid": q, "video": "v%d.mp4" % (q % 37), "degenerate": int(q % 41 == 0), "n_estar": 4 + q % 5,
             "nframes": 60, "swap_donor": "d%d.mp4" % (q % 13), "mask_rand_idx": [q % 7, 9, 11],
             "swap_rand_idx": [1, q % 5 + 20]}
        for op in OPS:
            ph = p_hit.get(op, 0.5)
            parsed = int(rng.random() < 0.93)
            hit = int(parsed and rng.random() < ph)
            r[f"{op}_hit"] = hit; r[f"{op}_parsed"] = parsed; r[f"{op}_iou"] = float(hit) * 0.7
        rows[q] = r
    return rows


def test_evidence_share_identical(old):
    base = _gen_rows(300, 1, {"none": 0.5, "mask_evid": 0.35, "mask_rand": 0.45, "swap_evid": 0.3, "swap_rand": 0.45, "black": 0.1})
    arm = _gen_rows(300, 2, {"none": 0.55, "mask_evid": 0.2, "mask_rand": 0.5, "swap_evid": 0.2, "swap_rand": 0.5, "black": 0.1})
    for q in arm:                                    # same perturbations question by question
        for k in ("n_estar", "nframes", "swap_donor", "mask_rand_idx", "swap_rand_idx", "video", "degenerate"):
            arm[q][k] = base[q][k]
    for ops in (OPS, ["none", "mask_evid", "mask_rand"]):
        o = old.read_gen2.analyse(base, arm, ops, 1000, 0)
        n = R.evidence_share(base, arm, ops, 1000, 0)
        assert json.dumps(o, sort_keys=True, default=str) == json.dumps(n, sort_keys=True, default=str)
        assert old.read_gen1.summarize(arm, ops, 500, 0) == R.generation_summary(arm, ops, 500, 0)


def test_evidence_share_refuses_unpaired(old):
    base = _gen_rows(80, 1, {})
    arm = _gen_rows(80, 2, {})
    arm[5]["mask_rand_idx"] = [0, 1, 2]              # a different placebo draw on one question
    for f in (old.read_gen2.analyse, R.evidence_share):
        with pytest.raises(SystemExit):
            f(base, arm, OPS, 50, 0)
