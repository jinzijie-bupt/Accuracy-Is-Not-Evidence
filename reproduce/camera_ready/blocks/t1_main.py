"""Table 1 (tab:main, paper/tables/T1_main.tex): the cells without an earlier repo builder.

Reads only root/results/camera_ready/t1_main/ (staged by stage_t1_t2_t6_t9.py, manifest files/t1_main.json).
  * Delta R@0.5 on Charades-STA (3,720 q) and QVHighlights (1,541 q): paired hit difference arm minus base from the
    per-question prediction files, hit = IoU(pred, (gsA, geA)) >= 0.5 with iou_1d of analysis/read_p4nat_v1.py
    (port of rebuttal/newarm/paired_acc/paired_r50.py and camera_ready/analysis/paired_combo_vs_grpo.py).
  * "minus IoU-GRPO, paired": combined objective minus IoU-GRPO at the same seed, same per-question files
    (paired_combo_vs_grpo.py step 2; video-cluster bootstrap B=10000 seed 20261111 on Charades, B=4000 seed 0 on QVH,
    reported as extra, intervals are not printed in Table 1).
  * TimeLens-8B minus Qwen3-VL-8B: all 3,363 questions of the TimeLens re-annotation (p6n_chtl files) and all 3,720
    Charades-STA questions (p4nat files), scored as in results/judgment_20260921/labelswap/
    paired_tl8b_minus_q3vl8b_labelswap.py (sort_span, gt_of, iou_1d of analysis/read_tl_labelswap_v1.py).
  * Gamma: per_op.mask.gamma of the read_14Ln_v1 readouts (600 further questions on Charades-STA, first 200 of
    QVHighlights). RA-RFT: Delta R@0.5 = A3F results.arm_minus_base.conditions.none.R@0.5.est (forced decoding, first
    1,000), Gamma = A6_14Ln_indep600 per_op.mask.gamma.
Rounding: decimal ROUND_HALF_UP on the full-precision value; a value that rounds to zero is printed unsigned.
"""
import json
import os
import sys
from decimal import Decimal, ROUND_HALF_UP

import numpy as np

KEY = "t1_main"


# ------------------------------------------------------------------ formatting
def fmt(x, nd, sign=True, scale=1):
    q = (Decimal(repr(float(x))) * Decimal(scale)).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP)
    if q == 0:
        return format(abs(q), "f")
    s = format(q, "f")
    return "+" + s if (sign and q > 0) else s


def tex(v):
    return v.replace("-", "$-$")


# ------------------------------------------------------------------ scoring (copied from the analysis scripts)
def iou_1d(a, b):  # analysis/read_p4nat_v1.py
    if not a or not b or len(a) != 2 or len(b) != 2:
        return 0.0
    s1, e1 = float(a[0]), float(a[1]); s2, e2 = float(b[0]), float(b[1])
    if e1 < s1: s1, e1 = e1, s1
    inter = max(0.0, min(e1, e2) - max(s1, s2)); uni = max(e1, e2) - min(s1, s2)
    return inter / uni if uni > 0 else 0.0


def load(p, n):
    rows = {int(r["qid"]): r for r in json.load(open(p, encoding="utf-8"))}
    assert len(rows) == n, (p, len(rows))
    return rows


def hits(rows, q):
    return np.array([iou_1d(rows[k].get("pred"), (rows[k]["gsA"], rows[k]["geA"])) >= 0.5 for k in q], float)


def setup(first):
    q = sorted(first); vids = sorted({str(first[k]["video"]) for k in q}); vi = {v: j for j, v in enumerate(vids)}
    return q, vids, np.array([vi[str(first[k]["video"])] for k in q])


def boot(d, g, nv, B, seed):
    sd = np.bincount(g, d, nv); sn = np.bincount(g, None, nv)
    rng = np.random.default_rng(seed); bs = np.empty(B)
    for i in range(B):
        idx = rng.integers(0, nv, nv); bs[i] = sd[idx].sum() / sn[idx].sum()
    return np.percentile(bs, [2.5, 97.5])


def pair(pa, pb, n):
    """hits of file pa and file pb on the same questions; pb defines question order and video clusters."""
    A, Bm = load(pa, n), load(pb, n)
    q, vids, g = setup(Bm)
    assert all(str(A[k]["video"]) == str(Bm[k]["video"]) and A[k]["gsA"] == Bm[k]["gsA"] for k in q)
    return hits(A, q), hits(Bm, q), g, len(vids)


# TimeLens label-swap scoring (analysis/read_tl_labelswap_v1.py)
def sort_span(p):
    if not p or len(p) != 2 or p[0] is None or p[1] is None:
        return None
    s, e = float(p[0]), float(p[1])
    return (e, s) if e < s else (s, e)


def iou_tl(a, b):
    if not a or not b or len(a) != 2 or len(b) != 2:
        return 0.0
    s1, e1 = float(a[0]), float(a[1]); s2, e2 = float(b[0]), float(b[1])
    if e1 < s1: s1, e1 = e1, s1
    if e2 < s2: s2, e2 = e2, s2
    inter = max(0.0, min(e1, e2) - max(s1, s2)); uni = max(e1, e2) - min(s1, s2)
    return inter / uni if uni > 0 else 0.0


def gt_of(r):
    gs, ge = float(r["gsA"]), float(r["geA"])
    return (ge, gs) if ge < gs else (gs, ge)


def tl_full(pa, pb):
    A = sorted(json.load(open(pa, encoding="utf-8")), key=lambda r: int(r["qid"]))
    Bq = sorted(json.load(open(pb, encoding="utf-8")), key=lambda r: int(r["qid"]))
    assert [int(r["qid"]) for r in A] == [int(r["qid"]) for r in Bq]
    assert all(os.path.splitext(str(x["video"]))[0] == os.path.splitext(str(y["video"]))[0] and gt_of(x) == gt_of(y)
               for x, y in zip(A, Bq))
    g = [gt_of(r) for r in A]
    hT = np.array([1.0 if iou_tl(sort_span(r.get("pred")), gg) >= 0.5 else 0.0 for r, gg in zip(A, g)])
    hQ = np.array([1.0 if iou_tl(sort_span(r.get("pred")), gg) >= 0.5 else 0.0 for r, gg in zip(Bq, g)])
    return (hT - hQ).mean(), len(A)


# ------------------------------------------------------------------ build
def build(root):
    D = os.path.join(root, "results", "camera_ready", KEY)
    f = lambda n: os.path.join(D, n)
    J = lambda n: json.load(open(f(n), encoding="utf-8"))
    gam = lambda n: J(n)["per_op"]["mask"]["gamma"]

    ch = {k: f("p4nat_%s_tf451fa2_node7_o0n3720.json" % k) for k in
          ("qwenbase", "ref_qwensft", "A2_grpo2fps_s0", "A2_grpo2fps_s1", "ref_qwena05_s0", "B1a_qwen_a05_s2",
           "B5_grpo_placebo_lam001_s0", "B5s1_grpo_placebo_lam001_s1")}
    qv = {k: f("p6n_qvh_%s_tf451fa2_o0n1541.json" % k) for k in
          ("base451", "sft451", "A2_grpo2fps", "a05_s0", "B5_grpo_placebo")}
    qv["A2_s1"] = f("p6n_qvh_A2_s1_node10_tf451fa2_o0n1541.json")
    qv["B5_s1"] = f("p6n_qvh_B5_s1_node10_tf451fa2_o0n1541.json")

    extra = {}

    def dch(arm):  # Charades Delta R@0.5 in points, arm vs the 2 fps Qwen2.5-VL-7B base
        ha, hb, _, _ = pair(ch[arm], ch["qwenbase"], 3720)
        return 100 * (ha - hb).mean()

    def dqv(arm):
        ha, hb, _, _ = pair(qv[arm], qv["base451"], 1541)
        return 100 * (ha - hb).mean()

    def combo(c, g_, n, B, seed, name):
        hc, hg, g, nv = pair(c, g_, n)
        d = hc - hg; lo, hi = boot(d, g, nv, B, seed)
        extra[name] = {"delta_pts": 100 * d.mean(), "ci95_pts": [100 * lo, 100 * hi], "n": n, "B": B, "seed": seed}
        return 100 * d.mean()

    hb_ch = hits(load(ch["qwenbase"], 3720), sorted(load(ch["qwenbase"], 3720)))
    hb_qv = hits(load(qv["base451"], 1541), sorted(load(qv["base451"], 1541)))

    rows = []  # (row label, [(col, value)])
    rows.append(("base, level", [("Charades dR", fmt(hb_ch.mean(), 3, sign=False)),
                                 ("QVH dR", fmt(hb_qv.mean(), 3, sign=False))]))
    rows.append(("SFT", [("Charades dR", fmt(dch("ref_qwensft"), 1)),
                         ("Charades Gamma", fmt(gam("A1-02_vs_A1-01.json"), 2)),
                         ("QVH dR", fmt(dqv("sft451"), 1)),
                         ("QVH Gamma", fmt(gam("QVH_sft451_vs_base451_gamma.json"), 2))]))
    rows.append(("IoU-GRPO", [("Charades dR#1", fmt(dch("A2_grpo2fps_s0"), 1)),
                              ("Charades dR#2", fmt(dch("A2_grpo2fps_s1"), 1)),
                              ("Charades Gamma#1", fmt(gam("NA_A2_grpo2fps_s0_14Ln_indep600.json"), 2)),
                              ("Charades Gamma#2", fmt(gam("NA_A2_grpo2fps_s1_14Ln_indep600.json"), 2)),
                              ("QVH dR#1", fmt(dqv("A2_grpo2fps"), 1)),
                              ("QVH dR#2", fmt(dqv("A2_s1"), 1)),
                              ("QVH Gamma#1", fmt(gam("QVH_A2_grpo2fps_vs_base451_gamma.json"), 2)),
                              ("QVH Gamma#2", fmt(gam("QVH_A2_s1_node10_vs_base451_node10_gamma.json"), 2))]))
    rows.append(("ours", [("Charades dR#1", fmt(dch("ref_qwena05_s0"), 1)),
                          ("Charades dR#2", fmt(dch("B1a_qwen_a05_s2"), 1)),
                          ("Charades Gamma#1", fmt(gam("A1-04_vs_A1-01.json"), 2)),
                          ("Charades Gamma#2", fmt(gam("NA_B1a_qwen_a05_s2_14Ln_indep600.json"), 2)),
                          ("QVH dR", fmt(dqv("a05_s0"), 1)),
                          ("QVH Gamma", fmt(gam("QVH_a05_s0_vs_base451_gamma.json"), 2))]))
    rows.append(("IoU-GRPO + ours", [("Charades dR#1", fmt(dch("B5_grpo_placebo_lam001_s0"), 1)),
                                     ("Charades dR#2", fmt(dch("B5s1_grpo_placebo_lam001_s1"), 1)),
                                     ("Charades Gamma#1", fmt(gam("NA_B5_grpo_placebo_lam001_s0_14Ln_indep600.json"), 2)),
                                     ("Charades Gamma#2", fmt(gam("NA_B5s1_grpo_placebo_lam001_s1_14Ln_indep600.json"), 2)),
                                     ("QVH dR#1", fmt(dqv("B5_grpo_placebo"), 1)),
                                     ("QVH dR#2", fmt(dqv("B5_s1"), 1)),
                                     ("QVH Gamma#1", fmt(gam("QVH_B5_grpo_placebo_vs_base451_gamma.json"), 2)),
                                     ("QVH Gamma#2", fmt(gam("QVH_B5_s1_node10_vs_base451_node10_gamma.json"), 2))]))
    rows.append(("minus IoU-GRPO, paired", [
        ("Charades dR#1", fmt(combo(ch["B5_grpo_placebo_lam001_s0"], ch["A2_grpo2fps_s0"], 3720, 10000, 20261111,
                                    "charades_s0"), 1)),
        ("Charades dR#2", fmt(combo(ch["B5s1_grpo_placebo_lam001_s1"], ch["A2_grpo2fps_s1"], 3720, 10000, 20261111,
                                    "charades_s1"), 1)),
        ("QVH dR#1", fmt(combo(qv["B5_grpo_placebo"], qv["A2_grpo2fps"], 1541, 4000, 0, "qvh_s0"), 1)),
        ("QVH dR#2", fmt(combo(qv["B5_s1"], qv["A2_s1"], 1541, 4000, 0, "qvh_s1"), 1))]))
    tl_tl, n_tl = tl_full(f("p6n_chtl_timelens8b_timelens_node3.json"), f("p6n_chtl_q3vl8b_timelens_node3.json"))
    tl_sta, n_sta = tl_full(f("p4nat_timelens8b_timelens_tf5meta_node3_full.json"),
                            f("p4nat_q3vl8b_timelens_tf5meta_node3_full.json"))
    assert n_sta == 3720
    a3f = J("A3F_rarft_vs_tr1base.json")["results"]["arm_minus_base"]["conditions"]["none"]["R@0.5"]["est"]
    rows += [
        ("TimeZero vs. Qwen2.5-VL-7B", [("Charades Gamma", fmt(gam("A1-09_vs_A1-07.json"), 2))]),
        ("Time-R1 vs. Qwen2.5-VL-7B", [("Charades Gamma", fmt(gam("A1-10_vs_A1-07.json"), 2))]),
        ("TimeLens-8B vs. Qwen3-VL-8B", [("Charades dR", fmt(100 * tl_tl, 1)),
                                         ("Charades Gamma", fmt(gam("A1-18_vs_A1-17.json"), 2))]),
        ("RA-RFT vs. Time-R1", [("Charades dR", fmt(a3f, 1, scale=100)),
                                ("Charades Gamma", fmt(gam("A6_14Ln_indep600.json"), 2))]),
    ]
    cells = [{"panel": "main", "row": r, "col": c, "value": v} for r, cv in rows for c, v in cv]
    cells += [{"panel": "footnote", "row": "TimeLens re-annotation", "col": "questions", "value": "{:,}".format(n_tl)},
              {"panel": "footnote", "row": "TimeLens-8B on the original labels", "col": "Charades dR",
               "value": fmt(100 * tl_sta, 1)}]
    # LaTeX body rows (assigned cells only; columns: Charades dR, Gamma, QVH dR, Gamma)
    get = {(c["row"], c["col"]): c["value"] for c in cells}

    def col(r, c):
        if (r, c) in get:
            return tex(get[(r, c)])
        if (r, c + "#1") in get:
            return tex(get[(r, c + "#1")]) + ", " + tex(get[(r, c + "#2")])
        return ""
    body = []
    for r, _ in rows:
        body.append("\\quad %s & %s \\\\" % (r, " & ".join(col(r, c) for c in
                                                     ("Charades dR", "Charades Gamma", "QVH dR", "QVH Gamma"))))
    return {"table": "Table 1", "label": "tab:main", "cells": cells, "tex": "\n".join(body),
            "extra": {"combo_minus_grpo": extra, "tl8b_minus_q3_original_labels_pts": 100 * tl_sta,
                      "tl8b_minus_q3_tl_labels_pts": 100 * tl_tl}}


if __name__ == "__main__":
    root = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "stage")
    out = build(root)
    for c in out["cells"]:
        print("%-9s | %-30s | %-17s | %s" % (c["panel"], c["row"], c["col"], c["value"]))
    print(out["tex"])
    print(json.dumps(out["extra"], indent=1))
