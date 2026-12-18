"""Table 2 (tab:families-main, paper/tables/T2_main.tex): the cells without an earlier repo builder.

Reads only root/results/camera_ready/t2_families/ (staged by stage_t1_t2_t6_t9.py, manifest files/t2_families.json).
  * Time-R1, VideoChat-R1, TimeLens-8B at alpha 0.5 (node10 transfer run, node10):
      QVHighlights Delta R@0.5 = paired hit difference adapter minus base on the 1,541 questions of the merged
      p6n_qvh files, hit = IoU(pred, (gsA, geA)) >= 0.5 (iou_1d of analysis/read_p4nat_v1.py; equals
      point.delta_marginal of read_p4nat_selective_v1); QVHighlights Gamma = gamma_qvh_* per_op.mask.gamma (first 200);
      unseen edit = gamma_unseen_* per_op.pscram.gamma (patch scrambling, Charades-STA first 200).
  * Lower block (600 further questions, 2 fps, base at R@0.5 0.507): Delta R@0.5 = R@0.5 of the p4nat_cell readout
    of the model minus that of the base (full test split, 3,720 q); Gamma mask and own d_O =
    per_op.mask.gamma and per_op.mask.arm_on_cohort.dO of the NA_*_14Ln_indep600 readouts; seed rows =
    A1U_seedpair_s2_vs_s0_mask per_op.{mask,swap}.gamma (Qwen2.5-VL-7B alpha 0.5, internal seed s2 against s0) and
    B1B_S2P_SUMMARY pairs.B1b_tz_s1_vs_tz_s0.{mask,swap}.gamma (TimeZero, seed s1 against s0).
  * Footnote: the default-bound model (+3.9 from the p4nat_cell readouts, 1.50 = A1-04_vs_A1-01 per_op.mask.gamma).
Rounding: decimal ROUND_HALF_UP on the full-precision value; a value that rounds to zero is printed unsigned.
"""
import json
import os
import sys
from decimal import Decimal, ROUND_HALF_UP

KEY = "t2_families"


def fmt(x, nd, sign=True, scale=1):
    q = (Decimal(repr(float(x))) * Decimal(scale)).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP)
    if q == 0:
        return format(abs(q), "f")
    s = format(q, "f")
    return "+" + s if (sign and q > 0) else s


def tex(v):
    return v.replace("-", "$-$")


def iou_1d(a, b):  # analysis/read_p4nat_v1.py
    if not a or not b or len(a) != 2 or len(b) != 2:
        return 0.0
    s1, e1 = float(a[0]), float(a[1]); s2, e2 = float(b[0]), float(b[1])
    if e1 < s1: s1, e1 = e1, s1
    inter = max(0.0, min(e1, e2) - max(s1, s2)); uni = max(e1, e2) - min(s1, s2)
    return inter / uni if uni > 0 else 0.0


def build(root):
    D = os.path.join(root, "results", "camera_ready", KEY)
    J = lambda n: json.load(open(os.path.join(D, n), encoding="utf-8"))

    def qvh_delta(base, arm):
        B = {int(r["qid"]): r for r in J("p6n_qvh_%s_node10.json" % base)}
        A = {int(r["qid"]): r for r in J("p6n_qvh_%s_node10.json" % arm)}
        assert set(A) == set(B) and len(B) == 1541
        q = sorted(B)
        assert all(str(A[k]["video"]) == str(B[k]["video"]) and A[k]["gsA"] == B[k]["gsA"] for k in q)
        h = lambda R, k: 1 if iou_1d(R[k].get("pred"), (R[k]["gsA"], R[k]["geA"])) >= 0.5 else 0
        return 100.0 * sum(h(A, k) - h(B, k) for k in q) / len(q)

    rows = []
    for name, base, arm, g in (("Time-R1", "tr1base_tf5", "tr1a05_tf5", "tr1a05_vs_tr1base_tf5"),
                               ("VideoChat-R1", "vcbase_tf451fa2", "vca05_tf451fa2", "vca05_vs_vcbase_tf451fa2"),
                               ("TimeLens-8B", "tl8base_tf5", "tl8a05_tf5", "tl8a05_vs_tl8base_tf5")):
        rows.append((name, [("QVH dR", fmt(qvh_delta(base, arm), 1)),
                            ("QVH Gamma", fmt(J("gamma_qvh_gamma_%s_node10.json" % g)["per_op"]["mask"]["gamma"], 2,
                                              sign=False)),
                            ("unseen Gamma", fmt(J("gamma_unseen_%s_node10.json" % g)["per_op"]["pscram"]["gamma"], 2,
                                                 sign=False))]))

    r50 = lambda n: J("p4nat_cell__newarm__%s.json" % n)["R@0.5"]
    base = r50("_base_tf451__p4nat_qwenbase_tf451fa2")
    for label, cell, read in (("bound (1.5, 0.20)", "B2b_bound150_020_s0__p4nat_B2b_bound150_020_s0_tf451fa2",
                               "NA_B2b_bound150_020_s0_14Ln_indep600.json"),
                              ("bound (1.0, 0.05)", "B2a_bound100_005_s0__p4nat_B2a_bound100_005_s0_tf451fa2",
                               "NA_B2a_bound100_005_s0_14Ln_indep600.json"),
                              ("margin on timestamps only", "B3_tsonly_a05_s0__p4nat_B3_tsonly_a05_s0_tf451fa2",
                               "NA_B3_tsonly_a05_s0_14Ln_indep600.json")):
        m = J(read)["per_op"]["mask"]
        rows.append((label, [("dR", fmt(r50(cell) - base, 1, scale=100)),
                             ("Gamma mask", fmt(m["gamma"], 2, sign=False)),
                             ("own d_O", fmt(m["arm_on_cohort"]["dO"], 2, sign=False))]))
    sp = J("A1U_seedpair_s2_vs_s0_mask.json")["per_op"]
    rows.append(("seed 3 against seed 1", [("Gamma mask", fmt(sp["mask"]["gamma"], 2, sign=False)),
                                           ("Gamma swap", fmt(sp["swap"]["gamma"], 2, sign=False))]))
    tz = J("B1B_S2P_SUMMARY.json")["pairs"]["B1b_tz_s1_vs_tz_s0"]
    rows.append(("TimeZero, seed 2 against 1", [("Gamma mask", fmt(tz["mask"]["gamma"], 2, sign=False)),
                                                ("Gamma swap", fmt(tz["swap"]["gamma"], 2, sign=False))]))
    cells = [{"panel": "main", "row": r, "col": c, "value": v} for r, cv in rows for c, v in cv]
    cells += [{"panel": "footnote", "row": "default bound (1.25, 0.10)", "col": "dR",
               "value": fmt(r50("ref_qwena05_s0__p4nat_ref_qwena05_s0_tf451fa2") - base, 1, scale=100)},
              {"panel": "footnote", "row": "default bound (1.25, 0.10)", "col": "Gamma mask",
               "value": fmt(J("A1-04_vs_A1-01.json")["per_op"]["mask"]["gamma"], 2, sign=False)}]
    order = ["dR", "Gamma mask", "Gamma swap", "own d_O", "QVH dR", "QVH Gamma", "unseen Gamma"]
    body = []
    for r, cv in rows:
        d = dict(cv)
        body.append("\\quad %s & %s \\\\" % (r, " & ".join(tex(d.get(c, "")) for c in order)))
    return {"table": "Table 2", "label": "tab:families-main", "cells": cells, "tex": "\n".join(body)}


if __name__ == "__main__":
    root = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "stage")
    out = build(root)
    for c in out["cells"]:
        print("%-9s | %-28s | %-13s | %s" % (c["panel"], c["row"], c["col"], c["value"]))
    print(out["tex"])
