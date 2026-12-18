"""Table 9 (tab:behaviour-full, paper/tables/app/behaviour-full.tex): the cells without an earlier repo builder.

Reads only root/results/camera_ready/t9_behaviour/ (staged by stage_t1_t2_t6_t9.py, manifest files/t9_behaviour.json).
(a) lower block (setup in which the Charades-STA base reaches 0.507; first 1,000 test questions, read_p5n readouts):
    levels = all_questions.{base,arm}.conditions.{none,mask_evid,mask_rand,swap_evid,swap_rand,black}.R@0.5.est;
    Delta evidence share = all_questions.paired.{swap,mask}.normalised_contrast_diff.est x 100.
    Qwen2.5-VL-7B base from NA_B3 (asserted identical in NA_B1a), TimeZero base and IoU-GRPO + ours from NA_B6.
(c) rebuttal/r2q12/R2Q12_SUMMARY.json rows.<model>.mask.{all,arm_answers}.{n,gamma,ci95} (read_14Ln_tok_v1, first 200).
(d) Delta R@0.5: PAIRED_R50.json delta_pts (2 fps block) and E1_SUMMARY.json rows.{E1_c800,l4800_ours}.dR50 x 100;
    Gamma: per_op.mask.gamma / gamma_ci95 of NA_*_14Ln_indep600 (600 further questions) and
    E1_SUMMARY rows.*.gamma_mask / gamma_mask_ci95 (first 200);
    correct under the mask: capability_aligned.mask.{base,arm}_survival of the p5n readouts;
    Delta share mask: all_questions.paired.mask.normalised_contrast_diff.{est,ci95} x 100 of the p5n readouts;
    mismatched: TNEG_TABLE arms.{A2_grpo2fps_s0,B5_grpo_placebo_lam001_s0,l4800}.foreign_no_interval and
    TNEG_E1 foreign_no_interval; footnote bases = TNEG_TABLE arms.{qwenbase_tf451,qwenbase_tf5}.foreign_no_interval.
Upper block of (a) and panel (b) are covered by reproduce/tables/S6_behavioural.tex and T4_split.tex.
Rounding: decimal ROUND_HALF_UP on the full-precision value; a value that rounds to zero is printed unsigned.
"""
import json
import os
import sys
from decimal import Decimal, ROUND_HALF_UP

KEY = "t9_behaviour"


def fmt(x, nd, sign=True, scale=1):
    q = (Decimal(repr(float(x))) * Decimal(scale)).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP)
    if q == 0:
        return format(abs(q), "f")
    s = format(q, "f")
    return "+" + s if (sign and q > 0) else s


def ci(lo, hi, nd, scale=1):
    return "[%s, %s]" % (fmt(lo, nd, False, scale), fmt(hi, nd, False, scale))


def tex(v):
    v = v.replace("->", "$\\to$").replace("-", "$-$")
    if v.startswith("["):
        a, b = v[1:-1].split(", ")
        return "\\ci{%s}{%s}" % (a, b)
    return v


CONDS = [("clean", "none"), ("mask xE", "mask_evid"), ("mask xO", "mask_rand"), ("swap xE", "swap_evid"),
         ("swap xO", "swap_rand"), ("all-black", "black")]


def build(root):
    D = os.path.join(root, "results", "camera_ready", KEY)
    J = lambda n: json.load(open(os.path.join(D, n), encoding="utf-8"))
    cells = []
    add = lambda panel, row, col, v: cells.append({"panel": panel, "row": row, "col": col, "value": v})

    # ---- (a) lower block
    b3, b1a, b6 = (J(n) for n in ("NA_B3_tsonly_a05_s0_p5n.json", "NA_B1a_qwen_a05_s2_p5n.json",
                                  "NA_B6_tzgrpo_placebo_lam001_s0_p5n.json"))
    assert b3["all_questions"]["base"]["conditions"] == b1a["all_questions"]["base"]["conditions"]
    assert b3["inputs"]["base"] == b1a["inputs"]["base"]

    def levels(row, side, d):
        c = d["all_questions"][side]["conditions"]
        for col, k in CONDS:
            add("a_507", row, col, fmt(c[k]["R@0.5"]["est"], 3, sign=False))

    def shares(row, d):
        p = d["all_questions"]["paired"]
        add("a_507", row, "dshare swap", fmt(p["swap"]["normalised_contrast_diff"]["est"], 1, scale=100))
        add("a_507", row, "dshare mask", fmt(p["mask"]["normalised_contrast_diff"]["est"], 1, scale=100))
    levels("Qwen2.5-VL-7B, base", "base", b3)
    levels("ours, alpha=0.5, seed 3", "arm", b1a); shares("ours, alpha=0.5, seed 3", b1a)
    levels("ours, alpha=0.5, timestamps only", "arm", b3); shares("ours, alpha=0.5, timestamps only", b3)
    levels("TimeZero, base", "base", b6)
    levels("IoU-GRPO + ours", "arm", b6); shares("IoU-GRPO + ours", b6)

    # ---- (c) Gamma on H_cap and on the part still answered under the mask
    q12 = J("R2Q12_SUMMARY.json")["rows"]
    for row, k, show_ci in (("IoU-GRPO, 2 fps", "A2_iougrpo", True), ("IoU-GRPO + ours, 2 fps", "B5_grpo_placebo", False),
                            ("ours, alpha=0.5", "ours_a05_s0", False), ("ours, alpha=0.5, seed 3", "ours_a05_s2", False),
                            ("SFT, 4,800 pairs", "B4_sft4800", True), ("ours, alpha=0.5, 4,800 pairs", "ours_l4800", False)):
        m = q12[k]["mask"]
        add("c", row, "n_cap", str(m["all"]["n"]))
        add("c", row, "Gamma all", fmt(m["all"]["gamma"], 2))
        if show_ci:
            add("c", row, "Gamma all ci", ci(*m["all"]["ci95"], 2))
        add("c", row, "n answered", str(m["arm_answers"]["n"]))
        add("c", row, "Gamma answered", fmt(m["arm_answers"]["gamma"], 2))
        if show_ci:
            add("c", row, "Gamma answered ci", ci(*m["arm_answers"]["ci95"], 2))

    # ---- (d) pairs of models with equal accuracy gains
    P = J("PAIRED_R50.json"); E1 = J("E1_SUMMARY.json")["rows"]
    tneg = J("TNEG_TABLE.json")["arms"]
    D_ROWS = [
        ("IoU-GRPO, seed 1", P["A2s0_vs_base451"]["delta_pts"], "NA_A2_grpo2fps_s0_14Ln_indep600.json", True,
         "NA_A2_grpo2fps_s0_p5n.json", tneg["A2_grpo2fps_s0"]["foreign_no_interval"]),
        ("IoU-GRPO, seed 2", P["A2s1_vs_base451"]["delta_pts"], "NA_A2_grpo2fps_s1_14Ln_indep600.json", True,
         "NA_A2_grpo2fps_s1_p5n.json", None),
        ("IoU-GRPO + ours, seed 1", P["B5_vs_base451"]["delta_pts"], "NA_B5_grpo_placebo_lam001_s0_14Ln_indep600.json",
         False, "NA_B5_grpo_placebo_lam001_s0_p5n.json", tneg["B5_grpo_placebo_lam001_s0"]["foreign_no_interval"]),
        ("IoU-GRPO + ours, seed 2", P["B5s1_vs_base451"]["delta_pts"],
         "NA_B5s1_grpo_placebo_lam001_s1_14Ln_indep600.json", False, "NA_B5s1_grpo_placebo_lam001_s1_p5n.json", None),
        ("SFT, after 800 pairs", 100 * E1["E1_c800"]["dR50"], "E1_c800", True, "E1m_E1_sftckpt_c800_p5n.json",
         J("TNEG_E1.json")["foreign_no_interval"]),
        ("ours, alpha=0.5", 100 * E1["l4800_ours"]["dR50"], "l4800_ours", False, "E1m_ref_l4800_p5n.json",
         tneg["l4800"]["foreign_no_interval"]),
    ]
    for row, dr, g, show_ci, p5n, mis in D_ROWS:
        add("d", row, "dR", fmt(dr, 1))
        if g.endswith(".json"):
            m = J(g)["per_op"]["mask"]; gv, gc = m["gamma"], m["gamma_ci95"]
        else:
            gv, gc = E1[g]["gamma_mask"], E1[g]["gamma_mask_ci95"]
        add("d", row, "Gamma", fmt(gv, 2))
        if show_ci:
            add("d", row, "Gamma ci", ci(*gc, 2))
        p = J(p5n)
        ca = p["capability_aligned"]["mask"]
        add("d", row, "correct under mask", "%s -> %s" % (fmt(ca["base_survival"], 2, sign=False),
                                                          fmt(ca["arm_survival"], 2, sign=False)))
        sh = p["all_questions"]["paired"]["mask"]["normalised_contrast_diff"]
        add("d", row, "dshare mask", fmt(sh["est"], 1, scale=100))
        add("d", row, "dshare mask ci", ci(*sh["ci95"], 1, scale=100))
        if mis is not None:
            add("d", row, "mismatched", fmt(mis, 3, sign=False))
    add("note", "mismatched, bases", "2 fps base", fmt(tneg["qwenbase_tf451"]["foreign_no_interval"], 3, sign=False))
    add("note", "mismatched, bases", "4,800-pair base", fmt(tneg["qwenbase_tf5"]["foreign_no_interval"], 3, sign=False))

    # LaTeX rows
    body = []
    for panel, order in (("a_507", [c for c, _ in CONDS] + ["dshare swap", "dshare mask"]),
                         ("c", ["n_cap", "Gamma all", "n answered", "Gamma answered"]),
                         ("d", ["dR", "Gamma", "correct under mask", "dshare mask", "mismatched"])):
        rws = []
        for c in cells:
            if c["panel"] == panel and c["row"] not in rws:
                rws.append(c["row"])
        for r in rws:
            d = {c["col"]: c["value"] for c in cells if c["panel"] == panel and c["row"] == r}
            cell = lambda a: " ".join(tex(d[k]) for k in (a, a + " ci") if k in d)
            body.append("%s & %s \\\\" % (r, " & ".join(cell(a) for a in order)))
    return {"table": "Table 9", "label": "tab:behaviour-full", "cells": cells, "tex": "\n".join(body)}


if __name__ == "__main__":
    root = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "stage")
    out = build(root)
    for c in out["cells"]:
        print("%-5s | %-34s | %-18s | %s" % (c["panel"], c["row"], c["col"], c["value"]))
    print(out["tex"])
