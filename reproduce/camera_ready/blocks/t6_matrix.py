"""Table 6 (tab:matrix, paper/tables/app/matrix.tex): the cells without an earlier repo builder.

Reads only root/results/camera_ready/t6_matrix/ (staged by stage_t1_t2_t6_t9.py, manifest files/t6_matrix.json).
Panel (a), top block (600 further test questions; Delta R@0.5 on the full test split):
  * Delta R@0.5 and its interval: PAIRED_R50.json <label>.delta_pts / ci95_pts (paired_r50.py: video-cluster bootstrap,
    10,000 draws, seed 20261111; blocks/t1_main.py recomputes the same point values from the per-question files);
    base levels = R50_base of ours_s0_vs_base451 (Qwen2.5-VL-7B) and B6_vs_tzbase451 (TimeZero).
  * Gamma and its interval: per_op.mask.gamma / gamma_ci95 of the read_14Ln_v1 readout of each pair
    (interval printed for the models within the resolution only, as in the table).
  * lowest to highest over three subsets of 200: min and max of pairs.<name>.S1/S2/S3.mask.gamma in
    INDEP_SUBSETS_SUMMARY_v2.json.
Panel (a), bottom block (first 200, base at 0.480): ours alpha 0.5, seed 2 (internal seed s1) = per_op.mask.gamma of
  gamma_14Ln_natbase_a05_g1_s1_..._node4_... (read_14Ln_v1). The other cells of that block and panel (b) are covered by
  reproduce/tables/T1_audit.tex, S1_audit_matrix.tex, S12_newly_correct.tex and S16_newly_psi.tex.
Rounding: decimal ROUND_HALF_UP on the full-precision value; a value that rounds to zero is printed unsigned.
"""
import json
import os
import sys
from decimal import Decimal, ROUND_HALF_UP

KEY = "t6_matrix"


def fmt(x, nd, sign=True, scale=1):
    q = (Decimal(repr(float(x))) * Decimal(scale)).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP)
    if q == 0:
        return format(abs(q), "f")
    s = format(q, "f")
    return "+" + s if (sign and q > 0) else s


def ci(lo, hi, nd, scale=1):
    return "[%s, %s]" % (fmt(lo, nd, False, scale), fmt(hi, nd, False, scale))


def tex(v):
    v = v.replace("-", "$-$").replace("$-$>", "$\\to$")
    if v.startswith("["):
        a, b = v[1:-1].split(", ")
        return "\\ci{%s}{%s}" % (a, b)
    return v


# (row label, PAIRED_R50 label or None, Gamma readout, Gamma interval printed?, INDEP_SUBSETS_SUMMARY_v2 pair or None)
A600 = [
    ("SFT", "sft_vs_base451", "A1-02_vs_A1-01.json", True, "SFT451"),
    ("mDPO-style", None, "A1-03_vs_A1-01.json", True, "MDPO451"),
    ("IoU-GRPO, 16 frames", None, "A1-08_vs_A1-07.json", True, "public_iougrpo"),
    ("IoU-GRPO, seed 1", "A2s0_vs_base451", "NA_A2_grpo2fps_s0_14Ln_indep600.json", True, None),
    ("IoU-GRPO, seed 2", "A2s1_vs_base451", "NA_A2_grpo2fps_s1_14Ln_indep600.json", True, None),
    ("after 300 of 600 steps", "A2s1c300_vs_base451", "NA_A2_grpo2fps_s1c300_14Ln_indep600.json", True, None),
    ("TimeZero (released)", None, "A1-09_vs_A1-07.json", True, "public_timezero"),
    ("Time-R1 (released)", None, "A1-10_vs_A1-07.json", True, "public_timer1"),
    ("ours, alpha=0.25", None, "A1-15_vs_A1-07.json", False, "ours_a025"),
    ("ours, alpha=0.5", "ours_s0_vs_base451", "A1-04_vs_A1-01.json", False, "ours_a05_s0"),
    ("ours, alpha=0.5, seed 3", "ours_s2_vs_base451", "NA_B1a_qwen_a05_s2_14Ln_indep600.json", False, "ours_a05_s2"),
    ("ours, alpha=1", None, "A1-16_vs_A1-07.json", False, "ours_a10"),
    ("ours, alpha=0.5, 4,800 pairs", None, "ours_l4800__all.json", False, "ours_l4800"),
    ("IoU-GRPO + ours, seed 1", "B5_vs_base451", "NA_B5_grpo_placebo_lam001_s0_14Ln_indep600.json", False, None),
    ("IoU-GRPO + ours, seed 2", "B5s1_vs_base451", "NA_B5s1_grpo_placebo_lam001_s1_14Ln_indep600.json", False, None),
    ("ours, alpha=0.5 #2", None, "A1-13_vs_A1-09.json", False, "ours_tz_a05"),
    ("IoU-GRPO + ours", "B6_vs_tzbase451", "NA_B6_tzgrpo_placebo_lam001_s0_14Ln_indep600.json", False, None),
    ("Time-R1, ours, alpha=0.5", None, "A1-14_vs_A1-10.json", False, "ours_tr1_a05"),
    ("VideoChat-R1, ours, alpha=0.5", None, "A1-06_vs_A1-05.json", False, "ours_vc_a05"),
    ("TimeLens-8B (released) vs. Qwen3-VL-8B", None, "A1-18_vs_A1-17.json", True, "public_timelens"),
    ("TimeLens-8B, ours, alpha=0.25", None, "A1-20_vs_A1-18.json", False, "ours_tl_a025"),
    ("TimeLens-8B, ours, alpha=0.5", None, "A1-19_vs_A1-18.json", False, "ours_tl_a05"),
    ("TimeLens-8B, ours, alpha=1", None, "A1-21_vs_A1-18.json", False, "ours_tl_a10"),
]
SEED2_200 = "gamma_14Ln_natbase_a05_g1_s1_timer1_default_node4_nat_o0n200R3__vs__14Ln_base_timer1_node4_nat_o0n200R3.json"


def build(root):
    D = os.path.join(root, "results", "camera_ready", KEY)
    J = lambda n: json.load(open(os.path.join(D, n), encoding="utf-8"))
    P = J("PAIRED_R50.json")
    S = J("INDEP_SUBSETS_SUMMARY_v2.json")["pairs"]
    rows = [("Qwen2.5-VL-7B, base, level", [("dR", fmt(P["ours_s0_vs_base451"]["R50_base"], 3, sign=False))])]
    for label, pl, gfile, show_ci, sub in A600:
        if label == "ours, alpha=0.5 #2":  # TimeZero group starts here
            rows.append(("TimeZero, base, level", [("dR", fmt(P["B6_vs_tzbase451"]["R50_base"], 3, sign=False))]))
        cv = []
        if pl:
            cv += [("dR", fmt(P[pl]["delta_pts"], 1)), ("dR ci", ci(*P[pl]["ci95_pts"], 1))]
        m = J(gfile)["per_op"]["mask"]
        cv.append(("Gamma", fmt(m["gamma"], 2)))
        if show_ci:
            cv.append(("Gamma ci", ci(*m["gamma_ci95"], 2)))
        if sub:
            v = [S[sub][s]["mask"]["gamma"] for s in ("S1", "S2", "S3")]
            cv.append(("subsets", "%s to %s" % (fmt(min(v), 2), fmt(max(v), 2))))
        rows.append((label, cv))
    cells = [{"panel": "a600", "row": r, "col": c, "value": v} for r, cv in rows for c, v in cv]
    cells.append({"panel": "a200", "row": "ours, alpha=0.5, seed 2", "col": "Gamma mask",
                  "value": fmt(J(SEED2_200)["per_op"]["mask"]["gamma"], 2)})
    body = []
    for r, cv in rows:
        d = dict(cv)
        cell = lambda a: " ".join(tex(d[k]) for k in (a, a + " ci") if k in d)
        body.append("%s & %s & %s & %s & \\\\" % (r.replace(" #2", ""), cell("dR"), cell("Gamma"),
                                                   tex(d.get("subsets", "")).replace(" to ", " to ")))
    body.append("ours, $\\alpha{=}0.5$, seed 2 & & %s & & \\\\" % tex(cells[-1]["value"]))
    return {"table": "Table 6", "label": "tab:matrix", "cells": cells, "tex": "\n".join(body)}


if __name__ == "__main__":
    root = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "stage")
    out = build(root)
    for c in out["cells"]:
        print("%-5s | %-40s | %-9s | %s" % (c["panel"], c["row"], c["col"], c["value"]))
    print(out["tex"])
