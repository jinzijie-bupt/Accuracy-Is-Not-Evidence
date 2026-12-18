"""Builder for Table 7 (tab:components) of the camera-ready paper, panel (b): other bound constants (tab:add-variants)
and the margins on the timestamps alone (app:add-tsonly). Qwen2.5-VL-7B at alpha=0.5.

  Gamma, dO (trained), base dO     14Ln readouts on the 600 further test questions (A1-04_vs_A1-01, NA_B2a/B2b/B3_*_14Ln_indep600)
  Delta R@0.5, paired              PAIRED_R50.json (ours_s0_vs_base451; paired bootstrap over videos, stored in the file)
  Delta R@0.5, unpaired (dagger)   R@0.5 of the variant minus R@0.5 of the base, both p4nat cells on the full test split (3,720)
  Gamma on timestamp tokens        NA_B3_tsonly_a05_s0_tokc_first200.json, subset "ts" (first 200 test questions)

Panel (a) is the repo's S7_operator_components.tex (drops, Gamma) and S1_audit_matrix.tex (Delta R@0.5, base levels)
and is not rebuilt here. Values are read from full-precision JSON fields and rounded half-up to the printed digits.
"""
import json
import os
import sys
from decimal import Decimal, ROUND_HALF_UP

KEY = "t7_components"
RES = {"mask": 0.23, "swap": 0.31}  # the audit's resolution (paper, Section 3)
DAGGER = "†"


def _q(v, nd, scale=1):
    return (Decimal(repr(float(v))) * scale).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP)


def fsigned(v, nd, scale=1):
    d = _q(v, nd, scale)
    if d == 0:
        return ("+" if v > 0 else "") + "%.*f" % (nd, 0)
    return ("+" if d > 0 else "-") + "%.*f" % (nd, abs(d))


def fplain(v, nd, scale=1):
    d = _q(v, nd, scale)
    if d == 0:
        return "%.*f" % (nd, 0)
    return ("-" if d < 0 else "") + "%.*f" % (nd, abs(d))


def fbound(v, nd, scale=1):
    d = _q(v, nd, scale)
    return ("-" if v < 0 else "") + "%.*f" % (nd, abs(d))


def fci(ci, nd, scale=1):
    return "[%s, %s]" % (fbound(ci[0], nd, scale), fbound(ci[1], nd, scale))


def tex_num(s):
    return s.replace("-", "$-$").replace(DAGGER, "$^\\dagger$")


def tex_ci(ci_str):
    lo, hi = ci_str[1:-1].split(", ")
    return "\\ci{%s}{%s}" % (tex_num(lo), tex_num(hi))


def load(root, name):
    with open(os.path.join(root, "results", "camera_ready", KEY, name), encoding="utf-8") as f:
        return json.load(f)


def build(root):
    cells, lines = [], []

    def cell(row, col, value, style="plain"):
        cells.append({"panel": "b", "row": row, "col": col, "value": value, "style": style})

    def gamma(row, col, g, ci, ours=True):
        p = fsigned(g, 2)
        if abs(g) > RES["mask"]:
            cell(row, col, p, "gout" if ours else "bold")
            return ("\\gout{%s}" if ours else "\\textbf{%s}") % tex_num(p)
        cell(row, col, p, "gin")
        c = fci(ci, 2)
        cell(row, col + " CI", c, "ci")
        return "\\gin{%s} %s" % (tex_num(p), tex_ci(c))

    paired = load(root, "PAIRED_R50.json")["ours_s0_vs_base451"]
    base_cell = load(root, "p4nat_cell__newarm___base_tf451__p4nat_qwenbase_tf451fa2.json")
    rows = [("(1.25, 0.10), whole answer", "\\rowcolor{pcrow}$(1.25, 0.10)$, whole answer",
             "A1-04_vs_A1-01.json", None, None),
            ("(1.0, 0.05), whole answer", "\\rowcolor{pcrow}$(1.0, 0.05)$, whole answer",
             "NA_B2a_bound100_005_s0_14Ln_indep600.json",
             "p4nat_cell__newarm__B2a_bound100_005_s0__p4nat_B2a_bound100_005_s0_tf451fa2.json", None),
            ("(1.5, 0.20), whole answer", "\\rowcolor{pcrow}$(1.5, 0.20)$, whole answer",
             "NA_B2b_bound150_020_s0_14Ln_indep600.json",
             "p4nat_cell__newarm__B2b_bound150_020_s0__p4nat_B2b_bound150_020_s0_tf451fa2.json", None),
            ("(1.25, 0.10), timestamp tokens only", "\\rowcolor{pcrow}$(1.25, 0.10)$, timestamp tokens only",
             "NA_B3_tsonly_a05_s0_14Ln_indep600.json",
             "p4nat_cell__newarm__B3_tsonly_a05_s0__p4nat_B3_tsonly_a05_s0_tf451fa2.json",
             "NA_B3_tsonly_a05_s0_tokc_first200.json")]
    base_dO = set()
    body = []
    for lab, tex, f14, fcell, ftok in rows:
        m = load(root, f14)["per_op"]["mask"]
        base_dO.add(fplain(m["base_on_cohort"]["dO"], 2))
        parts = []
        # Delta R@0.5 in points
        if fcell is None:
            p, c = fsigned(paired["delta_pts"], 1), fci(paired["ci95_pts"], 1)
            cell(lab, "dR", p)
            cell(lab, "dR CI", c, "ci")
            parts.append(tex_num(p) + " " + tex_ci(c))
        else:
            arm = load(root, fcell)
            assert arm["n"] == base_cell["n"] == 3720
            p = fsigned(Decimal(repr(arm["R@0.5"])) - Decimal(repr(base_cell["R@0.5"])), 1, 100) + DAGGER
            cell(lab, "dR", p)
            parts.append(tex_num(p))
        # trained model's placebo drop on the cohort
        p = fplain(m["arm_on_cohort"]["dO"], 2)
        cell(lab, "dO theta", p)
        parts.append(tex_num(p))
        parts.append(gamma(lab, "Gm", m["gamma"], m["gamma_ci95"]))
        if ftok:
            t = load(root, ftok)["per_op"]["mask"]["subsets"]["ts"]
            parts.append(gamma(lab, "Gm timestamp tokens first 200", t["gamma"], t["gamma_ci95"]))
        else:
            parts.append("")
        body.append(tex + " & " + " & ".join(parts) + " \\\\")
    cells.insert(0, {"panel": "b", "row": "heading", "col": "base dO",
                     "value": next(iter(base_dO)) if len(base_dO) == 1 else "inconsistent %s" % sorted(base_dO),
                     "style": "plain"})
    lines = body
    return {"table": "Table 7", "label": "tab:components", "cells": cells, "tex": "\n".join(lines),
            "tex_by_panel": {"b": "\n".join(lines)},
            "covered": {"a": "release_public/github/reproduce/tables/S7_operator_components.tex + S1_audit_matrix.tex"}}


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    root = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "stage")
    out = build(root)
    for c in out["cells"]:
        print("(%s) %s | %s | %s" % (c["panel"], c["row"], c["col"], c["value"]))
    print()
    print(out["tex"])
