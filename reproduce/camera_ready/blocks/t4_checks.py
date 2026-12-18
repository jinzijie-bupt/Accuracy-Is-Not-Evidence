"""Builder for Table 4 (tab:checks) of the camera-ready paper, panels (a)-(d).

  (a) tab:add-flank       edited window moved by one event length      FLANK_SUMMARY.json
  (b) tab:add-occlusion   occlusion and boundary jitter                A4_*.json, A5_*.json (+ one public-dataset file)
  (c) tab:add-competing   against a fixed competing interval           C_*.json
  (d) tab:add-prior       label prior [0, 0.47]                        PRIOR_STRATA_SUMMARY.json, PRIOR_BEHAV_SUMMARY.json
  (e) is the repo's reproduce/tables/S15_scale.tex and is not rebuilt here.

All values are read from full-precision JSON fields and rounded half-up to the printed digits.
The colour of a Gamma cell follows the audit's resolution (Section 3 of the paper): 0.23 nats per token under mask,
0.31 under swap. A Gamma beyond the resolution is printed without its interval (\\gout for our objective, bold
otherwise); one within it is printed with its interval (\\gin).

build(root) reads root/results/camera_ready/t4_checks/*.json and, for the TimeZero "annotated interval" cell of
panel (b), the public-dataset readout
  root/results/judgment_20260921/gamma/gamma_14Ln_nattz_a05_g1_s0_timer1_default_node2__vs__14Ln_tzbase_timer1_default_node2.json
(the same value is printed by the repo's T3_families.tex / S7_operator_components.tex).
"""
import json
import os
import sys
from decimal import Decimal, ROUND_HALF_UP

KEY = "t4_checks"
RES = {"mask": 0.23, "swap": 0.31}
TZ_A05_DATASET = ("results/judgment_20260921/gamma/"
                  "gamma_14Ln_nattz_a05_g1_s0_timer1_default_node2__vs__14Ln_tzbase_timer1_default_node2.json")


# ---------------------------------------------------------------- formatting
def _q(v, nd, scale=1):
    return (Decimal(repr(float(v))) * scale).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP)


def fsigned(v, nd, scale=1):
    """Point estimate of a change: '+x', '-x'; a value that rounds to zero prints '+0.00' if positive, else '0.00'."""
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
    """Interval end: no plus sign, keeps the minus of a negative value that rounds to zero ('-0.00')."""
    d = _q(v, nd, scale)
    return ("-" if v < 0 else "") + "%.*f" % (nd, abs(d))


def fci(ci, nd, scale=1):
    return "[%s, %s]" % (fbound(ci[0], nd, scale), fbound(ci[1], nd, scale))


def tex_num(s):
    return s.replace("-", "$-$").replace("†", "$^\\dagger$")


def tex_ci(ci_str):
    lo, hi = ci_str[1:-1].split(", ")
    return "\\ci{%s}{%s}" % (tex_num(lo), tex_num(hi))


class Panel:
    def __init__(self, panel):
        self.panel = panel
        self.cells = []
        self.lines = []

    def cell(self, row, col, value, style="plain"):
        self.cells.append({"panel": self.panel, "row": row, "col": col, "value": value, "style": style})

    def gamma(self, row, col, g, ci, op, ours, nd=2):
        """Gamma cell coloured against the resolution; interval printed only within it. Returns tex."""
        p = fsigned(g, nd)
        if abs(g) > RES[op]:
            style = "gout" if ours else "bold"
            self.cell(row, col, p, style)
            return ("\\gout{%s}" if ours else "\\textbf{%s}") % tex_num(p)
        self.cell(row, col, p, "gin")
        t = "\\gin{%s}" % tex_num(p)
        if ci is not None:
            c = fci(ci, nd)
            self.cell(row, col + " CI", c, "ci")
            t += " " + tex_ci(c)
        return t

    def plain(self, row, col, p, ci_str=None):
        self.cell(row, col, p, "plain")
        t = tex_num(p)
        if ci_str is not None:
            self.cell(row, col + " CI", ci_str, "ci")
            t += " " + tex_ci(ci_str)
        return t

    def line(self, label_tex, parts):
        self.lines.append(label_tex + " & " + " & ".join(parts) + " \\\\")


def load(root, name):
    with open(os.path.join(root, "results", "camera_ready", KEY, name), encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------- panels
def panel_a(root):
    P = Panel("a")
    fl = load(root, "FLANK_SUMMARY.json")["pairs"]
    pos = ["shiftl1", "event", "shiftr1"]
    cols = ["before", "event", "after"]
    rows = [("SFT", "\\quad SFT", "SFT", False),
            ("ours, alpha=0.5", "\\rowcolor{pcrow}\\quad ours, $\\alpha{=}0.5$", "ours_a05_s0", True),
            ("IoU-GRPO + ours", "\\rowcolor{pcrow}\\quad IoU-GRPO + ours", "B5_grpo_placebo", True)]
    for op in ("mask", "swap"):
        # base psi on the cohort of our alpha=0.5 model (the cohort the paper's base row was read from)
        lab = "%s, base psi" % op
        parts = [P.plain(op + " / " + lab, c, fsigned(fl["ours_a05_s0"][p][op]["base_psi"], 2))
                 for p, c in zip(pos, cols)]
        P.line("%s, base $\\psi$" % op, parts)
        for lab, tex, key, ours in rows:
            parts = []
            for p, c in zip(pos, cols):
                r = fl[key][p][op]
                parts.append(P.gamma(op + " / " + lab, c, r["gamma"], r["ci95"], op, ours))
            P.line(tex, parts)
    return P


def panel_b(root):
    P = Panel("b")
    a5q = load(root, "A5_qwena05_vs_qwenbase451.json")["per_op"]["mask"]
    a5s = load(root, "A5_qwensft_vs_qwenbase451.json")["per_op"]["mask"]
    tz_path = os.path.join(root, *TZ_A05_DATASET.split("/"))
    with open(tz_path, encoding="utf-8") as f:
        tz_ann = json.load(f)["per_op"]["mask"]
    cond = [("annotated interval", "annotated interval", None, None),
            ("boundaries moved inward", "boundaries moved inward", "jit_shrink", "mask"),
            ("boundaries moved outward", "boundaries moved outward", "jit_expand", "mask"),
            ("window shifted left", "window shifted left", "jit_shiftl", "mask"),
            ("window shifted right", "window shifted right", "jit_shiftr", "mask"),
            ("event frozen on prior frame", "event frozen on prior frame", "natocc", "freeze"),
            ("grey box, central 60%", "grey box, central 60\\%", "natocc", "occlude")]
    models = [("ours Qwen2.5-VL-7B", "qwen", True), ("ours TimeZero", "tz", True), ("SFT Qwen2.5-VL-7B", "qwensft", False)]
    n_seen = {"qwen": set(), "tz": set()}
    body = []
    for lab, tex, f, op in cond:
        parts = []
        for col, m, ours in models:
            if f is None:
                r = {"qwen": a5q, "qwensft": a5s}.get(m)
                if r is not None:
                    g, ci, n = r["subsets"]["all"]["gamma"], r["subsets"]["all"]["gamma_ci95"], r["n_cohort"]
                else:
                    g, ci, n = tz_ann["gamma"], tz_ann["gamma_ci95"], tz_ann["n_cohort"]
                    n = None  # the annotated-interval TimeZero cell is read on the paper's own cohort (n=135)
            else:
                r = load(root, "A4_%s_%s.json" % (m, f))["per_op"][op]
                g, ci, n = r["gamma"], r["gamma_ci95"], r["n_cohort"]
            if n is not None:
                n_seen["tz" if m == "tz" else "qwen"].add(n)
            parts.append(P.gamma(lab, col, g, ci, "mask", ours))
        body.append((tex, parts))
    for k, col in (("qwen", "n_cap Qwen2.5-VL-7B"), ("tz", "n_cap TimeZero")):
        v = n_seen[k]
        P.cell("heading", col, str(next(iter(v))) if len(v) == 1 else "inconsistent %s" % sorted(v))
    for tex, parts in body:
        P.line(tex, parts)
    return P


def panel_c(root):
    P = Panel("c")
    rows = [("IoU-GRPO, 2 fps", "IoU-GRPO, 2 fps", "C_A2_grpo2fps_s0.json"),
            ("IoU-GRPO + ours, 2 fps", "\\rowcolor{pcrow}IoU-GRPO + ours, 2 fps", "C_B5_grpo_placebo_lam001_s0.json"),
            ("SFT, 4,800 pairs", "SFT, 4{,}800 pairs", "C_B4_sft_l4800_s0.json"),
            ("ours, alpha=0.5", "\\rowcolor{pcrow}ours, $\\alpha{=}0.5$", "C_qwena05.json"),
            ("ours, alpha=0.5, 4,800 pairs", "\\rowcolor{pcrow}ours, $\\alpha{=}0.5$, 4{,}800 pairs", "C_l4800.json")]
    for lab, tex, f in rows:
        m = load(root, f)["ops"]["mask"]
        parts = []
        for col, k in (("base own prediction", "rel_base"), ("annotated interval shifted", "rel_shift")):
            parts.append(P.plain(lab, col, fsigned(m[k]["Gamma_rel"], 2), fci(m[k]["ci95"], 2)))
        P.line(tex, parts)
    return P


def panel_d(root):
    P = Panel("d")
    st = load(root, "PRIOR_STRATA_SUMMARY.json")
    bh = load(root, "PRIOR_BEHAV_SUMMARY.json")
    w = st["prior"]["window_frac"]
    P.cell("heading", "prior window", "[%s, %s]" % ("%g" % w[0], "%g" % w[1]))
    P.cell("heading", "n fails (600)", str(st["prior"]["indep600_counts"]["prior_fails"]))
    P.cell("heading", "n answers (600)", str(st["prior"]["indep600_counts"]["prior_answers"]))
    P.cell("heading", "n fails (full)", "{:,}".format(bh["strata_n"]["prior_fails"]))
    P.cell("heading", "n answers (full)", "{:,}".format(bh["strata_n"]["prior_answers"]))
    blocks = [("block1", [("SFT", "\\quad SFT", "SFT451", "SFT451", False),
                          ("mDPO-style", "\\quad mDPO-style", "MDPO451", "MDPO451", False),
                          ("IoU-GRPO, 2 fps", "\\quad IoU-GRPO, 2 fps", "A2_iougrpo2fps", "A2_iougrpo2fps", False),
                          ("IoU-GRPO + ours", "\\rowcolor{pcrow}\\quad IoU-GRPO + ours", "B5_grpo_placebo", "B5_grpo_placebo", True),
                          ("ours, alpha=0.5", "\\rowcolor{pcrow}\\quad ours, $\\alpha{=}0.5$", "ours_a05_s0", "ours_a05_s0", True),
                          ("ours, alpha=0.5, seed 3", "\\rowcolor{pcrow}\\quad ours, $\\alpha{=}0.5$, seed 3", "ours_a05_s2", "ours_a05_s2", True)]),
              ("block2", [("IoU-GRPO, 16 frames", "\\quad IoU-GRPO, 16 frames", "public_iougrpo", "public_iougrpo16f", False),
                          ("SFT, 4,800 pairs", "\\quad SFT, 4{,}800 pairs", "B4_sft4800", "B4_sft4800", False),
                          ("ours, alpha=0.5, 4,800 pairs", "\\rowcolor{pcrow}\\quad ours, $\\alpha{=}0.5$, 4{,}800 pairs", "ours_l4800", "ours_l4800", True)])]
    for bname, rows in blocks:
        bases = {fplain(bh["arms"][r[3]]["R50_all"]["base"], 3) for r in rows}
        base = next(iter(bases)) if len(bases) == 1 else "inconsistent %s" % sorted(bases)
        P.cell(bname, "base R@0.5", base)
        P.lines.append("\\multicolumn{6}{@{}l}{\\textit{Against the base at \\Rfive{} %s}} \\\\" % base)
        for lab, tex, sk, bk, ours in rows:
            row = bname + " / " + lab
            sp, ar = st["pairs"][sk], bh["arms"][bk]
            # The table prints the interval of Gamma for the stratum the window fails only; the "window answers"
            # column carries none (as in the original tab:add-prior), although the JSON holds one.
            parts = [P.gamma(row, "Gm window fails", sp["prior_fails"]["mask"]["gamma"],
                             sp["prior_fails"]["mask"].get("ci95"), "mask", ours),
                     P.gamma(row, "Gm window answers", sp["prior_answers"]["mask"]["gamma"], None, "mask", ours)]
            for col, k in (("dR window fails", "R50_prior_fails"), ("dR window answers", "R50_prior_answers"),
                           ("dIoU with window", "prior_pull_all")):
                parts.append(P.plain(row, col, fsigned(ar[k]["delta"], 1, 100), fci(ar[k]["ci95"], 1, 100)))
            P.line(tex, parts)
    return P


def build(root):
    panels = [panel_a(root), panel_b(root), panel_c(root), panel_d(root)]
    cells = [c for p in panels for c in p.cells]
    tex = "\n\n".join("%% panel (%s)\n" % p.panel + "\n".join(p.lines) for p in panels)
    return {"table": "Table 4", "label": "tab:checks", "cells": cells, "tex": tex,
            "tex_by_panel": {p.panel: "\n".join(p.lines) for p in panels},
            "covered": {"e": "release_public/github/reproduce/tables/S15_scale.tex"}}


if __name__ == "__main__":
    root = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "stage")
    out = build(root)
    for c in out["cells"]:
        print("(%s) %s | %s | %s" % (c["panel"], c["row"], c["col"], c["value"]))
    print()
    print(out["tex"])
