"""Builder for Table 8 (tab:seeds-prompts) of the camera-ready paper, all panels.

  (a) tab:add-seeds          seeds under the trained prompt, 600 further test questions
                             A1U_seedpair_s2_vs_s0_mask.json (Qwen2.5-VL-7B), B1B_S2P_SUMMARY.json (TimeZero)
  (b) tab:add-prompts        Gamma(mask) under other prompts, first 200 test questions
                             trained instruction: A5_*_vs_qwenbase451.json and NA_*_tokc_first200.json (subset "all");
                             rewordings / VideoChat-R1 format: TEMPLATE_AXIS_SUMMARY.json (r14.*);
                             mixed-prompt models: WORDING_SWEEP_SUMMARY.json (r14.*) and TEMPLATE_AXIS_SUMMARY.json (vchat__B8)
  (c) tab:add-prompts-behav  generated answers, first 500 test questions; points of R@0.5
                             free generation: TEMPLATE_AXIS_SUMMARY.json p5n.*.all_questions_paired.mask.DiD_contrast_arm_minus_base
                             interval forced: WORDING_SWEEP_SUMMARY.json forced.forced_para2__*.{DiD, arm_split, base_split}

Values are read from full-precision JSON fields and rounded half-up to the printed digits. Gamma under the trained
prompt is coloured against the audit's resolution (0.23 under mask, 0.31 under swap; paper Section 3) and printed with
its interval only within it; the other prompt columns are not coloured, and their intervals are printed only for the
rows that audit one seed against another.
"""
import json
import os
import sys
from decimal import Decimal, ROUND_HALF_UP

KEY = "t8_seeds_prompts"
RES = {"mask": 0.23, "swap": 0.31}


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
    return s.replace("-", "$-$")


def tex_ci(ci_str):
    lo, hi = ci_str[1:-1].split(", ")
    return "\\ci{%s}{%s}" % (tex_num(lo), tex_num(hi))


def load(root, name):
    with open(os.path.join(root, "results", "camera_ready", KEY, name), encoding="utf-8") as f:
        return json.load(f)


class Panel:
    def __init__(self, panel):
        self.panel, self.cells, self.lines = panel, [], []

    def cell(self, row, col, value, style="plain"):
        self.cells.append({"panel": self.panel, "row": row, "col": col, "value": value, "style": style})

    def gamma(self, row, col, g, ci, op, ours):
        p = fsigned(g, 2)
        if abs(g) > RES[op]:
            self.cell(row, col, p, "gout" if ours else "bold")
            return ("\\gout{%s}" if ours else "\\textbf{%s}") % tex_num(p)
        self.cell(row, col, p, "gin")
        t = "\\gin{%s}" % tex_num(p)
        if ci is not None:
            c = fci(ci, 2)
            self.cell(row, col + " CI", c, "ci")
            t += " " + tex_ci(c)
        return t

    def plain(self, row, col, p, ci=None, mark=""):
        self.cell(row, col, p)
        t = tex_num(p) + mark
        if ci is not None:
            c = fci(ci, 2)
            self.cell(row, col + " CI", c, "ci")
            t += " " + tex_ci(c)
        return t


def panel_a(root):
    P = Panel("a")
    a1u = load(root, "A1U_seedpair_s2_vs_s0_mask.json")
    b1b = load(root, "B1B_S2P_SUMMARY.json")["pairs"]
    rows = [("Qwen2.5-VL-7B", "ours, seed 3 against seed 1", "", None, False),
            ("TimeZero", "ours, seed 2 against base", "\\rowcolor{pcrow}", "B1b_tz_s1_vs_tzbase", True),
            ("TimeZero", "ours, seed 2 against seed 1", "", "B1b_tz_s1_vs_tz_s0", False)]
    for base, comp, rc, key, ours in rows:
        row = base + " / " + comp
        if key is None:
            n = a1u["n_cohort"]
            ops = {op: (a1u["per_op"][op]["gamma"], a1u["per_op"][op]["gamma_ci95"]) for op in ("mask", "swap")}
        else:
            r = b1b[key]
            n = r["mask"]["n"]
            assert r["swap"]["n"] == n
            ops = {op: (r[op]["gamma"], r[op]["ci95"]) for op in ("mask", "swap")}
        P.cell(row, "n_cap", str(n))
        parts = [str(n)] + [P.gamma(row, col, ops[op][0], ops[op][1], op, ours) for col, op in (("Gm", "mask"), ("Gs", "swap"))]
        P.lines.append("%s%s & %s & %s \\\\" % (rc, base, comp, " & ".join(parts)))
    return P


def panel_b(root):
    P = Panel("b")
    tax = load(root, "TEMPLATE_AXIS_SUMMARY.json")["r14"]
    wsw = load(root, "WORDING_SWEEP_SUMMARY.json")["r14"]

    def trained(fname):
        m = load(root, fname)["per_op"]["mask"]
        return m["subsets"]["all"]["gamma"], m["n_cohort"]

    cols = ["trained instruction", "rewording 1", "rewording 2", "VideoChat-R1 format"]
    # (label, tex label, trained-instruction file or None/'NA', {col: (source dict, key)}, ours, against)
    T = lambda k: (tax, k)  # noqa: E731
    W = lambda k: (wsw, k)  # noqa: E731
    rows = [("SFT", "SFT", "A5_qwensft_vs_qwenbase451.json",
             [T("para1__sft_vs_qwenbase"), T("para2__sft_vs_qwenbase"), T("vchat__sft_vs_qwenbase")], False, False),
            ("IoU-GRPO", "IoU-GRPO", "NA_A2_grpo2fps_s0_tokc_first200.json",
             [T("para1__a2grpo_s0_vs_qwenbase"), T("para2__a2grpo_s0_vs_qwenbase"), T("vchat__a2grpo_s0_vs_qwenbase")], False, False),
            ("ours, seed 1", "\\rowcolor{pcrow}ours, seed 1", "A5_qwena05_vs_qwenbase451.json",
             [T("para1__a05_s0_vs_qwenbase"), T("para2__a05_s0_vs_qwenbase"), T("vchat__a05_s0_vs_qwenbase")], True, False),
            ("ours, seed 3", "\\rowcolor{pcrow}ours, seed 3", "NA_B1a_qwen_a05_s2_tokc_first200.json",
             [T("para1__a05_s2_vs_qwenbase"), T("para2__a05_s2_vs_qwenbase"), T("vchat__a05_s2_vs_qwenbase")], True, False),
            ("seed 3 against seed 1", "\\quad seed 3 against seed 1", "NA",
             [T("para1__a05_s2_vs_a05_s0"), T("para2__a05_s2_vs_a05_s0"), T("vchat__a05_s2_vs_a05_s0")], False, True),
            ("IoU-GRPO + ours, seed 1", "\\rowcolor{pcrow}IoU-GRPO + ours, seed 1", "NA_B5_grpo_placebo_lam001_s0_tokc_first200.json",
             [T("para1__B5_vs_qwenbase"), T("para2__B5_vs_qwenbase"), T("vchat__B5_vs_qwenbase")], True, False),
            ("IoU-GRPO + ours, seed 2", "\\rowcolor{pcrow}IoU-GRPO + ours, seed 2", "NA_B5s1_grpo_placebo_lam001_s1_tokc_first200.json",
             [T("para1__B5s1_vs_qwenbase"), T("para2__B5s1_vs_qwenbase"), T("vchat__B5s1_vs_qwenbase")], True, False),
            ("seed 2 against seed 1", "\\quad seed 2 against seed 1", "NA",
             [T("para1__B5s1_vs_B5"), T("para2__B5s1_vs_B5"), T("vchat__B5s1_vs_B5")], False, True),
            ("ours, two formats mixed", "\\rowcolor{pcrow}ours, two formats mixed", None,
             [W("para1__B8_qwen_a05_mixfmt_s0_vs_qwenbase"), W("para2__B8_qwen_a05_mixfmt_s0_vs_qwenbase"),
              T("vchat__B8_vs_qwenbase")], True, False),
            ("ours, five wordings mixed", "\\rowcolor{pcrow}ours, five wordings mixed", None,
             [W("para1__B9_qwen_a05_mixw_s2_vs_qwenbase"), W("para2__B9_qwen_a05_mixw_s2_vs_qwenbase"), None], True, False)]
    # footnoted cells: n_cap printed in the footnote instead of the range
    marks = {("ours, seed 3", "rewording 2"): "a", ("seed 3 against seed 1", "rewording 2"): "b"}
    n_marked, n_other = {}, []
    for lab, tex, ftrain, others, ours, against in rows:
        parts = []
        if ftrain == "NA":
            parts.append("\\NA")
        elif ftrain is None:
            parts.append("")
        else:
            g, n = trained(ftrain)
            n_other.append(n)
            parts.append(P.gamma(lab, cols[0], g, None, "mask", ours))
        for col, src in zip(cols[1:], others):
            if src is None:
                parts.append("")
                continue
            r = src[0][src[1]]
            mk = marks.get((lab, col))
            if mk:
                n_marked[mk] = r["n_cohort"]
                P.cell("footnote", "mark " + mk, lab + " | " + col)
            else:
                n_other.append(r["n_cohort"])
            parts.append(P.plain(lab, col, fsigned(r["gamma"], 2), r["ci95"] if against else None,
                                 "$^%s$" % mk if mk else ""))
        P.lines.append(tex + " & " + " & ".join(parts) + " \\\\")
    P.cell("footnote", "n_cap a (ours seed 3, rewording 2)", str(n_marked["a"]))
    P.cell("footnote", "n_cap b (seed 3 against seed 1, rewording 2)", str(n_marked["b"]))
    P.cell("footnote", "n_cap min otherwise", str(min(n_other)))
    P.cell("footnote", "n_cap max otherwise", str(max(n_other)))
    return P


def panel_c(root):
    P = Panel("c")
    p5n = load(root, "TEMPLATE_AXIS_SUMMARY.json")["p5n"]
    forced = load(root, "WORDING_SWEEP_SUMMARY.json")["forced"]

    def did(k):
        return p5n[k]["all_questions_paired"]["mask"]["DiD_contrast_arm_minus_base"]["est"]

    # base level: clean R@0.5 of the base under rewording 2 with the interval forced (same base in every forced pair)
    base_levels = {fplain(forced["forced_para2__%s_vs_qwenbase" % a]["base_split"]["none"]["hit"], 2)
                   for a in ("sft", "a05_s0", "a05_s2")}
    base = next(iter(base_levels)) if len(base_levels) == 1 else "inconsistent %s" % sorted(base_levels)
    P.cell("base, level", "clean R@0.5 forced", base)
    P.lines.append("base, level & \\NA & \\NA & \\NA & %s \\\\" % base)
    rows = [("SFT", "SFT", "sft"),
            ("ours, seed 1", "\\rowcolor{pcrow}ours, seed 1", "a05_s0"),
            ("ours, seed 3", "\\rowcolor{pcrow}ours, seed 3", "a05_s2"),
            ("IoU-GRPO + ours", "\\rowcolor{pcrow}IoU-GRPO + ours", "B5")]

    def have(k):  # a readout absent from the summary, or recorded there as "missing", prints as an empty cell
        return isinstance(p5n.get(k), dict)

    for lab, tex, arm in rows:
        parts = []
        k = "p5n_vchat__%s_vs_qwenbase" % arm
        parts.append(P.plain(lab, "VideoChat-R1 format", fsigned(did(k), 1, 100)) if have(k) else "")
        k = "p5n_para2__%s_vs_qwenbase" % arm
        # SFT has no free-generation readout under rewording 2 (TEMPLATE_AXIS records it as "missing")
        parts.append(P.plain(lab, "rewording 2", fsigned(did(k), 1, 100)) if have(k) else "")
        k = "forced_para2__%s_vs_qwenbase" % arm
        if k in forced:
            parts.append(P.plain(lab, "rewording 2 forced", fsigned(forced[k]["DiD"]["est"], 1, 100)))
            parts.append(P.plain(lab, "clean R@0.5 forced", fplain(forced[k]["arm_split"]["none"]["hit"], 2)))
        else:
            parts += ["", ""]
        P.lines.append(tex + " & " + " & ".join(parts) + " \\\\")
    return P


def build(root):
    panels = [panel_a(root), panel_b(root), panel_c(root)]
    cells = [c for p in panels for c in p.cells]
    return {"table": "Table 8", "label": "tab:seeds-prompts", "cells": cells,
            "tex": "\n\n".join("%% panel (%s)\n" % p.panel + "\n".join(p.lines) for p in panels),
            "tex_by_panel": {p.panel: "\n".join(p.lines) for p in panels}}


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    root = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "stage")
    out = build(root)
    for c in out["cells"]:
        print("(%s) %s | %s | %s" % (c["panel"], c["row"], c["col"], c["value"]))
    print()
    print(out["tex"])
