"""Figure 8 (fig:unseen, paper/sections/app/F.tex; drawn by paper/figures/src/make_fig_app_unseen.py).

build(root) computes every plotted value and every number printed on the figure or in its caption:
  (a) noise and (b) Gaussian blur at three strengths, Qwen2.5-VL-7B, 600 further test questions (read_14Ln_v1 readouts):
        strength 1 = A1U_*_vs_base*.json, strengths 2, 3 = A1S_*_L2 / _L3.json;
        ours = alpha=0.5 vs base (tf4.51), SFT vs the same base, ours 4,800 pairs vs the tf5 base (strengths 1 and 3);
        Gamma, interval = per_op.<op>.gamma, gamma_ci95; base psi = per_op.<op>.base_on_cohort.psi of the alpha=0.5 file.
  (c) first 200 test questions, first strength: S17 rows from the public gamma_14Ln7_* readouts and the node10 rows of
        Time-R1, VideoChat-R1, TimeLens-8B at alpha=0.5 from gamma_unseen_*.json (per_op.<op>.gamma, gamma_ci95).
  resolution of each edit = the farthest end from zero of the interval of the third-seed-vs-first audit
        (A1U_seedpair_s2_vs_s0.json per_op.<op>.gamma_ci95), 3 decimals; caption "placebo drops within" = the largest
        |per_op.<op>.arm_on_cohort.dO| over the S17 rows, 2 decimals (the node10 rows must stay within it).
Values are rounded half-up to the printed digits; the figure plots the rounded values, as the original script does.
usage: python f8_unseen.py [root] [--plot OUTDIR]   (root = folder that contains results/; default ../stage)
       --plot needs matplotlib (e.g. any Python with requirements-analysis.txt); style from crstyle.py next to this file.
"""
import json
import os
import sys
from decimal import Decimal, ROUND_HALF_UP

KEY = "f8_unseen"
OPS = {"noise": "noise", "gblur": "Gaussian blur", "pscram": "patch scrambling"}


def rnd(x, nd):
    return str(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def signed(x, nd):
    s = rnd(x, nd)
    return s if s.startswith("-") else "+" + s


def J(root, rel):
    with open(os.path.join(root, *rel.split("/")), encoding="utf-8") as f:
        return json.load(f)


CR = f"results/camera_ready/{KEY}/"
TOP_FILES = {  # strength index -> (ours, SFT, ours 4,800 pairs or None)
    0: ("A1U_a05_451_vs_base451.json", "A1U_sft451_vs_base451.json", "A1U_l4800_vs_base5.json"),
    1: ("A1S_a05_451_L2.json", "A1S_sft451_L2.json", None),
    2: ("A1S_a05_451_L3.json", "A1S_sft451_L3.json", "A1S_l4800_L3.json")}
SETTINGS = {"noise": ("noise s.d., 8-bit pixel values", ["40", "80", "120"]),
            "gblur": ("blur s.d., pixels", ["3", "6", "10"])}   # design parameters (rebuttal/a1/mk_a1s_jobs.py)
G = "results/judgment_20260921/gamma/"
LOW_FILES = [  # group, label, readout
    ("Qwen2.5-VL-7B", "\u03b1=0.5", G + "gamma_14Ln7_natbase_a05_g1_s0_tf5_timer1_default_node2__vs__14Ln7_base_timer1_default_node2.json"),
    ("Qwen2.5-VL-7B", "\u03b1=0.5, \u03b2=0.03", G + "gamma_14Ln7_natbase_a05_b003_g1_s0_timer1_default_node2__vs__14Ln7_base_timer1_default_node2.json"),
    ("Qwen2.5-VL-7B", "\u03b1=1", G + "gamma_14Ln7_natbase_a10_g1_s0_timer1_default_node2__vs__14Ln7_base_timer1_default_node2.json"),
    ("TimeZero", "\u03b1=0.25", G + "gamma_14Ln7_nattz_a025_g1_s0_timer1_default_node2__vs__14Ln7_tzbase_timer1_default_node2.json"),
    ("TimeZero", "\u03b1=0.5", G + "gamma_14Ln7_nattz_a05_g1_s0_timer1_default_node2__vs__14Ln7_tzbase_timer1_default_node2.json"),
    ("Time-R1", "\u03b1=0.5", CR + "gamma_unseen_tr1a05_vs_tr1base_tf5_node10.json"),
    ("VideoChat-R1", "\u03b1=0.5", CR + "gamma_unseen_vca05_vs_vcbase_tf451fa2_node10.json"),
    ("TimeLens-8B", "\u03b1=0.5", CR + "gamma_unseen_tl8a05_vs_tl8base_tf5_node10.json")]
N_S17 = 5   # the first five rows are the repo's S17 (tab:unseen)


def gci(d, op):
    v = d["per_op"][op]
    return (signed(v["gamma"], 2), rnd(v["gamma_ci95"][0], 2), rnd(v["gamma_ci95"][1], 2))


def data(root):
    """Everything the figure shows, as printed strings."""
    top = {}
    n600 = set()
    for op in ("noise", "gblur"):
        pts = []
        for k in range(3):
            fo, fs, fb = TOP_FILES[k]
            do, ds = J(root, CR + fo), J(root, CR + fs)
            for d in (do, ds):
                assert d["status"] == "OK" and op in d["per_op"]; n600.add(d["n_rows_base"])
            # ours and SFT share the base file; the 4,800-pair model has its own base
            assert do["inputs"][0]["file"] == ds["inputs"][0]["file"]
            p = dict(setting=SETTINGS[op][1][k], psi=rnd(do["per_op"][op]["base_on_cohort"]["psi"], 2),
                     ours=gci(do, op), sft=gci(ds, op), big=None)
            if fb:
                db = J(root, CR + fb); assert db["status"] == "OK"; n600.add(db["n_rows_base"])
                p["big"] = gci(db, op)
            pts.append(p)
        top[op] = pts
    sp = J(root, CR + "A1U_seedpair_s2_vs_s0.json")
    res = {op: rnd(max(abs(x) for x in sp["per_op"][op]["gamma_ci95"]), 3) for op in OPS}
    low, n200, dO = [], set(), []
    for k, (g, lab, f) in enumerate(LOW_FILES):
        d = J(root, f)
        assert d["status"] == "OK"; n200.add(d["n_rows_base"])
        low.append((g, lab, {OPS[op]: gci(d, op) for op in OPS}))
        dO.append([abs(d["per_op"][op]["arm_on_cohort"]["dO"]) for op in OPS])
    do_max = max(max(x) for x in dO[:N_S17])
    assert max(max(x) for x in dO[N_S17:]) <= do_max   # the caption's bound covers the added rows too
    assert len(n600) == 1 and len(n200) == 1
    return dict(top=top, res=res, low=low, do_max=rnd(do_max, 2), n600=str(n600.pop()), n200=str(n200.pop()))


def build(root):
    D = data(root)
    cells = []
    add = lambda p, r, c, v: cells.append({"panel": p, "row": r, "col": c, "value": v})
    for op, letter in (("noise", "a"), ("gblur", "b")):
        for p in D["top"][op]:
            r = f"{OPS[op]}, {p['setting']}"
            add(letter, r, "base psi (printed)", p["psi"])
            for who in ("ours", "sft", "big"):
                if p[who] is None:
                    continue
                for c, v in zip(("Gamma", "lo", "hi"), p[who]):
                    add(letter, f"{r} / {who}", c, v)
                if who in ("ours", "big"):
                    add(letter, f"{r} / {who}", "label (printed)", p[who][0])
        add(letter, "resolution band", "half-width (printed)", D["res"][op])
    for g, lab, vals in D["low"]:
        for op, v in vals.items():
            for c, x in zip(("Gamma", "lo", "hi"), v):
                add("c", f"{g} / {lab} / {op}", c, x)
        add("c", f"{g} / {lab} / patch scrambling", "label (printed)", vals["patch scrambling"][0])
    add("c", "resolution band", "half-width (printed)", D["res"]["pscram"])
    for op, name in (("noise", "noise"), ("gblur", "blur"), ("pscram", "scrambling")):
        add("caption", "resolution", name, D["res"][op])
    add("caption", "placebo drops within", "nats per token", D["do_max"])
    add("caption", "questions", "top panels", D["n600"])
    add("caption", "questions", "bottom panels", D["n200"])
    return {"table": "Figure 8", "label": "fig:unseen", "cells": cells, "tex": ""}


if __name__ == "__main__":
    args = sys.argv[1:]
    root = args[0] if args else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
    out = build(root)
    for c in out["cells"]:
        print(f"({c['panel']}) {c['row']} | {c['col']} | {c['value']}")
