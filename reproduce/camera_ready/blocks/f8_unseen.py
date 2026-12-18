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


# ------------------------------------------------------------------ plot (port of make_fig_app_unseen.main)
def plot(root, outdir):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import crstyle as S
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    D = data(root)
    f = lambda t: tuple(float(x) for x in t)
    TOPDATA = {OPS[op]: (SETTINGS[op][0], [(p["setting"], dict(psi=float(p["psi"]), ours=f(p["ours"]), sft=f(p["sft"]),
                                                               big=None if p["big"] is None else f(p["big"])))
                                           for p in D["top"][op]]) for op in ("noise", "gblur")}
    RES = {OPS[op]: float(v) for op, v in D["res"].items()}
    low = [(g, lab, {op: f(v) for op, v in vals.items()}) for g, lab, vals in D["low"]]
    GREYTXT = "#5F6368"

    def labf(fig, x, y, letter, title, P):
        fig.text(x, y, f"({letter}) {title}", fontsize=8, color=P["INK"], ha="left", va="bottom")

    def star(ax, x, y, P, s=40):
        ax.scatter([x], [y], s=s, marker="*", facecolor=P["OURS"], edgecolor=P["OURS"], lw=0.3, zorder=5)

    def vci(ax, x, lo, hi, c):
        ax.plot([x, x], [lo, hi], color=c, lw=0.7, zorder=3, solid_capstyle="butt")

    P = S.use("B")
    FS = 7.0
    W = S.FULL_IN
    nrow_lab = len(low) + len({g for g, _, _ in low})
    RH = 0.125
    CH = nrow_lab * RH + 0.05
    CY = 0.30
    AHh = 1.08
    AY = CY + CH + 0.15 + 0.20 + 0.10 + 0.46
    TY = AY + AHh + 0.08
    H = TY + 0.17
    fig = plt.figure(figsize=(W, H))
    for k, (op, (xlab, pts)) in enumerate(TOPDATA.items()):
        x0 = 0.55 + k * 2.6
        ax = fig.add_axes([x0 / W, AY / H, 2.15 / W, AHh / H])
        labf(fig, (x0 - 0.5) / W, TY / H, "ab"[k],
             "Noise: \u0393 grows with the strength" if k == 0 else "Gaussian blur: the same", P)
        ax.axhspan(-RES[op], RES[op], color=P["BAND"], lw=0, zorder=0)
        ax.axhline(0, color=P["INK2"], lw=0.5, zorder=1)
        xs = [0, 1, 2]
        o = [p["ours"] for _, p in pts]
        sf = [p["sft"] for _, p in pts]
        bg = [(x, p["big"]) for x, (_, p) in zip(xs, pts) if p["big"] is not None]
        ax.plot(xs, [v[0] for v in sf], color=P["ACC"], lw=1.0, zorder=2)
        for x, v in zip(xs, sf):
            vci(ax, x, v[1], v[2], P["ACC_LIGHT"])
            ax.scatter([x], [v[0]], s=14, marker="D", facecolor=P["ACC"], edgecolor="white", lw=0.4, zorder=4)
        ax.plot(xs, [v[0] for v in o], color=P["OURS"], lw=1.4, zorder=3)
        for x, v in zip(xs, o):
            vci(ax, x, v[1], v[2], P["OURS"])
            star(ax, x, v[0], P)
            if x == 0:
                ax.annotate(f"{v[0]:+.2f}", (x, v[0]), xytext=(-7, -1), textcoords="offset points", fontsize=FS,
                            ha="right", va="center", color=P["OURS_TEXT"])
            elif x == 1:
                ax.annotate(f"{v[0]:+.2f}", (x, v[0]), xytext=(6, -2), textcoords="offset points", fontsize=FS,
                            ha="left", va="top", color=P["OURS_TEXT"])
            else:
                ax.annotate(f"{v[0]:+.2f}", (x, v[0]), xytext=(-6, 3), textcoords="offset points", fontsize=FS,
                            ha="right", va="bottom", color=P["OURS_TEXT"])
        ax.plot([b[0] for b in bg], [b[1][0] for b in bg], color=P["OURS"], lw=0.9, ls=(0, (3, 2)), zorder=3)
        for x, v in bg:
            vci(ax, x, v[1], v[2], P["OURS"])
            star(ax, x, v[0], P, s=75)
            ax.annotate(f"{v[0]:+.2f}", (x, v[0]), xytext=(0, 7) if x == 0 else (-6, 3), textcoords="offset points",
                        fontsize=FS, ha="center" if x == 0 else "right", va="bottom", color=P["OURS_TEXT"])
        ax.text(2.12, o[-1][0], "ours", fontsize=FS, color=P["OURS_TEXT"], ha="left", va="center")
        ax.text(2.12, -0.26, "SFT", fontsize=FS, color=GREYTXT, ha="left", va="top")
        if k == 0:
            ax.text(0.95, 1.22, "ours, 4,800 pairs", fontsize=FS, color=P["OURS_TEXT"], ha="right", va="bottom")
        ax.text(-0.55, -0.2, f"resolution \u00b1{RES[op]:.3f}", fontsize=FS, color=GREYTXT, ha="left", va="top")
        ax.set_xlim(-0.6, 2.55)
        ax.set_ylim(-0.52, 2.0)
        ax.set_yticks([0, 1, 2])
        ax.set_yticklabels(["0", "1", "2"], fontsize=FS)
        if k == 0:
            ax.set_ylabel("\u0393, nats per token", fontsize=FS, labelpad=2)
        ax.set_xticks(xs)
        ax.set_xticklabels([s for s, _ in pts], fontsize=FS)
        tX = ax.get_xaxis_transform()
        for x, (_, p) in zip(xs, pts):
            ax.text(x, -0.17 / AHh, f"{p['psi']:.2f}", transform=tX, fontsize=FS, ha="center", va="top", color=GREYTXT)
        ax.text(-0.42, -0.17 / AHh, "base \u03c8", transform=tX, fontsize=FS, ha="right", va="top", color=GREYTXT)
        ax.text(1.0, -0.31 / AHh, xlab, transform=tX, fontsize=FS, ha="center", va="top", color=P["INK"])

    TYc = CY + CH + 0.17
    labf(fig, 0.05 / W, TYc / H, "c", "First 200 questions, first strength: \u0393 stays positive in every model", P)
    cols = [("noise", (-0.12, 0.45), [0, 0.2, 0.4]), ("Gaussian blur", (-0.12, 0.45), [0, 0.2, 0.4]),
            ("patch scrambling", (-0.12, 2.5), [0, 1, 2])]
    LX, CW, CG = 1.55, [0.95, 0.95, 1.75], 0.12
    ys, y, prev = [], nrow_lab - 0.5, None
    heads = []
    for g, lab, _ in low:
        if g != prev:
            heads.append((g, y))
            y -= 1
            prev = g
        ys.append(y)
        y -= 1
    x = LX
    for j, (op, xlim, xt) in enumerate(cols):
        ax = fig.add_axes([x / W, CY / H, CW[j] / W, CH / H])
        ax.axvspan(-RES[op], RES[op], color=P["BAND"], lw=0, zorder=0)
        ax.axvline(0, color=P["INK2"], lw=0.5, zorder=1)
        for (g, lab, vals), yy in zip(low, ys):
            if op not in vals:
                continue
            v, lo, hi = vals[op]
            ax.plot([lo, hi], [yy, yy], color=P["OURS"], lw=0.7, zorder=3, solid_capstyle="butt")
            star(ax, v, yy, P, s=30)
            if op == "patch scrambling":
                ax.text(hi + 0.06, yy, f"{v:+.2f}", fontsize=FS, color=P["OURS_TEXT"], ha="left", va="center")
        ax.set_xlim(*xlim)
        ax.set_ylim(-0.1 + min(ys) - 0.5, nrow_lab)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.set_xticks(xt)
        ax.set_xticklabels([f"{t:g}" for t in xt], fontsize=FS)
        ax.text(0.5 * (xlim[0] + xlim[1]) if j < 2 else 1.0, nrow_lab - 0.05, op, fontsize=FS, ha="center",
                va="bottom", color=P["INK"])
        if j == 0:
            tY = ax.get_yaxis_transform()
            for g, yh in heads:
                ax.text((0.12 - LX) / CW[0], yh, g, transform=tY, fontsize=FS, ha="left", va="center", color=P["INK"])
            for (g, lab, _), yy in zip(low, ys):
                ax.text(-0.06, yy, lab, transform=tY, fontsize=FS, ha="right", va="center", color=P["OURS_TEXT"])
        if j == 2:
            ax.text(RES[op] + 0.05, heads[1][1], f"resolution \u00b1{RES[op]:.3f}", fontsize=FS, color=GREYTXT,
                    ha="left", va="center")
        x += CW[j] + CG
    fig.text((LX + x - CG) / 2 / W, 0.03 / H, "\u0393, nats per token", fontsize=FS, ha="center", va="bottom",
             color=P["INK"])
    os.makedirs(outdir, exist_ok=True)
    out = os.path.join(outdir, "fig_app_unseen")
    fig.savefig(out + ".pdf")
    fig.savefig(out + ".png", dpi=300)
    print("wrote", out + ".pdf", out + ".png")


if __name__ == "__main__":
    args = sys.argv[1:]
    outdir = None
    if "--plot" in args:
        i = args.index("--plot"); outdir = args[i + 1]; del args[i:i + 2]
    root = args[0] if args else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "stage")
    out = build(root)
    for c in out["cells"]:
        print(f"({c['panel']}) {c['row']} | {c['col']} | {c['value']}")
    if outdir:
        plot(root, outdir)
