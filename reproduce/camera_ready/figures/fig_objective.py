"""Figure fig_objective (main text): each model's own placebo drop and evidence drop, per objective.

Port of the paper's make_fig_objective.py. One row per objective trained from Qwen2.5-VL-7B on the same 2,400 pairs at
alpha=0.5 (plus base, SFT, mDPO-style); first 200 Charades-STA test questions, questions both the model and its base
localise, 3 placebo draws, nats per token.
Inputs: results/judgment_20260921/gamma/gamma_14Ln_*.json (per_op.mask.arm_on_cohort, base_on_cohort, gamma);
dR@0.5 (points, full test split, paired with the base) from reproduce/tables/T1_audit.tex and T2_objectives.tex.
usage: python fig_objective.py [root] [--out DIR]   -> fig_objective.{pdf,png}
"""
import re

import _common as C

G = "results/judgment_20260921/gamma/"
# key -> (row label, weights label, readout, (table, row label) of dR@0.5)
SRC = {
    "sft": ("SFT", "", "gamma_14Ln_natsft_b0_s0_timer1_default_node4__vs__14Ln_base_timer1_node4.json",
            ("T1_audit.tex", r"\quad SFT &")),
    "mdpo": ("mDPO-style", "", "gamma_14Ln_natmdpo_a05_s0_timer1_default_node4__vs__14Ln_base_timer1_node4.json",
             ("T1_audit.tex", r"\quad mDPO-style &")),
    "single": ("margin", "", "gamma_14Ln_natbase_a05_abl_single_s0_timer1_default_node1__vs__14Ln_base_timer1_default_node1.json",
               ("T2_objectives.tex", "evidence margin only &")),
    "uni_nob": ("margin + contrast", "uniform",
                "gamma_14Ln_natbase_a05_abl_uniform_nohinge_s0_timer1_default_node3__vs__14Ln_base_timer1_default_node3.json",
                ("T2_objectives.tex", "no bound, uniform &")),
    "dro_nob": ("margin + contrast", "Group DRO",
                "gamma_14Ln_natbase_a05_abl_nohinge_s0_timer1_default_node3__vs__14Ln_base_timer1_default_node3.json",
                ("T2_objectives.tex", "no placebo bound &")),
    "uni_full": ("margin + contrast + bound", "uniform",
                 "gamma_14Ln_natbase_a05_abl_nodro_s0_timer1_default_node3__vs__14Ln_base_timer1_default_node3.json",
                 ("T2_objectives.tex", "uniform weights &")),
    "ours": ("margin + contrast + bound", "Group DRO",
             "gamma_14Ln_natbase_a05_g1_s0_timer1_default_node4__vs__14Ln_base_timer1_node4.json",
             ("T1_audit.tex", r"\rowcolor{pcrow}\quad $\alpha{=}0.5$ &")),
}
RES = 0.23   # seed-to-seed resolution of Gamma under mask (paper Sec. 2)


def table_dr(table, row):
    """First number of the Delta R@0.5 cell: '\\est{\\textbf{\\boldmath $-$3.8}}{...}{...}' -> -3.8."""
    hits = [ln for ln in C.table_lines(table) if ln.startswith(row)]
    assert len(hits) == 1, (table, row, len(hits))
    cell = hits[0].split("&")[1].replace("$-$", "-")
    return float(re.search(r"[-+]?\d+\.\d+", cell).group(0))


def read(root, key):
    _, _, f, (tab, row) = SRC[key]
    m = C.J(root, G + f)["per_op"]["mask"]
    return dict(dE=m["arm_on_cohort"]["dE"], dO=m["arm_on_cohort"]["dO"], g=m["gamma"],
                bdE=m["base_on_cohort"]["dE"], bdO=m["base_on_cohort"]["dO"], n=m["n_cohort"], dR=table_dr(tab, row))


def fmt(v, nd=2):
    if abs(v) < 0.5 * 10 ** -nd:
        v = 0.0
    s = f"{v:+.{nd}f}" if v != 0 else f"{0:.{nd}f}"
    return s.replace("-", "−")


def plot(root, outdir):
    S = C.style()
    plt = C.pyplot()
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle
    from matplotlib.transforms import blended_transform_factory as blend
    P = S.use("B")
    import matplotlib._mathtext as mt
    mt.SHRINK_FACTOR = 0.8                 # 7.5 pt text -> 6.0 pt subscripts
    rows = {k: read(root, k) for k in SRC}
    b = rows["ours"]                       # base levels taken from the full objective's own pair
    rows["base"] = dict(dE=b["bdE"], dO=b["bdO"])
    order = ["base", "sft", "mdpo", None, "single", None, "uni_nob", "dro_nob", None, "uni_full", "ours"]
    ys, y = {}, 0.0
    for k in reversed(order):              # None = small gap between groups
        if k is None:
            y += 0.45
        else:
            ys[k] = y
            y += 1.0
    top = y - 1.0
    H = 2.45
    FS = 7.5
    fig = plt.figure(figsize=(S.FULL_IN, H))
    AX_L, AX_R, AX_B, AX_T = 0.445, 0.745, 0.15, 0.80
    ax = fig.add_axes([AX_L, AX_B, AX_R - AX_L, AX_T - AX_B])
    X0, X1 = -0.25, 3.65
    ax.set_xlim(X0, X1)
    ax.set_ylim(-0.55, top + 0.5)
    ax.patch.set_alpha(0)
    tr = blend(fig.transFigure, ax.transData)
    LAB_R, W_L = 0.315, 0.325              # objective column right edge, weights column left edge
    COLS = (0.81, 0.90, 0.988)             # right edges of own d_O, Gamma, dR columns
    yo = ys["ours"]
    fig.patches.append(Rectangle((0.005, yo - 0.48), 0.99, 0.96, transform=tr, fc=P["OURS_TINT"], ec="none",
                                 zorder=-5))
    ysep = (ys["mdpo"] + ys["single"]) / 2
    fig.add_artist(Line2D([0.01, 0.99], [ysep, ysep], transform=tr, color="#DADCE0", lw=0.5))
    xs = COLS[0] + 0.012
    fig.add_artist(Line2D([xs, xs], [-0.45, top + 0.45], transform=tr, color="#DADCE0", lw=0.5))
    ax.axvline(0, color=P["INK2"], lw=0.6, zorder=0)
    ax.axvline(b["bdO"], color=P["PLACEBO"], lw=0.4, ls=(0, (2.0, 1.6)), zorder=0)
    ms = 15
    for k in [k for k in order if k]:
        y, r = ys[k], rows[k]
        ours, ref = k == "ours", k in ("base", "sft", "mdpo")
        ax.plot([r["dO"], r["dE"]], [y, y], color=P["OURS"] if ours else P["ACC_LIGHT"],
                lw=2.2 if ours else 1.4, solid_capstyle="butt", zorder=1)
        hollow = k == "base"
        ax.scatter([r["dO"]], [y], s=ms, marker="o", zorder=3, lw=0.9 if hollow else 0.5,
                   facecolor="white" if hollow else P["PLACEBO"], edgecolor=P["PLACEBO"] if hollow else "white")
        ax.scatter([r["dE"]], [y], s=ms * 1.15, marker="D", zorder=2, lw=0.9 if hollow else 0.5,
                   facecolor="white" if hollow else P["EVENT"], edgecolor=P["EVENT"] if hollow else "white")
        lab, wl = ("base (Qwen2.5-VL-7B)", "") if k == "base" else SRC[k][:2]
        if k in ("dro_nob", "ours"):       # objective written once per group
            lab = ""
        col = P["OURS_TEXT"] if ours else (P["INK2"] if ref else P["INK"])
        if lab:
            fig.text(LAB_R, y, lab, transform=tr, ha="right", va="center", fontsize=FS, color=col)
        if wl:
            fig.text(W_L, y, wl, transform=tr, ha="left", va="center", fontsize=FS,
                     color=P["OURS_TEXT"] if ours else P["INK2"])
        hi_dO = k != "base" and r["dO"] - b["bdO"] > 0.25
        fig.text(COLS[0], y, fmt(r["dO"]), transform=tr, ha="right", va="center", fontsize=FS,
                 color=P["PLACEBO_TEXT"] if hi_dO else P["INK2"])
        if k != "base":
            fig.text(COLS[1], y, fmt(r["g"]), transform=tr, ha="right", va="center", fontsize=FS,
                     color=P["OURS_TEXT"] if r["g"] > RES else P["INK2"])
            fig.text(COLS[2], y, fmt(r["dR"], 1), transform=tr, ha="right", va="center", fontsize=FS,
                     color=P["INK"])
    yh = top + 0.62
    for x, t, ha in ((COLS[0], "own $d_O$", "right"), (COLS[1] - 0.033, "$\\Gamma$", "center"),
                     (COLS[2], "$\\Delta$R@0.5", "right")):
        fig.text(x, yh, t, transform=tr, ha=ha, va="bottom", fontsize=FS, color=P["INK2"])
    fig.text(LAB_R, yh, "objective", transform=tr, ha="right", va="bottom", fontsize=FS, color=P["INK2"])
    fig.text(W_L, yh, "weights", transform=tr, ha="left", va="bottom", fontsize=FS, color=P["INK2"])
    yl = yh + 0.95
    ax.scatter([X0 + 0.08], [yl], s=ms, marker="o", facecolor=P["PLACEBO"], edgecolor="white", lw=0.5,
               clip_on=False)
    ax.text(X0 + 0.22, yl, "placebo drop $d_O$", fontsize=FS, color=P["INK"], va="center", ha="left")
    ax.scatter([2.2], [yl], s=ms * 1.15, marker="D", facecolor=P["EVENT"], edgecolor="white", lw=0.5,
               clip_on=False)
    ax.text(2.34, yl, "evidence drop $d_E$", fontsize=FS, color=P["INK"], va="center", ha="left")
    ax.text(b["bdO"] - 0.13, ys["base"], "base $d_O$", fontsize=FS, color=P["PLACEBO_TEXT"],
            ha="right", va="center")
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xticks([0, 1, 2, 3])
    ax.set_xticklabels(["0", "1", "2", "3"], fontsize=7)
    ax.set_xlabel("drop in log-likelihood of the answer (nats per token)", fontsize=FS, labelpad=2)
    out = C.save(fig, outdir, "fig_objective")
    for k in [k for k in order if k and k != "base"]:
        r = rows[k]
        print(f"{k:9s} dE {r['dE']:.3f} dO {r['dO']:.3f} G {r['g']:.3f} n {r['n']} dR {r['dR']}")
    print("base dE %.3f dO %.3f" % (b["bdE"], b["bdO"]))
    return out


if __name__ == "__main__":
    a = C.args(__doc__).parse_args()
    plot(a.root, a.out)
