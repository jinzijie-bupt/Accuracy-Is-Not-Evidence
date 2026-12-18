"""Figure fig_behaviour (main text): the rise in dependence shows in the answers.

Port of the paper's make_fig_behaviour.py.
  (a) change from the base in the evidence share under the mask: reproduce/tables/S6_behavioural.tex (first 1,000
      test questions; its IoU-GRPO row is the 16-frame model) and the two seeds of the 2 fps IoU-GRPO from Table 9 (d)
      (cr_t9_behaviour_cells.json); decoding forced to an interval (extra R@0.5 lost to the event mask, first 1,000
      questions) from results/camera_ready/fig_behaviour/A3F_{qwena05,qwensft}_vs_qwenbase.json,
      field results.arm_minus_base.drops.mask.O_minus_E.R@0.5 (est, ci95), printed in points;
  (b) partner contrast with the event's own query (x) and the partner's (y): S11_query_specificity.tex;
  (c) correct under the evidence mask, base -> model, pairs with the same accuracy gain: Table 9 (d);
  (d) extra declines on another video's query (points): S4_foreign_query.tex.
Values read from S4/S6/S11 are written here and asserted against the rebuilt table rows, as the original does.
usage: python fig_behaviour.py [root] [--out DIR]   -> fig_behaviour.{pdf,png}
"""
import _common as C

GREYTXT = "#5F6368"
FORCED_DIR = "results/camera_ready/fig_behaviour/"
FORCED_FILES = {"ours": "A3F_qwena05_vs_qwenbase.json", "SFT": "A3F_qwensft_vs_qwenbase.json"}


def forced(root, who):
    d = C.J(root, FORCED_DIR + FORCED_FILES[who])
    assert d["results"]["n"] == 1000
    r = d["results"]["arm_minus_base"]["drops"]["mask"]["O_minus_E"]["R@0.5"]
    pts = [C.rnd(100 * r["est"], 0), C.rnd(100 * r["ci95"][0], 0), C.rnd(100 * r["ci95"][1], 0)]
    return [int(v) for v in pts]


def data(root):
    L = {k: C.table_lines(v) for k, v in (("s6", "S6_behavioural.tex"), ("s11", "S11_query_specificity.tex"),
                                           ("s4", "S4_foreign_query.tex"))}

    def check(tab, row, vals, nd=2, nth=0, signed=False, mathminus=False):
        return C.check_row(L[tab], row, vals, nd=nd, nth=nth, signed=signed, mathminus=mathminus)

    T9 = C.cells("t9_behaviour")

    def grpo_share(seed):
        v = C.num(T9[("d", f"IoU-GRPO, seed {seed}", "dshare mask")])
        lo, hi = C.interval(T9[("d", f"IoU-GRPO, seed {seed}", "dshare mask ci")])
        return v, lo, hi

    sh = [  # label, delta, lo, hi, kind; trained rows of S6 in block order
        ("Qwen2.5-VL-7B, ours", *check("s6", "trained", [15.7, 11.4, 20.3], nd=1, nth=0), "ours"),
        ("TimeZero, ours", *check("s6", "trained", [10.8, 7.5, 14.2], nd=1, nth=5), "ours"),
        ("Time-R1, ours (α=¼)", *check("s6", "trained", [7.7, 4.8, 10.8], nd=1, nth=6), "ours"),
        ("VideoChat-R1, ours", *check("s6", "trained", [29.1, 24.8, 33.7], nd=1, nth=8), "ours"),
        ("mDPO-style", *check("s6", "trained", [1.1, -3.3, 5.7], nd=1, nth=2), "acc"),
        ("IoU-GRPO, 2 fps, seed 1", *grpo_share(1), "acc"),
        ("IoU-GRPO, 2 fps, seed 2", *grpo_share(2), "acc"),
        ("IoU-GRPO, 16 frames", *check("s6", "trained", [-6.1, -11.0, -1.2], nd=1, nth=1), "acc"),
        ("SFT", *check("s6", "trained", [-14.7, -19.8, -9.4], nd=1, nth=3), "acc"),
    ]
    frc = [("Qwen2.5-VL-7B, ours", *forced(root, "ours"), "ours"), ("SFT", *forced(root, "SFT"), "acc")]
    qs = [  # label, x, y, kind (ours / alt = text-first or VideoChat-R1 / acc)
        ("q a.25", *check("s11", r"placebo-controlled $\alpha{=}0.25$ & 51", [1.75, -1.31], mathminus=True), "ours"),
        ("q a.5", *check("s11", r"placebo-controlled $\alpha{=}0.5$ & 46", [1.59, -1.27], mathminus=True), "ours"),
        ("q b", *check("s11", r"placebo-controlled $\alpha{=}0.5$, $\beta{=}0.03$ & 43", [1.34, -1.49], mathminus=True), "ours"),
        ("q a1", *check("s11", r"placebo-controlled $\alpha{=}1$ & 48", [1.00, -1.15], mathminus=True), "ours"),
        ("q a1 s2", *check("s11", r"placebo-controlled $\alpha{=}1$ (second seed)", [1.06, -1.04], mathminus=True), "ours"),
        ("q 2s", *check("s11", r"two-stage, $\alpha{=}0.5$", [2.10, -0.88], mathminus=True), "ours"),
        ("q 2s b", *check("s11", r"two-stage, $\beta{=}0.03$", [2.64, -1.35], mathminus=True), "ours"),
        ("tz a.25", *check("s11", r"placebo-controlled $\alpha{=}0.25$ & 59", [1.88, -1.27], mathminus=True), "ours"),
        ("tz a.5", *check("s11", r"placebo-controlled $\alpha{=}0.5$ & 59", [1.37, -0.77], mathminus=True), "ours"),
        ("tz tf", *check("s11", r"placebo-controlled $\alpha{=}0.5$, text-first & 58", [0.56, 0.03], mathminus=True), "alt"),
        ("tr a.25", *check("s11", r"placebo-controlled $\alpha{=}0.25$ & 56", [1.64, -1.20], mathminus=True), "ours"),
        ("vc a.25", *check("s11", r"placebo-controlled $\alpha{=}0.25$ & 58", [1.62, 0.69], mathminus=True), "alt"),
        ("vc a.5", *check("s11", r"placebo-controlled $\alpha{=}0.5$ & 56", [1.40, 0.67], mathminus=True), "alt"),
        ("vc tf", *check("s11", r"placebo-controlled $\alpha{=}0.5$, text-first & 62", [0.93, 0.35], mathminus=True), "alt"),
        ("margin", *check("s11", "evidence margin only", [0.99, -1.01], mathminus=True), "acc"),
        ("SFT", *check("s11", "SFT &", [-0.11, -0.06], mathminus=True), "acc"),
    ]
    ma = []   # label, dR, base, model, kind, group (Table 9 (d), tab:add-matched-acc)
    for label, row, kind, g in (("IoU-GRPO, seed 1", "IoU-GRPO, seed 1", "acc", 0),
                                ("IoU-GRPO, seed 2", "IoU-GRPO, seed 2", "acc", 0),
                                ("+ ours, seed 1", "IoU-GRPO + ours, seed 1", "ours", 0),
                                ("+ ours, seed 2", "IoU-GRPO + ours, seed 2", "ours", 0),
                                ("SFT, 800 pairs", "SFT, after 800 pairs", "acc", 1),
                                ("ours, 4,800 pairs", "ours, alpha=0.5", "ours", 1)):
        b, m = (float(x) for x in T9[("d", row, "correct under mask")].split("->"))
        ma.append((label, C.num(T9[("d", row, "dR")]), b, m, kind, g))
    dq = [  # family, [(label, value, kind)]
        ("Qwen2.5-VL-7B", [("base", check("s4", "Qwen2.5-VL-7B, base", [11.6], nd=1)[0], "base"),
                           ("SFT", check("s4", "Qwen2.5-VL-7B, SFT", [0.3], nd=1)[0], "acc"),
                           ("α=½", check("s4", r"Qwen2.5-VL-7B, placebo-controlled $\alpha{=}0.5$ &", [15.8], nd=1)[0], "ours")]),
        ("Time-R1", [("base", check("s4", "Time-R1, base", [5.0], nd=1)[0], "base"),
                     ("α=½", check("s4", r"Time-R1, placebo-controlled $\alpha{=}0.5$ &", [38.6], nd=1)[0], "ours"),
                     ("α=1", check("s4", r"Time-R1, placebo-controlled $\alpha{=}1$ &", [66.3], nd=1)[0], "ours")]),
        ("TimeZero", [("base", check("s4", "TimeZero, base", [0.0], nd=1)[0], "base"),
                      ("α=1", check("s4", r"TimeZero, placebo-controlled $\alpha{=}1$ &", [0.0], nd=1)[0], "ours")]),
    ]
    return sh, frc, qs, ma, dq


def plot(root, outdir):
    S = C.style()
    plt = C.pyplot()
    SH, FORCED, QS, MA, DQ = data(root)
    P = S.use("B")
    import matplotlib._mathtext as mt
    mt.SHRINK_FACTOR = 0.8
    FS = 7.0

    def mark(ax, x, y, kind, s=None, alt=False):
        if kind == "ours":
            ax.scatter([x], [y], s=s or 40, marker="*", facecolor="white" if alt else P["OURS"], edgecolor=P["OURS"],
                       lw=0.7 if alt else 0.3, zorder=4)
        elif kind == "base":
            ax.scatter([x], [y], s=s or 20, facecolor="white", edgecolor=P["BASE"], lw=0.9, zorder=3)
        else:
            ax.scatter([x], [y], s=s or 18, marker="D", facecolor=P["ACC"], edgecolor="white", lw=0.4, zorder=3)

    def labf(fig, x, y, letter, title):
        fig.text(x, y, f"({letter}) {title}", fontsize=8, color=P["INK"], ha="left", va="bottom")

    fig = plt.figure(figsize=(S.FULL_IN, 3.6))
    XL, XR, YT, YB = 0.005, 0.52, 0.935, 0.465

    # ---- (a) evidence share + forced decoding ----
    ax = fig.add_axes([0.30, 0.595, 0.185, 0.322])
    labf(fig, XL, YT, "a", "Masking the event costs answers")
    tY = ax.get_yaxis_transform()
    rows = SH + [None] + FORCED
    ys = {}
    y = 0.0
    for r in reversed(rows):
        if r is None:
            y += 0.9
            continue
        ys[id(r)] = y
        y += 1.0
    ax.axvline(0, color=P["INK2"], lw=0.6, zorder=1)
    for r in rows:
        if r is None:
            continue
        name, d, lo, hi, kind = r
        yy = ys[id(r)]
        c = P["OURS"] if kind == "ours" else P["ACC_LIGHT"]
        ax.barh(yy, d, height=0.62, color=c, zorder=2, lw=0)
        ax.plot([lo, hi], [yy, yy], color=P["INK"] if kind == "ours" else GREYTXT, lw=0.7, zorder=3,
                solid_capstyle="butt")
        ax.text(-0.04, yy, name, transform=tY, fontsize=FS, ha="right", va="center",
                color=P["OURS_TEXT"] if kind == "ours" else GREYTXT)
    ax.text(-0.04, ys[id(SH[0])] + 0.95, "Δ evidence share", transform=tY, fontsize=FS, ha="right",
            va="center", color=P["INK"])
    ax.text(-0.04, ys[id(FORCED[0])] + 0.95, "forced: extra R@0.5 lost", transform=tY, fontsize=FS,
            ha="right", va="center", color=P["INK"])
    ax.set_xlim(-21, 35)
    ax.set_ylim(-0.6, y + 0.15)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xticks([-20, 0, 20])
    ax.set_xticklabels(["−20", "0", "+20"], fontsize=FS)
    ax.set_xlabel("points", fontsize=FS, labelpad=1)

    # ---- (b) partner contrast ----
    ax = fig.add_axes([0.60, 0.585, 0.37, 0.31])
    labf(fig, XR, YT, "b", "The dependence follows the query")
    ax.axhline(0, color=P["INK2"], lw=0.6, zorder=1)
    ax.axvline(0, color=P["INK2"], lw=0.6, zorder=1)
    ax.axhspan(-1.95, 0, color=P["OURS_TINT"], zorder=0, lw=0)
    for name, x, yv, kind in QS:
        if kind == "alt":
            mark(ax, x, yv, "ours", alt=True)
        else:
            mark(ax, x, yv, kind)
    q = {name: (x, yv) for name, x, yv, kind in QS}
    ax.text(2.85, -1.9, "moves with the query", fontsize=FS, color=P["OURS_TEXT"], ha="right", va="bottom")
    ax.annotate("TimeZero, query first", q["tz tf"], xytext=(0.06, 1.03), fontsize=FS, color=GREYTXT,
                ha="left", va="center", arrowprops=dict(arrowstyle="-", color=GREYTXT, lw=0.5, shrinkB=3, relpos=(0.5, 0)))
    ax.annotate("VideoChat-R1", q["vc a.25"], xytext=(1.92, 0.36), fontsize=FS, color=GREYTXT, ha="left",
                va="center", arrowprops=dict(arrowstyle="-", color=GREYTXT, lw=0.5, shrinkB=3, relpos=(0, 0.5)))
    ax.annotate("SFT", q["SFT"], xytext=(-0.42, 0.42), fontsize=FS, color=GREYTXT, ha="center",
                va="center", arrowprops=dict(arrowstyle="-", color=GREYTXT, lw=0.5, shrinkB=3, relpos=(0.5, 0)))
    ax.annotate("margin only", q["margin"], xytext=(0.08, -0.5), fontsize=FS, color=GREYTXT, ha="left",
                va="center", arrowprops=dict(arrowstyle="-", color=GREYTXT, lw=0.5, shrinkB=3, relpos=(0.6, 0)))
    ax.set_xlim(-0.7, 2.9)
    ax.set_ylim(-1.95, 1.2)
    ax.set_xticks([0, 1, 2])
    ax.set_yticks([-1, 0, 1])
    ax.set_xticklabels(["0", "1", "2"], fontsize=FS)
    ax.set_yticklabels(["−1", "0", "1"], fontsize=FS)
    ax.set_xlabel("with the event's own query", fontsize=FS, labelpad=1)
    ax.set_ylabel("with the partner's query", fontsize=FS, labelpad=1)

    # ---- (c) matched accuracy ----
    ax = fig.add_axes([0.30, 0.10, 0.185, 0.31])
    labf(fig, XL, YB, "c", "Same accuracy, fewer answers survive")
    tY = ax.get_yaxis_transform()
    yrows = [5.6, 4.6, 3.6, 2.6, 1.0, 0.0]
    for (name, dr, b, m, kind, g), yy in zip(MA, yrows):
        c = P["OURS"] if kind == "ours" else P["ACC"]
        ax.annotate("", xy=(m, yy), xytext=(b, yy),
                    arrowprops=dict(arrowstyle="-|>,head_width=0.18,head_length=0.35", color=c, lw=1.0,
                                    shrinkA=3, shrinkB=0, capstyle="butt"))
        mark(ax, b, yy, "base")
        ax.text(-0.04, yy, name, transform=tY, fontsize=FS, ha="right", va="center",
                color=P["OURS_TEXT"] if kind == "ours" else GREYTXT)
        ax.text(m + (0.012 if m > b else -0.012), yy, f"{m:.2f}", fontsize=FS, ha="left" if m > b else "right",
                va="center", color=P["OURS_TEXT"] if kind == "ours" else GREYTXT)
    for grp, yt in ((0, 6.45), (1, 1.85)):   # group headers: the range of Delta R@0.5 in whole points
        drs = [dr for _, dr, _, _, _, g in MA if g == grp]
        ax.text(-0.04, yt, f"ΔR@0.5 +{C.rnd(min(drs), 0):.0f} to +{C.rnd(max(drs), 0):.0f}", transform=tY, fontsize=FS,
                ha="right", va="center", color=P["INK"])
    ax.set_xlim(0.02, 0.45)
    ax.set_ylim(-0.6, 6.9)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xticks([0.1, 0.2, 0.3, 0.4])
    ax.set_xticklabels(["0.1", "0.2", "0.3", "0.4"], fontsize=FS)
    ax.set_xlabel("correct under the event mask", fontsize=FS, labelpad=1)

    # ---- (d) declining another video's query ----
    ax = fig.add_axes([0.60, 0.15, 0.37, 0.26])
    labf(fig, XR, YB, "d", "Other videos' queries are declined")
    tX = ax.get_xaxis_transform()
    x = 0
    ticks = []
    assert all(v == 0 for _, v, _ in DQ[2][1])  # TimeZero never declines, base or trained: stated as text
    for fam, pts in DQ[:2]:
        xs = []
        for k, v, kind in pts:
            c = {"base": "white", "acc": P["ACC_LIGHT"], "ours": P["OURS"]}[kind]
            ax.bar(x, v, width=0.68, color=c, edgecolor=P["BASE"] if kind == "base" else c,
                   lw=0.8 if kind == "base" else 0, zorder=2)
            ax.text(x, v + 2, f"{v:.0f}" if v >= 1 or v == 0 else f"{v:.1f}", fontsize=FS, ha="center",
                    va="bottom", color=P["OURS_TEXT"] if kind == "ours" else GREYTXT)
            ax.text(x, -0.05, k, transform=tX, fontsize=FS, ha="center", va="top",
                    color=P["OURS_TEXT"] if kind == "ours" else (P["BASE"] if kind == "base" else GREYTXT))
            xs.append(x)
            x += 1.0
        ticks.append((sum(xs) / len(xs), fam))
        x += 0.7
    for tx_, fam in ticks:
        ax.text(tx_, -0.24, fam, transform=tX, fontsize=FS, ha="center", va="top", color=P["INK"])
    ax.text(-0.45, 79, "TimeZero declines no query,\nbefore or after training", fontsize=FS, ha="left", va="top",
            color=GREYTXT, linespacing=1.15)
    ax.set_xlim(-0.55, x - 1.15)
    ax.set_ylim(0, 80)
    ax.set_xticks([])
    ax.set_yticks([0, 20, 40, 60])
    ax.set_yticklabels(["0", "20", "40", "60"], fontsize=FS)
    ax.set_ylabel("more declines, points", fontsize=FS, labelpad=1)
    return C.save(fig, outdir, "fig_behaviour")


if __name__ == "__main__":
    a = C.args(__doc__).parse_args()
    plot(a.root, a.out)
