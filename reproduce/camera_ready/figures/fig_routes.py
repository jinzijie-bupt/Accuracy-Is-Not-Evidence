"""Figure fig_routes (main text): accuracy has routes that bypass the event's frames; Gamma measures dependence on them.

Port of the paper's make_fig_routes.py.
  (a) share of all-black videos a model still answers: reproduce/tables/S3_black_screen.tex (column "ans.");
  (b) R@0.5 under the original Charades-STA labels and the TimeLens re-annotation of the same 870 questions:
      S5_reannotation.tex, upper block;
  (c) Gamma (mask) with the original labels (first 200 test questions; S2_alpha_beta_grid.tex, S15_scale.tex for
      TimeLens-8B against Qwen3-VL-8B) against Gamma with TimeLens labels (S5 lower block);
  (d) Gamma by edited window and by whether the annotation prior answers the question, Qwen2.5-VL-7B at 2 fps,
      600 new questions, mask: Table 4 (a) and (d) of the camera-ready paper, read from
      reproduce/tables/cr_t4_checks_cells.json (make_camera_ready.py).
Values in (a)-(c) are written here and asserted against the rebuilt table rows before plotting, as the original does.
usage: python fig_routes.py [root] [--out DIR]   -> fig_routes.{pdf,png}
"""
import _common as C

STRIP = r"^(\\rowcolor\{pcrow\})?(\\quad)?\s*"
RES = 0.23


def data():
    L = {k: C.table_lines(v) for k, v in (("s3", "S3_black_screen.tex"), ("s5", "S5_reannotation.tex"),
                                           ("s2", "S2_alpha_beta_grid.tex"), ("s15", "S15_scale.tex"))}

    def check(tab, row, vals, nd=3, nth=0, signed=False):
        return C.check_row(L[tab], row, vals, nd=nd, nth=nth, signed=signed, strip=STRIP)

    black = [  # family, [(label, rate, kind)], kind: base / acc / ours
        ("Qwen2.5-VL-7B", [("base", check("s3", "Qwen2.5-VL-7B, base &", [0.116])[0], "base"),
                           ("SFT", check("s3", "Qwen2.5-VL-7B, SFT", [0.784])[0], "acc"),
                           ("IoU-GRPO", check("s3", "Qwen2.5-VL-7B, IoU-GRPO", [0.324])[0], "acc"),
                           ("ours", check("s3", r"Qwen2.5-VL-7B, placebo-controlled $\alpha{=}0.5$ &", [0.000])[0], "ours")]),
        ("TimeZero", [("base", check("s3", "TimeZero, base &", [0.968])[0], "base"),
                      ("ours", check("s3", r"TimeZero, placebo-controlled $\alpha{=}0.5$ &", [0.303])[0], "ours")]),
        ("Time-R1", [("base", check("s3", "Time-R1, base &", [0.796])[0], "base"),
                     ("ours", check("s3", r"Time-R1, placebo-controlled $\alpha{=}0.5$ &", [0.487])[0], "ours")]),
        ("VideoChat-R1", [("base", check("s3", "VideoChat-R1, base &", [1.0], nd=2)[0], "base"),
                          ("ours", check("s3", r"VideoChat-R1, placebo-controlled $\alpha{=}0.5$ &", [1.0], nd=2)[0], "ours")]),
        ("TimeLens-8B", [("base", check("s3", "TimeLens-8B, base & STA", [1.0], nd=2)[0], "base"),
                         ("ours", check("s3", r"TimeLens-8B, placebo-controlled $\alpha{=}0.5$ & STA", [1.0], nd=2)[0], "ours")]),
    ]
    slope = [  # label, sta, tl, kind
        ("Qwen2.5-VL-7B", *check("s5", "Qwen2.5-VL-7B, base", [0.525, 0.369]), "base"),
        ("SFT", *check("s5", "Qwen2.5-VL-7B, SFT", [0.622, 0.331]), "acc"),
        ("TimeZero", *check("s5", "TimeZero, base", [0.713, 0.361]), "acc"),
        ("Time-R1", *check("s5", "Time-R1, base", [0.616, 0.340]), "acc"),
        ("VideoChat-R1", *check("s5", "VideoChat-R1, base", [0.711, 0.378]), "acc"),
        ("Qwen3-VL-8B", *check("s5", "Qwen3-VL-8B, base of TimeLens-8B", [0.631, 0.537]), "base"),
        ("TimeLens-8B", *check("s5", "TimeLens-8B (public checkpoint)", [0.432, 0.624]), "acc"),
    ]
    sc = [  # label, x (orig), y (TL), kind
        ("Qwen2.5-VL-7B", check("s2", r"$\alpha{=}0.5$ &", [1.63], nd=2, nth=0, signed=True)[0],
         check("s5", r"Qwen2.5-VL-7B, placebo-controlled $\alpha{=}0.5$ & +", [1.21], nd=2, signed=True)[0], "ours"),
        ("Qwen, α=1", check("s2", r"$\alpha{=}1$ &", [1.03], nd=2, nth=0, signed=True)[0],
         check("s5", r"Qwen2.5-VL-7B, placebo-controlled $\alpha{=}1$ & +", [0.87], nd=2, signed=True)[0], "ours"),
        ("TimeZero", check("s2", r"$\alpha{=}0.5$ &", [1.40], nd=2, nth=1, signed=True)[0],
         check("s5", r"TimeZero, placebo-controlled $\alpha{=}0.5$ & +", [1.00], nd=2, signed=True)[0], "ours"),
        ("Time-R1, α=¼", check("s2", r"$\alpha{=}0.25$ &", [1.88], nd=2, nth=2, signed=True)[0],
         check("s5", r"Time-R1, placebo-controlled $\alpha{=}0.25$ & +", [1.43], nd=2, signed=True)[0], "ours"),
        ("VideoChat-R1", check("s2", r"$\alpha{=}0.5$ &", [1.43], nd=2, nth=3, signed=True)[0],
         check("s5", r"VideoChat-R1, placebo-controlled $\alpha{=}0.5$ & +", [0.98], nd=2, signed=True)[0], "ours"),
        ("TimeLens-8B", check("s2", r"$\alpha{=}0.5$ &", [1.36], nd=2, nth=4, signed=True)[0],
         check("s5", r"TimeLens-8B, placebo-controlled $\alpha{=}0.5$ & +", [0.95], nd=2, signed=True)[0], "ours"),
        ("SFT", check("s2", "SFT &", [-0.09], nd=2)[0],
         check("s5", "Qwen2.5-VL-7B, SFT & $-$", [-0.03], nd=2)[0], "acc"),
        ("TimeLens-8B\nvs. Qwen3-VL", check("s15", "TimeLens-8B (public) against Qwen3-VL-8B", [-0.16], nd=2)[0],
         check("s5", "TimeLens-8B against Qwen3-VL-8B", [0.01], nd=2, signed=True)[0], "acc"),
    ]
    T4 = C.cells("t4_checks")
    flank = {name: [C.num(T4[("a", f"mask / {row}", w)]) for w in ("before", "event", "after")]
             for name, row in (("ours", "ours, alpha=0.5"), ("SFT", "SFT"))}
    prior = {name: [C.num(T4[("d", f"block1 / {row}", w)]) for w in ("Gm window fails", "Gm window answers")]
             for name, row in (("ours", "ours, alpha=0.5"), ("SFT", "SFT"))}
    return black, slope, sc, flank, prior


def plot(root, outdir):
    S = C.style()
    plt = C.pyplot()
    BLACK, SLOPE, SC, FLANK, PRIOR = data()
    P = S.use("B")
    import matplotlib._mathtext as mt
    mt.SHRINK_FACTOR = 0.8
    FS = 7.0
    col = {"base": P["BASE"], "acc": P["ACC"], "ours": P["OURS"]}
    tcol = {"base": P["BASE"], "acc": "#5F6368", "ours": P["OURS_TEXT"]}

    def lab(ax, letter, title):
        ax.text(-0.02, 1.13, f"({letter})", transform=ax.transAxes, fontsize=8, color=P["INK"], ha="right",
                va="bottom")
        ax.text(0.0, 1.13, title, transform=ax.transAxes, fontsize=8, color=P["INK"], ha="left", va="bottom")

    fig = plt.figure(figsize=(S.FULL_IN, 3.45))

    # ---- (a) black video ----
    ax = fig.add_axes([0.155, 0.6, 0.30, 0.3])
    lab(ax, "a", "Answering an all-black video")
    ys = list(range(len(BLACK)))[::-1]
    for y, (fam, pts) in zip(ys, BLACK):
        d = {k: v for k, v, _ in pts}
        if abs(d["ours"] - d["base"]) > 0.02:
            ax.annotate("", xy=(d["ours"], y), xytext=(d["base"], y),
                        arrowprops=dict(arrowstyle="-|>,head_width=0.18,head_length=0.35", color=P["OURS"], lw=1.0,
                                        shrinkA=3, shrinkB=3, capstyle="butt"))
        for k, v, kind in pts:
            if kind == "base":
                ax.scatter([v], [y], s=20, facecolor="white", edgecolor=P["BASE"], lw=0.9, zorder=3)
            elif kind == "acc":
                ax.scatter([v], [y], s=20, marker="D", facecolor=P["ACC"], edgecolor="white", lw=0.4, zorder=3)
                ax.text(v, y + 0.3, k, fontsize=7, color="#5F6368", ha="center", va="bottom")
            else:
                ax.scatter([v], [y], s=40, marker="*", facecolor=P["OURS"], edgecolor="white", lw=0.3, zorder=4)
        ax.text(-0.04, y, fam, fontsize=FS, ha="right", va="center", color=P["INK"], transform=ax.get_yaxis_transform())
    ax.set_xlim(-0.04, 1.06)
    ax.set_ylim(-0.6, len(BLACK) - 0.3)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xticks([0, 0.5, 1])
    ax.set_xticklabels(["0", "0.5", "1"], fontsize=FS)
    ax.set_xlabel("share of black videos answered", fontsize=FS, labelpad=1.5)
    ax.scatter([0.47], [0.38], s=20, facecolor="white", edgecolor=P["BASE"], lw=0.9, clip_on=False)
    ax.text(0.51, 0.38, "base", fontsize=7, color=P["INK2"], va="center")
    ax.scatter([0.69], [0.38], s=40, marker="*", facecolor=P["OURS"], edgecolor="white", lw=0.3, clip_on=False)
    ax.text(0.73, 0.38, "ours", fontsize=7, color=P["OURS_TEXT"], va="center")
    ax.text(0.97, -0.38, "both 1.00", fontsize=7, color=P["INK2"], ha="right", va="center")

    # ---- (b) slope chart ----
    ax = fig.add_axes([0.60, 0.6, 0.18, 0.3])
    lab(ax, "b", "The two label sets reorder models")
    for name, a, b, kind in SLOPE:
        c = P["INK"] if name == "TimeLens-8B" else (P["BASE"] if kind == "base" else P["ACC_LIGHT"])
        lw = 1.6 if name == "TimeLens-8B" else 1.0
        ax.plot([0, 1], [a, b], color=c, lw=lw, marker="o", ms=2.6, zorder=3 if name == "TimeLens-8B" else 2)
    rl = sorted([(b, n) for n, a, b, k in SLOPE])      # right-side labels with simple de-overlap
    pos, last = [], -9
    for b, n in rl:
        p = max(b, last + 0.036)
        pos.append((p, b, n))
        last = p
    for p, b, n in pos:
        c = P["INK"] if n == "TimeLens-8B" else P["INK2"]
        ax.text(1.07, p, n, fontsize=7, color=c, va="center", ha="left")
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(0.3, 0.76)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["original\nlabels", "TimeLens\nlabels"], fontsize=FS)
    ax.set_yticks([0.3, 0.5, 0.7])
    ax.set_yticklabels(["0.3", "0.5", "0.7"], fontsize=FS)
    ax.set_ylabel("R@0.5 (870 questions)", fontsize=FS, labelpad=1.5)

    # ---- (c) scatter Gamma orig vs TL ----
    ax = fig.add_axes([0.155, 0.12, 0.30, 0.3])
    lab(ax, "c", "Γ beyond the resolution keeps its sign")
    ax.axhspan(-RES, RES, color=P["BAND"], zorder=0, lw=0)
    ax.axvspan(-RES, RES, color=P["BAND"], zorder=0, lw=0)
    offs = {"Qwen2.5-VL-7B": (5, 0, "left"), "Qwen, α=1": (-3, -7, "center", "top"),
            "Time-R1, α=¼": (-5, 0, "right")}
    cluster = ("TimeZero", "VideoChat-R1", "TimeLens-8B")   # three points within 0.07 of each other
    for name, x, y, kind in SC:
        m = "*" if kind == "ours" else "D"
        ax.scatter([x], [y], s=40 if kind == "ours" else 16, marker=m, facecolor=col[kind], edgecolor="white",
                   lw=0.3, zorder=3)
        if name in offs:
            dx, dy, ha, *va = offs[name]
            ax.annotate(name, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=7,
                        color=tcol[kind], ha=ha, va=va[0] if va else "center")
    acc = [(x, y) for n, x, y, k in SC if k == "acc"]
    for x, y in acc:
        ax.annotate("", (x, y), xytext=(0.28, -0.40), arrowprops=dict(arrowstyle="-", color="#5F6368", lw=0.5,
                                                                         shrinkA=0, shrinkB=3))
    ax.text(0.30, -0.40, "SFT; TimeLens-8B vs its base", fontsize=7, color="#5F6368", ha="left", va="center")
    cx = [x for n, x, y, k in SC if n in cluster]
    cy = [y for n, x, y, k in SC if n in cluster]
    ax.annotate("TimeZero,\nVideoChat-R1,\nTimeLens-8B", (max(cx), min(cy)), xytext=(1.55, 0.72), fontsize=7,
                color=P["OURS_TEXT"], ha="left", va="center",
                arrowprops=dict(arrowstyle="-", color=P["OURS"], lw=0.5, shrinkA=1, shrinkB=3))
    ax.set_xlim(-0.4, 2.25)
    ax.set_ylim(-0.6, 1.7)
    ax.set_xticks([0, 1, 2])
    ax.set_yticks([0, 0.5, 1, 1.5])
    ax.set_xticklabels(["0", "1", "2"], fontsize=FS)
    ax.set_yticklabels(["0", "0.5", "1", "1.5"], fontsize=FS)
    ax.set_xlabel("Γ with the original labels", fontsize=FS, labelpad=1.5)
    ax.set_ylabel("Γ with TimeLens labels", fontsize=FS, labelpad=1.5)

    # ---- (d) Gamma by window and by prior ----
    ax = fig.add_axes([0.60, 0.12, 0.36, 0.3])
    lab(ax, "d", "Γ is on the event, not the label prior")
    ax.axhspan(-RES, RES, color=P["BAND"], zorder=0, lw=0)
    xf = [0, 1, 2]
    xp = [3.4, 4.4]
    for name, kind in (("ours", "ours"), ("SFT", "acc")):
        c = col[kind]
        ax.plot(xf, FLANK[name], color=c, lw=1.4 if kind == "ours" else 1.0, marker="*" if kind == "ours" else "D",
                ms=6 if kind == "ours" else 3.5, mec="white", mew=0.3, zorder=3)
        ax.plot(xp, PRIOR[name], color=c, lw=1.4 if kind == "ours" else 1.0, marker="*" if kind == "ours" else "D",
                ms=6 if kind == "ours" else 3.5, mec="white", mew=0.3, zorder=3)
        for x, v in [(xf[1], FLANK[name][1])] + list(zip(xp, PRIOR[name])):   # before/after lie in the band
            dy = (0.25 if x < 2.7 else -0.3) if kind == "ours" else (0.24 if x == 3.4 else -0.27)
            ax.text(x, v + dy, f"{v:+.2f}".replace("-", "−"), fontsize=7, color=tcol[kind], ha="center",
                    va="center")
    ax.axvline(2.7, color="#DADCE0", lw=0.6)
    ax.text(1.0, 2.12, "edited window", fontsize=7, color=P["INK2"], ha="center", va="bottom")
    ax.text(3.9, 2.12, "label prior", fontsize=7, color=P["INK2"], ha="center", va="bottom")
    ax.text(4.62, 1.86, "ours", fontsize=FS, color=P["OURS_TEXT"], ha="left", va="center")
    ax.text(4.6, -0.1, "SFT", fontsize=FS, color="#5F6368", ha="left", va="center")
    ax.set_xticks(xf + xp)
    ax.set_xticklabels(["before", "event", "after", "fails", "answers"], fontsize=FS)
    ax.set_xlim(-0.4, 5.3)
    ax.set_ylim(-0.8, 2.1)
    ax.set_yticks([0, 1, 2])
    ax.set_yticklabels(["0", "1", "2"], fontsize=FS)
    ax.set_ylabel("Γ (nats per token)", fontsize=FS, labelpad=1.5)
    return C.save(fig, outdir, "fig_routes")


if __name__ == "__main__":
    a = C.args(__doc__).parse_args()
    plot(a.root, a.out)
