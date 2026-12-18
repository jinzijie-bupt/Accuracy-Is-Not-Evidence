"""Figure fig_app_alpha (appendix): Gamma against Delta R@0.5 as the answer-loss weight alpha varies, one panel per base.

Port of the paper's make_fig_app_alpha.py. Every plotted value is read from reproduce/tables/S2_alpha_beta_grid.tex
(tab:s2, rebuilt by reproduce/make_all.py): first 200 Charades-STA test questions, Gamma under mask on the questions
both models localise, 95% intervals; a dagger marks an accuracy difference not paired by question (no interval).
usage: python fig_app_alpha.py [root] [--out DIR]   -> fig_app_alpha.{pdf,png}
"""
import re

import _common as C

RESO = 0.23          # resolution of Gamma under mask (main text, Section 2)
GREYTXT = "#5F6368"
ZERO_V = "#D5D8DC"     # light: Delta R = 0 guide, drawn under labels
NUM = re.compile(r"[-+]?\d+(?:\.\d+)?")


def _blocks():
    """{block name: {row label: cell list}} from the S2 table body."""
    out, cur = {}, None
    for ln in C.table_lines("S2_alpha_beta_grid.tex"):
        m = re.search(r"\\multicolumn\{6\}\{@\{\}l\}\{\\textit\{([^}]*)\}\}", ln)
        if m:
            cur = m.group(1)
            out[cur] = {}
            continue
        if cur and "&" in ln and ln.rstrip().endswith(r"\\"):
            cells = [c.strip() for c in ln.rstrip()[:-2].split("&")]
            out[cur][cells[0]] = cells[1:]
    return out


def nums(cell):
    return [float(x) for x in NUM.findall(cell.replace("$-$", "-"))]


A25, A5, A1, A10 = r"$\alpha{=}0.25$", r"$\alpha{=}0.5$", r"$\alpha{=}1$", r"$\alpha{=}0.1$"
BETA, SFT, BIG = r"$\alpha{=}0.5$, $\beta{=}0.03$", "SFT", r"$\alpha{=}0.5$, 4,800 pairs"
LAYOUT = [  # base, [(alpha label, row)], extras [(kind, label, row)], xlim, xticks
    ("Qwen2.5-VL-7B", [("0.25", A25), ("0.5", A5), ("1", A1)],
     [("beta", "\u03b2=0.03", BETA), ("big", "4,800 pairs", BIG), ("sft", "SFT", SFT)], (-1.5, 14.6), [0, 5, 10]),
    ("TimeZero", [("0.25", A25), ("0.5", A5), ("1", A1)], [("beta", "\u03b2=0.03", BETA)], (-2.6, 2.2), [-2, 0, 2]),
    ("Time-R1", [("0.1", A10), ("0.25", A25), ("0.5", A5), ("1", A1)], [], (-10.5, 7.0), [-8, -4, 0]),
    ("VideoChat-R1", [("0.25", A25), ("0.5", A5), ("1", A1)], [], (-5.0, 2.9), [-4, -2, 0, 2]),
    ("TimeLens-8B", [("0.25", A25), ("0.5", A5), ("1", A1)], [], (14.8, 26.5), [16, 20, 24]),
]
# label offsets (points) for alpha labels: (dx, dy, ha)
OFF = {("Qwen2.5-VL-7B", "0.25"): (-4, 8, "right"), ("Qwen2.5-VL-7B", "0.5"): (12, 0, "left"),
       ("Qwen2.5-VL-7B", "1"): (5, -7, "left"),
       ("TimeZero", "0.25"): (0, 13, "center"), ("TimeZero", "0.5"): (5, 7, "left"), ("TimeZero", "1"): (-5, 0, "right"),
       ("Time-R1", "0.1"): (-5, 2, "right"), ("Time-R1", "0.25"): (5, 0, "left"), ("Time-R1", "0.5"): (5, -7, "left"),
       ("Time-R1", "1"): (5, 0, "left"),
       ("VideoChat-R1", "0.25"): (-0.6, 1.66, "data"), ("VideoChat-R1", "0.5"): (-0.6, 1.43, "data"),
       ("VideoChat-R1", "1"): (-0.6, 1.18, "data"),     # crowded: labels in a column right of the intervals
       ("TimeLens-8B", "0.25"): (5, 7, "left"), ("TimeLens-8B", "0.5"): (-5, -7, "right"), ("TimeLens-8B", "1"): (5, -7, "left")}


def point(B, block, row):
    cells = B[block][row]
    dr, g = nums(cells[0]), nums(cells[1])
    assert len(dr) in (1, 3) and len(g) == 3, (block, row, cells[:2])
    assert ("dagger" in cells[0]) == (len(dr) == 1), (block, row)
    return dict(dr=dr[0], dlo=dr[1] if len(dr) == 3 else None, dhi=dr[2] if len(dr) == 3 else None,
                g=g[0], glo=g[1], ghi=g[2], dagger="dagger" in cells[0])


def data():
    B = _blocks()
    panels = []
    for base, pts, extras, xlim, xt in LAYOUT:
        panels.append((base, [(a, point(B, base, r)) for a, r in pts],
                       [(k, lab, point(B, base, r)) for k, lab, r in extras], xlim, xt))
    # every Gamma row of S2 is plotted (20 rows); the table's sign fraction, n_cap and Gamma-swap columns are not.
    assert sum(len(p[1]) + len(p[2]) for p in panels) == sum(len(v) for v in B.values()) == 20
    return panels


def plot(root, outdir):
    S = C.style()
    plt = C.pyplot()
    PANELS = data()
    P = S.use("B")
    FS = 7.0

    def star(ax, x, y, s=40, hollow=False):
        ax.scatter([x], [y], s=s, marker="*", facecolor="white" if hollow else P["OURS"], edgecolor=P["OURS"],
                   lw=0.7 if hollow else 0.3, zorder=5)

    def ci(ax, p, c):
        ax.plot([p["dr"], p["dr"]], [p["glo"], p["ghi"]], color=c, lw=0.6, zorder=3, solid_capstyle="butt")
        if p["dlo"] is not None:
            ax.plot([p["dlo"], p["dhi"]], [p["g"], p["g"]], color=c, lw=0.6, zorder=3, solid_capstyle="butt")

    W, H = S.FULL_IN, 2.45
    fig = plt.figure(figsize=(W, H))
    L, R, GAP = 0.40, 0.06, 0.16
    widths = [1.2, 0.8, 0.8, 0.8, 0.8]
    scale = (W - L - R - GAP * (len(widths) - 1)) / sum(widths)
    widths = [w * scale for w in widths]
    Y0, AH = 0.42, 1.62
    x = L
    for i, ((base, pts, extras, xlim, xt), w) in enumerate(zip(PANELS, widths)):
        ax = fig.add_axes([x / W, Y0 / H, w / W, AH / H])
        fig.text((x + w / 2) / W, (Y0 + AH + 0.07) / H, base, fontsize=8, color=P["INK"], ha="center", va="bottom")
        ax.axhspan(-RESO, RESO, color=P["BAND"], lw=0, zorder=0)
        ax.axhline(0, color=P["INK2"], lw=0.5, zorder=1)
        if xlim[0] < 0 < xlim[1]:
            ax.axvline(0, color=ZERO_V, lw=0.6, ls=(0, (2, 2)), zorder=1)
        ax.plot([p["dr"] for _, p in pts], [p["g"] for _, p in pts], color=P["OURS"], lw=1.2, zorder=2)
        for a, p in pts:
            ci(ax, p, P["OURS"])
            star(ax, p["dr"], p["g"])
            dx, dy, ha = OFF[(base, a)]
            lab = ("\u03b1=" if a == pts[0][0] else "") + a + ("\u2020" if p["dagger"] else "")
            if ha == "data":
                ax.text(dx, dy, lab, fontsize=FS, ha="left", va="center", color=P["OURS_TEXT"])
            else:
                ax.annotate(lab, (p["dr"], p["g"]), xytext=(dx, dy), textcoords="offset points", fontsize=FS,
                            ha=ha, va="center", color=P["OURS_TEXT"])
        for kind, lab, p in extras:
            if kind == "sft":
                ci(ax, p, GREYTXT)
                ax.scatter([p["dr"]], [p["g"]], s=20, marker="D", facecolor=P["ACC"], edgecolor="white", lw=0.4,
                           zorder=5)
                ax.annotate(lab, (p["dhi"], p["g"]), xytext=(2.5, -1.5), textcoords="offset points", fontsize=FS,
                            ha="left", va="center", color=GREYTXT)
            elif kind == "beta":
                ci(ax, p, P["OURS"])
                star(ax, p["dr"], p["g"], hollow=True)
                bo = (0, -6, "center", "top") if base == "Qwen2.5-VL-7B" else (0, 7, "center", "bottom")
                ax.annotate(lab, (p["dr"], p["g"]), xytext=bo[:2], textcoords="offset points", fontsize=FS,
                            ha=bo[2], va=bo[3], color=P["OURS_TEXT"])
            else:  # 4,800 pairs: same alpha as 0.5, twice the data
                a5 = [q for a, q in pts if a == "0.5"][0]
                ax.plot([a5["dr"], p["dr"]], [a5["g"], p["g"]], color=P["OURS"], lw=0.8, ls=(0, (2.5, 1.5)),
                        dash_capstyle="butt", zorder=2)
                ci(ax, p, P["OURS"])
                star(ax, p["dr"], p["g"], s=70)
                ax.annotate(lab, (p["dr"], p["g"]), xytext=(0, 11), textcoords="offset points", fontsize=FS,
                            ha="center", va="bottom", color=P["OURS_TEXT"])
        ax.set_xlim(*xlim)
        ax.set_xticks(xt)
        ax.set_xticklabels([("+" if v > 0 else ("\u2212" if v < 0 else "")) + f"{abs(v)}" for v in xt], fontsize=FS)
        ax.set_ylim(-0.35, 3.45)
        ax.set_yticks([0, 1, 2, 3])
        if i == 0:
            ax.set_yticklabels(["0", "1", "2", "3"], fontsize=FS)
            ax.set_ylabel("\u0393 (mask), nats per token", fontsize=FS, labelpad=2)
        else:
            ax.set_yticklabels([])
        if base == "Time-R1":
            ax.text(xlim[1] - 0.4, -0.115, "resolution", fontsize=FS, color=GREYTXT, ha="right", va="center")
        x += w + GAP
    fig.text((L + (W - R)) / 2 / W, 0.04 / H, "\u0394R@0.5 against the base, points", fontsize=FS, ha="center",
             va="bottom", color=P["INK"])
    return C.save(fig, outdir, "fig_app_alpha")


if __name__ == "__main__":
    a = C.args(__doc__).parse_args()
    plot(a.root, a.out)
