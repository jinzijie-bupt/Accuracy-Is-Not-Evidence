"""Figure 1 (fig1_teaser): every number it shows, and its two data charts (b) and (c).

Port of the data side of the paper's make_fig1.py (with collect_fig1_families.py and collect_fig1b.py). The paper
composes the full figure as an SVG layout (frames of the example video, icons, schematic panel (d)); that layout is
not part of this repository. This script rebuilds:
  (a) the example question, chosen by a fixed rule from the per-question audit records of the first 200 test
      questions (mask): candidates = both models' intervals have IoU >= 0.5 with the annotation and IoU >= 0.7 with
      each other; x = psi_ours - psi_base (psi = d_E - d_O, token mean); m = median of x over the questions both
      models localise; pick the candidate with the smallest |x - m|, ties to the smaller question index.
      Inputs: results/native_audit_20260917/14Ln_base_timer1_node4_nat_o0n200R3.json and
      14Ln_natbase_a05_g1_s0_timer1_default_node4_nat_o0n200R3.json (Qwen2.5-VL-7B base, ours alpha=0.5 seed 0).
      Printed: query, annotated / predicted intervals, d_E and d_O of base and ours.
  (b) per base family, Gamma (mask, first 200 questions) of accuracy-trained models (reproduce/tables/T1_audit.tex,
      S7_operator_components.tex for TimeLens-8B against Qwen3-VL-8B) and of our objective (T3_families.tex);
  (c) Delta R@0.5 (full test set, paired) and Gamma (mask, 600 independent questions) of IoU-GRPO and IoU-GRPO + ours,
      2 fps matched block: results/camera_ready/t6_matrix/PAIRED_R50.json (delta_pts, ci95_pts) and
      results/camera_ready/t1_main/NA_*_14Ln_indep600.json (per_op.mask.gamma, gamma_ci95).
Charts (b) and (c) are drawn exactly as in the paper (fig1_teaser_b, fig1_teaser_c; point sizes of the composed figure).
usage: python fig1_teaser.py [root] [--out DIR]   -> fig1_teaser_b.{pdf,png}, fig1_teaser_c.{pdf,png}; prints (a)
"""
import re
import statistics

import _common as C

AUD = "results/native_audit_20260917/"
REC = {"base": AUD + "14Ln_base_timer1_node4_nat_o0n200R3.json",
       "ours": AUD + "14Ln_natbase_a05_g1_s0_timer1_default_node4_nat_o0n200R3.json"}
RES_MASK = 0.23   # seed-to-seed resolution of Gamma (mask), paper Section 2
CR = "results/camera_ready/"
PTS = [  # key, label, role, seed, paired key, gamma readout
    ("sft", "SFT", "acc", 0, "sft_vs_base451", CR + "t1_main/A1-02_vs_A1-01.json"),
    ("grpo_s0", "IoU-GRPO", "acc", 0, "A2s0_vs_base451", CR + "t1_main/NA_A2_grpo2fps_s0_14Ln_indep600.json"),
    ("grpo_s1", "IoU-GRPO", "acc", 1, "A2s1_vs_base451", CR + "t1_main/NA_A2_grpo2fps_s1_14Ln_indep600.json"),
    ("ours_s0", "ours", "ours", 0, "ours_s0_vs_base451", CR + "t1_main/A1-04_vs_A1-01.json"),
    ("ours_s2", "ours", "ours", 2, "ours_s2_vs_base451", CR + "t1_main/NA_B1a_qwen_a05_s2_14Ln_indep600.json"),
    ("combo_s0", "IoU-GRPO + ours", "combo", 0, "B5_vs_base451", CR + "t1_main/NA_B5_grpo_placebo_lam001_s0_14Ln_indep600.json"),
    ("combo_s1", "IoU-GRPO + ours", "combo", 1, "B5s1_vs_base451", CR + "t1_main/NA_B5s1_grpo_placebo_lam001_s1_14Ln_indep600.json"),
]
PAIRED = CR + "t6_matrix/PAIRED_R50.json"


# ------------------------------------------------------------------ (a) the example question
def _iou(a, b):
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    union = max(a[1], b[1]) - min(a[0], b[0])
    return inter / union if union > 0 else 0.0


def example(root):
    R = {k: {r["qid"]: r for r in C.J(root, p)} for k, p in REC.items()}
    both = [q for q in R["base"] if q in R["ours"] and R["base"][q].get("hit") == 1 and R["ours"][q].get("hit") == 1]
    psi = {k: {q: R[k][q]["mask_tokmean_drop_evid"] - R[k][q]["mask_tokmean_drop_rand"] for q in both} for k in R}
    x = {q: psi["ours"][q] - psi["base"][q] for q in both}
    m = statistics.median(x.values())

    def gt(r):
        t = r["gt_target_text"].split()
        return [float(t[1]), float(t[3])]
    cand = [q for q in both if _iou(R["base"][q]["pred"], gt(R["base"][q])) >= 0.5
            and _iou(R["ours"][q]["pred"], gt(R["ours"][q])) >= 0.5
            and _iou(R["base"][q]["pred"], R["ours"][q]["pred"]) >= 0.7]
    q = min(cand, key=lambda k: (round(abs(x[k] - m), 12), k))
    b, o = R["base"][q], R["ours"][q]
    return dict(qid=q, video=b["video"], gt=gt(b), pred_base=b["pred"], pred_ours=o["pred"], n_both=len(both),
                n_candidates=len(cand), m=m,
                base=dict(dE=b["mask_tokmean_drop_evid"], dO=b["mask_tokmean_drop_rand"], psi=psi["base"][q]),
                ours=dict(dE=o["mask_tokmean_drop_evid"], dO=o["mask_tokmean_drop_rand"], psi=psi["ours"][q]))


# ------------------------------------------------------------------ (b) families
def _rows(name):
    out = {}
    for ln in C.table_lines(name):
        if "&" in ln and "\\\\" in ln:
            cells = [c.strip() for c in ln.split("\\\\")[0].split("&")]
            out[re.sub(r"\\rowcolor\{[^}]*\}|\\quad", "", cells[0]).strip()] = cells
    return out


def _gamma_cell(c):
    """'\\est{\\textcolor{black!45}{$-$0.09}}{$-$0.15}{$-$0.02}' or '+1.63 \\ci{1.36}{1.89}' -> (g, lo, hi)."""
    vals = re.findall(r"(\$-\$|[-+])?(\d*\.\d+)", c)
    f = [float(v) * (-1 if s in ("$-$", "-") else 1) for s, v in vals]
    return f[0], f[1], f[2]


def families():
    r1, r3 = _rows("T1_audit.tex"), _rows("T3_families.tex")
    acc = {"Qwen2.5-VL-7B": [("SFT", "SFT"), ("mDPO", "mDPO-style"), ("IoU-GRPO", "IoU-GRPO")],
           "VideoChat-R1": [("public", "VideoChat-R1 (public)")],
           "TimeZero": [("public", "TimeZero (public)")],
           "Time-R1": [("public", "Time-R1 (public)")]}
    fam = []
    for base in ["Qwen2.5-VL-7B", "VideoChat-R1", "TimeZero", "Time-R1", "TimeLens-8B"]:
        g, lo, hi = _gamma_cell(r3[base][3])
        entry = {"family": base, "ours": {"gamma": g, "ci": [lo, hi]}, "acc": []}
        for short, key in acc.get(base, []):
            ga, la, ha = _gamma_cell(r1[key][2])
            entry["acc"].append({"label": short, "gamma": ga, "ci": [la, ha]})
        fam.append(entry)
    # TimeLens-8B public checkpoint against Qwen3-VL-8B: S7, column Gamma (mask), first 200
    m = [ln for ln in C.table_lines("S7_operator_components.tex")
         if ln.startswith("public checkpoint against Qwen3-VL-8B")]
    assert len(m) == 1
    ga = float(m[0].split("&")[5].replace("$-$", "-").strip())
    fam[-1]["acc"].append({"label": "public", "gamma": ga, "ci": None})
    return {"sample": "first 200 test questions, mask", "resolution_mask": RES_MASK, "families": fam}


# ------------------------------------------------------------------ (c) matched block
def points(root):
    paired = C.J(root, PAIRED)
    out = {"resolution_mask": RES_MASK, "points": []}
    for key, label, role, seed, pk, gf in PTS:
        m = C.J(root, gf)["per_op"]["mask"]
        out["points"].append({"key": key, "label": label, "role": role, "seed": seed,
                              "dR": paired[pk]["delta_pts"], "dR_ci": paired[pk]["ci95_pts"],
                              "gamma": m["gamma"], "gamma_ci": m["gamma_ci95"]})
    return out


def data(root):
    return example(root), families(), points(root)


# ------------------------------------------------------------------ charts (matplotlib, exact pt sizes)
def chart_families(S, plt, FAM, path, w, h):
    P = S.use("B")
    B = "bold"
    fig = plt.figure(figsize=(w / 72, h / 72))
    ax = fig.add_axes([50 / w, 17 / h, (w - 54) / w, (h - 29) / h])
    fams = FAM["families"]
    res = FAM["resolution_mask"]
    ax.axvspan(-res, res, color=P["BAND"], lw=0, zorder=0)
    ax.axvline(0, color=P["INK2"], lw=0.5, zorder=1)
    names = {"Qwen2.5-VL-7B": "Qwen2.5-VL", "TimeLens-8B": "TimeLens"}
    for i, f in enumerate(fams):
        y = i
        accs = f["acc"]
        g_acc = sum(a["gamma"] for a in accs) / len(accs)
        ax.plot([g_acc, f["ours"]["gamma"]], [y, y], color=P["OURS"], lw=0.9, alpha=0.35, zorder=2,
                solid_capstyle="butt")
        for k, a in enumerate(accs):
            dy = (k - (len(accs) - 1) / 2) * 0.22
            ax.scatter([a["gamma"]], [y + dy], s=11, c=P["ACC"], edgecolors="white", lw=0.3, zorder=4)
        lo, hi = f["ours"]["ci"]
        ax.plot([lo, hi], [y, y], color=P["OURS"], lw=0.8, alpha=0.7, zorder=3, solid_capstyle="butt")
        ax.scatter([f["ours"]["gamma"]], [y], marker="*", s=46, c=P["OURS"], edgecolors="white", lw=0.3, zorder=5)
        ax.text(2.02, y, f"+{f['ours']['gamma']:.2f}", fontsize=S.FS_SMALL, color=P["OURS_TEXT"],
                va="center", ha="left", fontweight=B)
    ax.set_yticks(range(len(fams)))
    ax.set_yticklabels([names.get(f["family"], f["family"]) for f in fams], fontsize=S.FS_SMALL, fontweight=B)
    ax.tick_params(axis="y", length=0, pad=2)
    ax.set_ylim(len(fams) - 0.5, -0.55)
    ax.set_xlim(-0.35, 2.5)
    ax.set_xticks([0, 0.5, 1.0, 1.5])
    ax.set_xticklabels(["0", "0.5", "1.0", "1.5"])
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("change in dependence, \u0393", fontsize=S.FS_SMALL, labelpad=1.5, fontweight=B)
    from matplotlib.lines import Line2D
    ly = 1 - 6 / h
    fig.add_artist(Line2D([50 / w], [ly], marker="o", ms=3.4, color=P["ACC"], mec="white", mew=0.3, ls=""))
    fig.text(55 / w, ly, "accuracy-trained", fontsize=S.FS_SMALL, color=P["INK2"], va="center", fontweight=B)
    fig.add_artist(Line2D([125 / w], [ly], marker="*", ms=6.0, color=P["OURS"], mec="white", mew=0.3, ls=""))
    fig.text(131 / w, ly, "+ ours", fontsize=S.FS_SMALL, color=P["OURS_TEXT"], va="center", fontweight=B)
    for ext in ("pdf", "png"):
        fig.savefig(f"{path}.{ext}", transparent=True)
    plt.close(fig)


def chart_combo(S, plt, PTS_, path, w, h):
    """IoU-GRPO vs IoU-GRPO + our objective (2 fps matched block): bars = mean of two seeds, dots = seeds."""
    P = S.use("B")
    B = "bold"
    pts = {p["key"]: p for p in PTS_["points"]}
    groups = [("grpo", ["grpo_s0", "grpo_s1"], P["ACC"], P["INK2"]),
              ("combo", ["combo_s0", "combo_s1"], P["OURS"], P["OURS_TEXT"])]
    fig = plt.figure(figsize=(w / 72, h / 72))
    specs = [("dR", "\u0394R@0.5", (0, 19.5), [0, 10], "{:.1f}"), ("gamma", "\u0393", (-0.25, 1.25), [0, 1], "{:.2f}")]
    pw = (w - 22) / 2
    for j, (key, lab, ylim, yt, fmt) in enumerate(specs):
        ax = fig.add_axes([(14 + j * (pw + 8)) / w, 25 / h, (pw - 6) / w, (h - 37) / h])
        if key == "gamma":
            ax.axhspan(-PTS_["resolution_mask"], PTS_["resolution_mask"], color=P["BAND"], lw=0, zorder=0)
        for k, (g, keys, col, tcol) in enumerate(groups):
            vals = [pts[q][key] for q in keys]
            m = sum(vals) / len(vals)
            ax.bar([k], [m], width=0.62, color=col, alpha=0.9 if g == "combo" else 0.75, zorder=2)
            ax.scatter([k - 0.1, k + 0.1], vals, s=5, c="white", edgecolors=col, lw=0.6, zorder=3)
            txt = fmt.format(m).replace("-", "\u2212")
            if m > 0.4 * ylim[1]:
                ax.text(k, m - (ylim[1] - ylim[0]) * 0.04, txt, fontsize=S.FS_SMALL, color=P["INK"], ha="center",
                        va="top", fontweight=B, rotation=90, zorder=4)
            else:
                ax.text(k, (ylim[1] - ylim[0]) * 0.20, txt, fontsize=S.FS_SMALL, color=tcol, ha="center",
                        va="bottom", fontweight=B, rotation=90, zorder=4)
        ax.axhline(0, color=P["INK2"], lw=0.5)
        ax.set_xlim(-0.6, 1.6)
        ax.set_ylim(*ylim)
        ax.set_yticks(yt)
        ax.set_xticks([])
        ax.spines["bottom"].set_visible(False)
        ax.tick_params(labelsize=S.FS_SMALL, pad=1.0, length=2)
        ax.set_title(lab, fontsize=S.FS_SMALL, fontweight=B, pad=2)
    fig.text(14 / w, 13 / h, "IoU-GRPO", fontsize=S.FS_SMALL, color=P["INK2"], fontweight=B, va="center")
    fig.text(14 / w, 4.5 / h, "IoU-GRPO + ours", fontsize=S.FS_SMALL, color=P["OURS_TEXT"], fontweight=B, va="center")
    from matplotlib.patches import Rectangle as _R
    fig.add_artist(_R((8 / w, 10.5 / h), 4 / w, 5 / h, color=P["ACC"], alpha=0.75, transform=fig.transFigure))
    fig.add_artist(_R((8 / w, 2.0 / h), 4 / w, 5 / h, color=P["OURS"], transform=fig.transFigure))
    for ext in ("pdf", "png"):
        fig.savefig(f"{path}.{ext}", transparent=True)
    plt.close(fig)


# panel geometry of the composed figure (pt): right column x0 = 234 of 396, (b) 96 pt high, (c) 84 pt wide
W_PT, H_PT, RX0, BH, CW = 396.0, 200.0, 234.0, 96.0, 84.0


def plot(root, outdir):
    import os
    S = C.style()
    plt = C.pyplot()
    EX, FAM, PTS_ = data(root)
    os.makedirs(outdir, exist_ok=True)
    rw = W_PT - RX0
    chart_families(S, plt, FAM, os.path.join(outdir, "fig1_teaser_b"), rw - 6, BH - 7)
    chart_combo(S, plt, PTS_, os.path.join(outdir, "fig1_teaser_c"), CW - 4, H_PT - (BH + 5) - 6)
    print("wrote", os.path.join(outdir, "fig1_teaser_b.{pdf,png}"), os.path.join(outdir, "fig1_teaser_c.{pdf,png}"))
    e = EX
    print(f"(a) qid {e['qid']} {e['video']}: annotated {e['gt'][0]:.1f}-{e['gt'][1]:.1f}s, "
          f"base {e['pred_base'][0]:.1f}-{e['pred_base'][1]:.1f}s, ours {e['pred_ours'][0]:.1f}-{e['pred_ours'][1]:.1f}s")
    for k in ("base", "ours"):
        print(f"    {k}: mask event {e[k]['dE']:.2f}, mask elsewhere {e[k]['dO']:.2f}, psi {e[k]['psi']:.2f}")
    return e


if __name__ == "__main__":
    a = C.args(__doc__).parse_args()
    plot(a.root, a.out)
