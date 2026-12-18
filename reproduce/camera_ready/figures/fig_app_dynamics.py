"""Figure fig_app_dynamics (appendix, training dynamics): Gamma and the model's own placebo drop along one pass.

Port of the paper's make_fig_app_dynamics.py. Qwen2.5-VL-7B; one further run of our objective (alpha=0.5, seed 1)
and two SFT runs (seeds 1, 2); checkpoints every 50 steps (8 pairs per step), each audited against the base on the
first 200 Charades-STA test questions, on the questions both localise; nats per token (token mean).
Inputs: results/judgment_20260925_native/dyn/gamma_14Ln_dyn_<run>_step<k>_<node>_nat_o0n200R3*.json (18 files);
fields per_op.mask.gamma, gamma_ci95, arm_on_cohort.dO, base_on_cohort.dO. The numbers the appendix text quotes
(+1.69 [1.45, 1.92]; SFT between -0.09 and -0.06; d_O below 0.06) are asserted.
usage: python fig_app_dynamics.py [root] [--out DIR]   -> fig_app_dynamics.{pdf,png}
"""
import glob
import json
import os

import _common as C

DYN = "results/judgment_20260925_native/dyn"
RESO = 0.23
GREYTXT = "#5F6368"
STEPS = (50, 100, 150, 200, 250, 300)
RUNS = [("pc_a05_s1", "node2", "ours"), ("sft_s1", "node4", "sft"), ("sft_s2", "node4", "sft")]


def data(root):
    D = {}
    n = 0
    for run, node, kind in RUNS:
        pts = []
        for st in STEPS:
            hits = sorted(glob.glob(os.path.join(root, *DYN.split("/"), f"gamma_14Ln_dyn_{run}_step{st}_{node}_nat_o0n200R3*.json")))
            assert len(hits) == 1, (run, st, hits)
            with open(hits[0], encoding="utf-8") as f:
                m = json.load(f)["per_op"]["mask"]
            n += 1
            pts.append(dict(pairs=8 * st, g=m["gamma"], lo=m["gamma_ci95"][0], hi=m["gamma_ci95"][1],
                            dO=m["arm_on_cohort"]["dO"], dO_base=m["base_on_cohort"]["dO"]))
        D[run] = (kind, pts)
    # the numbers the appendix text quotes and the figure prints
    last = D["pc_a05_s1"][1][-1]
    assert (f"{last['g']:+.2f}", f"{last['lo']:.2f}", f"{last['hi']:.2f}") == ("+1.69", "1.45", "1.92")
    sft = [p["g"] for r in ("sft_s1", "sft_s2") for p in D[r][1]]
    assert f"{min(sft):.2f}" == "-0.09" and f"{max(sft):.2f}" == "-0.06", (min(sft), max(sft))
    assert max(p["dO"] for p in D["pc_a05_s1"][1]) < 0.06
    assert all(abs(p["g"]) < RESO and abs(p["dO"]) < 0.01 for r in ("sft_s1", "sft_s2") for p in D[r][1])
    assert n == 18
    return D


def plot(root, outdir):
    S = C.style()
    plt = C.pyplot()
    D = data(root)
    P = S.use("B")
    FS = 7.0

    def labf(fig, x, y, letter, title):
        fig.text(x, y, f"({letter}) {title}", fontsize=8, color=P["INK"], ha="left", va="bottom")

    W, H = S.FULL_IN, 2.12
    fig = plt.figure(figsize=(W, H))
    axg = fig.add_axes([0.62 / W, 0.36 / H, 2.05 / W, 1.47 / H])
    axo = fig.add_axes([3.33 / W, 0.36 / H, 2.05 / W, 1.47 / H])
    labf(fig, 0.02 / W, 1.95 / H, "a", "Γ keeps rising through the pass")
    labf(fig, 2.78 / W, 1.95 / H, "b", "The model's own placebo drop stays small")
    axg.axhspan(-RESO, RESO, color=P["BAND"], lw=0, zorder=0)
    for ax in (axg, axo):
        ax.axhline(0, color=P["INK2"], lw=0.5, zorder=1)
    for run, (kind, pts) in D.items():
        xs = [p["pairs"] for p in pts]
        if kind == "ours":
            for p in pts:
                axg.plot([p["pairs"]] * 2, [p["lo"], p["hi"]], color=P["OURS"], lw=0.7, zorder=2,
                         solid_capstyle="butt")
            for ax, key in ((axg, "g"), (axo, "dO")):
                ax.plot(xs, [p[key] for p in pts], color=P["OURS"], lw=1.4, zorder=3)
                ax.scatter(xs, [p[key] for p in pts], s=40, marker="*", facecolor=P["OURS"], edgecolor=P["OURS"],
                           lw=0.3, zorder=4)
            for p in pts[1:]:
                axg.text(p["pairs"] - 70, p["g"] + 0.05, f"{p['g']:+.2f}", fontsize=FS, color=P["OURS_TEXT"],
                         ha="right", va="bottom")
        else:
            for p in pts:
                axg.plot([p["pairs"]] * 2, [p["lo"], p["hi"]], color=P["ACC_LIGHT"], lw=0.7, zorder=2,
                         solid_capstyle="butt")
            for ax, key in ((axg, "g"), (axo, "dO")):
                ax.plot(xs, [p[key] for p in pts], color=P["ACC"], lw=1.0, zorder=3)
                ax.scatter(xs, [p[key] for p in pts], s=14, marker="D", facecolor=P["ACC"], edgecolor="white",
                           lw=0.4, zorder=4)
    axg.text(400, 1.75, "ours, α=0.5", fontsize=FS, color=P["OURS_TEXT"], ha="left", va="bottom")
    axg.text(2480, -0.3, "SFT, two seeds", fontsize=FS, color=GREYTXT, ha="right", va="top")
    axg.text(2480, 0.27, "resolution", fontsize=FS, color=GREYTXT, ha="right", va="bottom")
    lastd = D["pc_a05_s1"][1][-1]["dO"]
    axo.text(2400, lastd + 0.008, f"{lastd:.2f}", fontsize=FS, color=P["OURS_TEXT"], ha="center", va="bottom")
    axo.text(1250, 0.03, "ours, α=0.5", fontsize=FS, color=P["OURS_TEXT"], ha="right", va="bottom")
    axo.text(2480, 0.008, "SFT, two seeds", fontsize=FS, color=GREYTXT, ha="right", va="bottom")
    base = [p["dO_base"] for _, pts in D.values() for p in pts]
    bo = sum(base) / len(base)
    axo.axhline(bo, color=P["BASE"], lw=0.8, ls=(0, (3, 2)), zorder=1)
    axo.text(2480, bo - 0.008, "base", fontsize=FS, color=P["BASE"], ha="right", va="top")
    axg.set_ylim(-0.45, 2.05)
    axg.set_yticks([0, 1, 2])
    axg.set_yticklabels(["0", "1", "2"], fontsize=FS)
    axg.set_ylabel("Γ (mask), nats per token", fontsize=FS, labelpad=2)
    axo.set_ylim(-0.11, 0.09)
    axo.set_yticks([-0.1, -0.05, 0, 0.05])
    axo.set_yticklabels(["−0.10", "−0.05", "0", "0.05"], fontsize=FS)
    axo.set_ylabel("own placebo drop, nats per token", fontsize=FS, labelpad=2)
    for ax in (axg, axo):
        ax.set_xlim(250, 2560)
        ax.set_xticks([400, 800, 1200, 1600, 2000, 2400])
        ax.set_xticklabels(["400", "800", "1,200", "1,600", "2,000", "2,400"], fontsize=FS)
        ax.set_xlabel("training pairs seen", fontsize=FS, labelpad=1)
    return C.save(fig, outdir, "fig_app_dynamics")


if __name__ == "__main__":
    a = C.args(__doc__).parse_args()
    plot(a.root, a.out)
