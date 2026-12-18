"""Figure 2 (fig2_method): the numbers the method figure prints.

The paper composes Figure 2 as an SVG layout (frames of the Figure 1 example video, icons, schematic of the objective);
that layout is not part of this repository. Its only data marks are the trained model's per-token log-likelihoods of
the fixed answer on the Figure 1 question (clean video x, event frames masked x_E, as many frames elsewhere masked
x_O, first placebo-draw mean), d_E and d_O, and psi of the base and of the trained model on that question. This script
recomputes them from the per-question audit records (see fig1_teaser.py for the rule that picks the question):
  results/native_audit_20260917/14Ln_natbase_a05_g1_s0_timer1_default_node4_nat_o0n200R3.json
      lp_clean_mean, mask_tokmean_drop_evid, mask_tokmean_drop_rand.
The constants printed in its loss panel (placebo bound 1.25 d_O^ref + 0.10, IoU-GRPO weight 0.01) are the training
settings in configs/.
usage: python fig2_method.py [root]   -> prints the values
"""
import _common as C
import fig1_teaser as F1


def data(root):
    ex = F1.example(root)
    rec = {r["qid"]: r for r in C.J(root, F1.REC["ours"])}[ex["qid"]]
    clean = rec["lp_clean_mean"]
    return dict(qid=ex["qid"], video=ex["video"], log_p_x=clean,
                log_p_xE=clean - rec["mask_tokmean_drop_evid"], log_p_xO=clean - rec["mask_tokmean_drop_rand"],
                dE=ex["ours"]["dE"], dO=ex["ours"]["dO"], psi_base=ex["base"]["psi"], psi_ours=ex["ours"]["psi"])


def plot(root, outdir=None):
    d = data(root)
    print(f"fig2_method (values only; the layout is not in this repository): qid {d['qid']} {d['video']}")
    print(f"  trained model, log p(y*) per token: x {d['log_p_x']:.3f}, x_E {d['log_p_xE']:.3f}, x_O {d['log_p_xO']:.3f}")
    print(f"  d_E {d['dE']:.2f}, d_O {abs(d['dO']):.2f}; psi base {d['psi_base']:.2f}, trained {d['psi_ours']:.2f}")
    return d


if __name__ == "__main__":
    a = C.args(__doc__).parse_args()
    plot(a.root)
