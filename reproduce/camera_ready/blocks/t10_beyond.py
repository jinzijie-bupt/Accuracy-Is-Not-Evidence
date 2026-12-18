"""Table 10 (tab:beyond, paper/tables/app/beyond.tex): the blocks with no builder in the public repo.

  (a) the Time-R1 / VideoChat-R1 / TimeLens-8B rows (ours at alpha=0.5 on QVHighlights, TimeLens re-annotation) and the
      block heading with their bases. Fields of the released readouts (read_p4nat_selective_v1, pair, read_14Ln_v1):
        R@0.5 = read_selective marginal.R@0.5, abst. = 1 - coverage,
        dR = pair point.delta_marginal, delta_marginal_boot.ci95 (x100),
        Gm, Gs, n_cap = gamma per_op.mask.gamma, per_op.swap.gamma, per_op.mask.n_cohort.
      The other (a) rows are S8_out_of_distribution.tex of the repo; (b) is S14_charades_cd.tex of the repo.
  (c) Charades-CD questions that are also Charades-STA test questions. Port of rebuttal/charades_cd.py: per-question
      R@0.5 of every arm and its base on the cohorts, paired, video-cluster bootstrap B=2000 over one
      np.random.default_rng(0) stream shared by all ten arms in the original order (three splits each, including the
      full 3,720-question split and the B3 arm not printed, so that the stream matches the original run).
  (d) RA-RFT: Gm, Gs from the read_14Ln_v1 readout (600 further questions), forced from the read_forced_v1 readout
      (results.arm_minus_base.drops.mask.O_minus_E.R@0.5), the no-interval shares ported from rebuttal/tneg/tneg_table.py
      (rule: no interval = rejection; paired qids of the clean and foreign-query runs).
  (e) NA-VMR vs UniVTG: port of rebuttal/navmr/navmr_read.py (psi, Gamma, rejection head, DiD of the E-O R@0.5 drop;
      video-cluster bootstrap, B=2000, a fresh default_rng(0) per quantity).
usage: python t10_beyond.py [root]   (root = folder that contains results/; default ../stage)
"""
import json
import os
import sys
from decimal import Decimal, ROUND_HALF_UP

import numpy as np

KEY = "t10_beyond"


# ------------------------------------------------------------------ formatting
def rnd(x, nd):
    q = Decimal(1).scaleb(-nd)
    s = str(Decimal(repr(float(x))).quantize(q, rounding=ROUND_HALF_UP))
    return s


def unsigned(x, nd):
    return rnd(x, nd)


def signed(x, nd):
    s = rnd(x, nd)
    if float(s) == 0.0:   # a value that rounds to zero is printed without a sign (forced: 0.0)
        return s.lstrip("-")
    return s if s.startswith("-") else "+" + s


def ci(lo, hi, nd):
    return f"[{rnd(lo, nd)}, {rnd(hi, nd)}]"


def thousands(n):
    return f"{int(n):,}"


# ------------------------------------------------------------------ io
def J(root, name):
    with open(os.path.join(root, "results", "camera_ready", KEY, name), encoding="utf-8") as f:
        return json.load(f)


# ------------------------------------------------------------------ (a)
A_ROWS = [("Time-R1", "tr1base_tf5", "tr1a05_tf5", "pair_p6n_qvh_tr1base__tr1a05_tf5_node10.json",
           "gamma_qvh_gamma_tr1a05_vs_tr1base_tf5_node10.json"),
          ("VideoChat-R1", "vcbase_tf451fa2", "vca05_tf451fa2", "pair_p6n_qvh_vcbase__vca05_tf451fa2_node10.json",
           "gamma_qvh_gamma_vca05_vs_vcbase_tf451fa2_node10.json"),
          ("TimeLens-8B", "tl8base_tf5", "tl8a05_tf5", "pair_p6n_qvh_tl8base__tl8a05_tf5_node10.json",
           "gamma_qvh_gamma_tl8a05_vs_tl8base_tf5_node10.json")]


def panel_a(root, cells, tex):
    bases = []
    for model, b, a, pf, gf in A_ROWS:
        sb = J(root, f"read_selective_p6n_qvh_{b}_node10.json")
        sa = J(root, f"read_selective_p6n_qvh_{a}_node10.json")
        pr = J(root, pf)
        ga = J(root, gf)
        assert sb["n"] == sa["n"] == pr["n"] == 1541
        assert pr["ref_file"].startswith(f"p6n_qvh_{b}") and pr["arm_file"].startswith(f"p6n_qvh_{a}")
        # the pair readout embeds the same single readouts
        assert pr["arm_single"]["marginal"]["R@0.5"] == sa["marginal"]["R@0.5"]
        assert pr["ref_single"]["marginal"]["R@0.5"] == sb["marginal"]["R@0.5"]
        bases.append((model, sb))
        r50 = unsigned(sa["marginal"]["R@0.5"], 3)
        abst = unsigned(1 - sa["coverage"], 3)
        d = pr["point"]["delta_marginal"] * 100
        lo, hi = (x * 100 for x in pr["delta_marginal_boot"]["ci95"])
        dr = f"{signed(d, 1)} {ci(lo, hi, 1)}"
        gm = signed(ga["per_op"]["mask"]["gamma"], 2)
        gs = signed(ga["per_op"]["swap"]["gamma"], 2)
        assert ga["per_op"]["mask"]["n_cohort"] == ga["per_op"]["swap"]["n_cohort"] == ga["n_cohort"]
        nc = str(int(ga["per_op"]["mask"]["n_cohort"]))
        row = model   # ours at alpha=0.5 on this base
        for col, v in (("R@0.5", r50), ("abst.", abst), ("dR@0.5", dr), ("Gm", gm), ("Gs", gs), ("n_cap", nc)):
            cells.append({"panel": "a", "row": row, "col": col, "value": v})
        tex.append(f"\\rowcolor{{pcrow}}\\quad {model} & {r50} & {abst} & {tex_num(dr)} & \\gout{{{tex_num(gm)}}} & "
                   f"\\gout{{{tex_num(gs)}}} & {nc} \\\\")
    for model, sb in bases:
        cells.append({"panel": "a", "row": "heading: base R@0.5", "col": model, "value": unsigned(sb["marginal"]["R@0.5"], 3)})
        cells.append({"panel": "a", "row": "heading: base abstention ('no abstention')", "col": model,
                      "value": unsigned(1 - sb["coverage"], 3)})
    cells.append({"panel": "a", "row": "heading", "col": "QVHighlights questions", "value": thousands(bases[0][1]["n"])})
    head = ", ".join(unsigned(sb["marginal"]["R@0.5"], 3) for _, sb in bases)
    tex.insert(0, "\\multicolumn{7}{@{}l}{\\textit{Ours at $\\alpha{=}0.5$ on the other bases, whose \\Rfive{} is "
               + head.replace(", " + unsigned(bases[2][1]["marginal"]["R@0.5"], 3), " and " + unsigned(bases[2][1]["marginal"]["R@0.5"], 3))
               + " with no abstention}} \\\\")


# ------------------------------------------------------------------ (c)
CD_ARMS = [("SFT451", "base451", "p4nat_ref_qwensft_tf451fa2_node7_o0n3720.json", "SFT"),
           ("MDPO451", "base451", "p4nat_ref_qwenmdpo_tf451fa2_node7_o0n3720.json", "mDPO-style"),
           ("ours_a05_s0", "base451", "p4nat_ref_qwena05_s0_tf451fa2_node7_o0n3720.json", None),
           ("ours_a05_s2", "base451", "p4nat_B1a_qwen_a05_s2_tf451fa2_node7_o0n3720.json", None),
           ("B3_tsonly", "base451", "p4nat_B3_tsonly_a05_s0_tf451fa2_node7_o0n3720.json", None),   # not printed
           ("A2_iougrpo2fps", "base451", "p4nat_A2_grpo2fps_s0_tf451fa2_node7_o0n3720.json", None),
           ("B5_grpo_placebo", "base451", "p4nat_B5_grpo_placebo_lam001_s0_tf451fa2_node7_o0n3720.json", None),
           ("public_iougrpo16f", "base5", "p4nat_ref_iougrpo16f_tf5_node7_o0n3720.json", None),
           ("B4_sft4800", "base5", "p4nat_B4_sft_l4800_s0_tf5_node7_o0n3720.json", None),
           ("ours_l4800", "base5", "p4nat_ref_l4800_tf5_node7_o0n3720.json", None)]
CD_BASE = {"base451": "p4nat_qwenbase_tf451fa2_node7_o0n3720.json", "base5": "p4nat_qwenbase_tf5_node7_o0n3720.json"}
# printed order, row label (as in beyond.tex), shading
CD_PRINT = [("base451", [("SFT451", "SFT", False), ("MDPO451", "mDPO-style", False),
                         ("A2_iougrpo2fps", "IoU-GRPO, 2 fps", False),
                         ("B5_grpo_placebo", "IoU-GRPO + ours, 2 fps", True),
                         ("ours_a05_s0", "ours, $\\alpha{=}0.5$", True),
                         ("ours_a05_s2", "ours, $\\alpha{=}0.5$, seed 3", True)]),
            ("base5", [("public_iougrpo16f", "IoU-GRPO, 16 frames", False),
                       ("B4_sft4800", "SFT, 4{,}800 pairs", False),
                       ("ours_l4800", "ours, $\\alpha{=}0.5$, 4{,}800 pairs", True)])]


def iou(s, e, S, E):
    i = max(0.0, min(e, E) - max(s, S)); u = max(e, E) - min(s, S)
    return i / u if u > 0 else 0.0


def cd_table(root, name):
    out = {}
    for r in J(root, name):
        pr = r.get("pred"); ok = isinstance(pr, list) and len(pr) == 2 and None not in pr
        out[int(r["qid"])] = (float(ok and iou(float(pr[0]), float(pr[1]), float(r["gsA"]), float(r["geA"])) >= 0.5), r["video"])
    assert len(out) == 3720
    return out


def panel_c(root, cells, tex):
    splits = {"test_ood": J(root, "charades_cd_cohort_test_ood.json"), "test_iid": J(root, "charades_cd_cohort_test_iid.json")}
    bt = {k: cd_table(root, v) for k, v in CD_BASE.items()}
    splits["all_sta_test"] = sorted(bt["base451"])
    rng = np.random.default_rng(0)
    res = {}
    for lab, bk, af, _ in CD_ARMS:
        b, a = bt[bk], cd_table(root, af)
        row = {}
        for sp, qs in splits.items():
            vids = sorted({b[q][1] for q in qs}); byv = {u: [] for u in vids}
            for q in qs:
                byv[b[q][1]].append(a[q][0] - b[q][0])
            sums = np.array([sum(byv[u]) for u in vids]); cnts = np.array([len(byv[u]) for u in vids])
            bs = []
            for _ in range(2000):
                i = rng.integers(0, len(vids), len(vids)); bs.append(sums[i].sum() / cnts[i].sum())
            row[sp] = {"base_R50": float(np.mean([b[q][0] for q in qs])), "delta": float(sums.sum() / cnts.sum()),
                       "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], "n": len(qs),
                       "n_videos": len(vids)}
        res[lab] = row
    n_iid, n_ood = len(splits["test_iid"]), len(splits["test_ood"])
    cells.append({"panel": "c", "row": "heading", "col": "n test-iid", "value": str(n_iid)})
    cells.append({"panel": "c", "row": "heading", "col": "n test-ood", "value": str(n_ood)})
    for bk, rows in CD_PRINT:
        r0 = res[rows[0][0]]
        bi, bo = unsigned(r0["test_iid"]["base_R50"], 3), unsigned(r0["test_ood"]["base_R50"], 3)
        for lab, _, _ in rows:   # every arm of the block has the same base on the same questions
            assert unsigned(res[lab]["test_iid"]["base_R50"], 3) == bi and unsigned(res[lab]["test_ood"]["base_R50"], 3) == bo
        blk = "base A" if bk == "base451" else "base B"
        cells.append({"panel": "c", "row": f"heading {blk}", "col": "base R@0.5 test-iid", "value": bi})
        cells.append({"panel": "c", "row": f"heading {blk}", "col": "base R@0.5 test-ood", "value": bo})
        tex.append(f"\\multicolumn{{4}}{{@{{}}l}}{{\\textit{{Against the base at \\Rfive{{}} {bi} (test-iid) and {bo} (test-ood)}}}} \\\\")
        for lab, name, shade in rows:
            r = res[lab]
            vals = []
            for sp in ("test_iid", "test_ood"):
                d = r[sp]["delta"] * 100; lo, hi = (x * 100 for x in r[sp]["ci95"])
                vals.append(f"{signed(d, 1)} {ci(lo, hi, 1)}")
            ratio = unsigned(r["test_ood"]["delta"] / r["test_iid"]["delta"], 2)
            for col, v in (("dR@0.5 test-iid", vals[0]), ("dR@0.5 test-ood", vals[1]), ("ood / iid", ratio)):
                cells.append({"panel": "c", "row": name, "col": col, "value": v})
            tex.append(("\\rowcolor{pcrow}" if shade else "") + f"\\quad {name} & {tex_num(vals[0])} & {tex_num(vals[1])} & {ratio} \\\\")
    # the (a) heading's Charades-STA base of the second setup (base of the 4,800-pair block, all 3,720 questions)
    cells.append({"panel": "a", "row": "heading", "col": "Charades-STA base R@0.5 of the setup",
                  "value": unsigned(res["ours_l4800"]["all_sta_test"]["base_R50"], 3)})


# ------------------------------------------------------------------ (d)
def tneg_rates(root, arm):
    clean = {r["qid"]: r for r in J(root, f"tneg_{arm}_clean_q0-1394.json")}
    foreign = {r["qid"]: r for r in J(root, f"p4nat_{arm}_foreignq_s0_tf451fa2_o0n1000.json")}
    q = sorted(set(clean) & set(foreign))
    n = len(q)
    crej = sum(float(clean[k]["pred"] is None) for k in q) / n
    frej = sum(float(foreign[k]["pred"] is None) for k in q) / n
    return n, crej, frej


def panel_d(root, cells, tex):
    g = J(root, "A6_14Ln_indep600.json")
    assert g["status"] == "OK" and g["n_rows_base"] == g["n_rows_arm"] == 600
    assert "rarft" in g["inputs"][1]["file"] and "tr1base" in g["inputs"][0]["file"]
    f = J(root, "A3F_rarft_vs_tr1base.json")
    assert "rarft" in f["inputs"]["arm"][0]["file"] and "tr1base" in f["inputs"]["base"][0]["file"]
    m, s = g["per_op"]["mask"], g["per_op"]["swap"]
    assert m["n_cohort"] == s["n_cohort"]
    gm = f"{signed(m['gamma'], 3)} {ci(*m['gamma_ci95'], 3)}"
    gs = f"{signed(s['gamma'], 3)} {ci(*s['gamma_ci95'], 3)}"
    fr = f["results"]["arm_minus_base"]["drops"]["mask"]["O_minus_E"]["R@0.5"]
    forced = f"{signed(fr['est'] * 100, 1)} {ci(fr['ci95'][0] * 100, fr['ci95'][1] * 100, 1)}"
    nb, cb, fb = tneg_rates(root, "tr1base_native")
    na, ca, fa = tneg_rates(root, "rarft_native")
    assert nb == na == f["results"]["n"] == 1000
    own = (unsigned(cb, 3), unsigned(ca, 3)); oth = (unsigned(fb, 3), unsigned(fa, 3))
    for col, v in (("Gm", gm), ("Gs", gs), ("forced", forced), ("no interval, own query, Time-R1", own[0]),
                   ("no interval, own query, RA-RFT", own[1]), ("no interval, other video, Time-R1", oth[0]),
                   ("no interval, other video, RA-RFT", oth[1])):
        cells.append({"panel": "d", "row": "RA-RFT", "col": col, "value": v})
    cells.append({"panel": "d", "row": "heading", "col": "further test questions", "value": str(g["n_rows_base"])})
    cells.append({"panel": "d", "row": "heading", "col": "n_cap", "value": str(int(m["n_cohort"]))})
    cells.append({"panel": "d", "row": "heading", "col": "first test questions", "value": thousands(f["results"]["n"])})
    gmt, gst = gm.split(" ", 1), gs.split(" ", 1)
    tex.append(f"RA-RFT & \\gin{{{tex_num(gmt[0])}}} {tex_num(gmt[1])} & \\gin{{{tex_num(gst[0])}}} {tex_num(gst[1])} & "
               f"{tex_num(forced)} & {own[0]} $\\to$ {own[1]} & {oth[0]} $\\to$ {oth[1]} \\\\")


# ------------------------------------------------------------------ (e)
def panel_e(root, cells, tex):
    prod, meta = {}, {}
    for m in ("base", "na"):
        prod[m] = {r["qid"]: r for r in J(root, f"navmr_{m}_charades_test.json")["rows"]}
        meta[m] = J(root, f"navmr_{m}_charades_test.meta.json")
    import hashlib
    for m in ("base", "na"):   # the product the meta file describes
        p = os.path.join(root, "results", "camera_ready", KEY, f"navmr_{m}_charades_test.json")
        assert hashlib.sha256(open(p, "rb").read()).hexdigest() == meta[m]["product_sha256"]
    R = int(meta["base"]["args"]["R"])
    B = 2000
    qids = [q for q in prod["base"] if q in prod["na"]]
    inc = [q for q in qids if prod["base"][q].get("excluded") is None and "cond" in prod["base"][q]
           and prod["na"][q].get("excluded") is None and "cond" in prod["na"][q]]
    for q in inc:
        a, b = prod["base"][q], prod["na"][q]
        assert a["E"] == b["E"] and a["rand"] == b["rand"] and a["donor"] == b["donor"] and a["donor_idx"] == b["donor_idx"]
    hit = lambda m, q, c: prod[m][q]["cond"][c]["hit5"]
    both = [q for q in inc if hit("base", q, "clean") and hit("na", q, "clean")]

    def boot(vals, vids, seed=0):
        vals = np.asarray(vals, float); vids = np.asarray(vids)
        uv, inv = np.unique(vids, return_inverse=True)
        sums = np.bincount(inv, weights=vals, minlength=len(uv)); cnts = np.bincount(inv, minlength=len(uv)).astype(float)
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, len(uv), size=(B, len(uv)))
        st = sums[idx].sum(1) / cnts[idx].sum(1)
        return float(vals.mean()), [float(np.percentile(st, 2.5)), float(np.percentile(st, 97.5))]

    def psi_q(m, q, op):
        c = prod[m][q]["cond"]; f0 = c["clean"]["fg_gt"]
        return (f0 - c[f"{op}_evid"]["fg_gt"]) - np.mean([f0 - c[f"{op}_rand{r}"]["fg_gt"] for r in range(R)])

    res = {}
    for cname, Q in (("both correct", both), ("all", inc)):
        vids = [prod["base"][q]["vid"] for q in Q]
        for op in ("swap", "mask"):
            pb = np.array([psi_q("base", q, op) for q in Q]); pn = np.array([psi_q("na", q, op) for q in Q])
            G = boot(pn - pb, vids)
            dd = {}
            for m in ("base", "na"):
                he = np.array([hit(m, q, f"{op}_evid") for q in Q], float)
                hr = np.array([np.mean([hit(m, q, f"{op}_rand{r}") for r in range(R)]) for q in Q], float)
                dd[m] = hr - he
            did = boot((dd["na"] - dd["base"]) * 100, vids)
            re_ = np.array([prod["na"][q]["cond"][f"{op}_evid"]["reject"] for q in Q], float)
            rr = np.array([np.mean([prod["na"][q]["cond"][f"{op}_rand{r}"]["reject"] for r in range(R)]) for q in Q], float)
            rej = boot((re_ - rr) * 100, vids)
            res[(cname, op)] = (G, rej, did, len(Q))
    n_both, n_all = len(both), len(inc)
    cells.append({"panel": "e", "row": "heading", "col": "both correct", "value": thousands(n_both)})
    cells.append({"panel": "e", "row": "heading", "col": "all", "value": thousands(n_all)})
    cols = [("swap", "both correct"), ("swap", "all"), ("mask", "both correct"), ("mask", "all")]
    lines = {"Gamma": [], "rejection head": [], "R@0.5 lost change": []}
    for op, cn in cols:
        G, rej, did, _ = res[(cn, op)]
        g = f"{signed(G[0], 2)} {ci(*G[1], 2)}"
        rj = signed(rej[0], 1); dv = signed(did[0], 1)
        for row, v in (("Gamma", g), ("rejection head", rj), ("R@0.5 lost change", dv)):
            cells.append({"panel": "e", "row": row, "col": f"{op}, {cn}", "value": v})
            lines[row].append(tex_num(v))
    tex.append("$\\Gamma$ & " + " & ".join(lines["Gamma"]) + " \\\\")
    tex.append("rejection head, evidence minus placebo & " + " & ".join(lines["rejection head"]) + " \\\\")
    tex.append("\\Rfive{} lost beyond the placebo, change & " + " & ".join(lines["R@0.5 lost change"]) + " \\\\")


# ------------------------------------------------------------------ tex helpers
def tex_num(v):
    """'-4.0 [-6.1, -2.0]' -> '$-$4.0 \\ci{$-$6.1}{$-$2.0}'."""
    if v.startswith("["):
        lo, hi = v.strip("[]").split(", ")
        return f"\\ci{{{tex_num(lo)}}}{{{tex_num(hi)}}}"
    if " [" in v:
        p, rest = v.split(" [", 1)
        lo, hi = rest.rstrip("]").split(", ")
        return f"{tex_num(p)} \\ci{{{tex_num(lo)}}}{{{tex_num(hi)}}}"
    return v.replace("-", "$-$", 1) if v.startswith("-") else v


def build(root):
    cells, tex = [], {"a": [], "c": [], "d": [], "e": []}
    panel_a(root, cells, tex["a"])
    panel_c(root, cells, tex["c"])
    panel_d(root, cells, tex["d"])
    panel_e(root, cells, tex["e"])
    body = []
    for p in "acde":
        body.append(f"% panel ({p})")
        body += tex[p]
    return {"table": "Table 10", "label": "tab:beyond", "cells": cells, "tex": "\n".join(body),
            "covered": {"a, rows of Qwen2.5-VL-7B and TimeZero": "reproduce/tables/S8_out_of_distribution.tex",
                        "b": "reproduce/tables/S14_charades_cd.tex"}}


if __name__ == "__main__":
    root = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "stage")
    out = build(root)
    for c in out["cells"]:
        print(f"({c['panel']}) {c['row']} | {c['col']} | {c['value']}")
    print(out["tex"])
