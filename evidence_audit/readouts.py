"""Readouts on generated answers: accuracy (R@0.5 and mIoU), paired accuracy changes, and the evidence share.

* ``accuracy``: R@0.3/0.5/0.7, mIoU and parse rate of greedy answers; unparsed answers count as IoU 0.
  95% intervals resample videos (B = 2000, seed 0).
* ``paired_accuracy``: change of a trained model against its base on the same questions (B = 4000).
* ``evidence_share``: from regenerated answers with the evidence frames or as many placebo frames masked,
  1 - a_E / a_O per model and the trained-minus-base difference, with paired video bootstrap.
"""
import json

import numpy as np

PAIR_KEYS = ("n_estar", "nframes", "swap_donor", "mask_rand_idx", "swap_rand_idx")
AXES = {"swap": ("swap_evid", "swap_rand"), "mask": ("mask_evid", "mask_rand")}


# ============================================================================ accuracy


def prediction_iou(a, b):
    if not a or not b or len(a) != 2 or len(b) != 2:
        return 0.0
    s1, e1 = float(a[0]), float(a[1]); s2, e2 = float(b[0]), float(b[1])
    if e1 < s1: s1, e1 = e1, s1
    inter = max(0.0, min(e1, e2) - max(s1, s2)); uni = max(e1, e2) - min(s1, s2)
    return inter / uni if uni > 0 else 0.0


def load_accuracy_rows(files):
    rows = {}
    for f in files:
        d = json.load(open(f, encoding="utf-8"))
        rs = d["rows"] if isinstance(d, dict) and "rows" in d else d
        if not isinstance(rs, list) or not rs:
            raise ValueError(f"{f}: no rows")
        for r in rs:
            for k in ("qid", "video", "gsA", "geA"):
                if k not in r or r[k] is None:
                    raise ValueError(f"{f}: row missing {k}: {str(r)[:120]}")
            q = int(r["qid"])
            if q in rows:
                raise ValueError(f"duplicate qid {q} (file {f})")
            rows[q] = r
    qs = sorted(rows)
    if qs != list(range(qs[0], qs[0] + len(qs))):
        missing = sorted(set(range(qs[0], qs[-1] + 1)) - set(qs))
        raise ValueError(f"non-contiguous qid coverage: {len(missing)} missing, first {missing[:5]}")
    return [rows[q] for q in qs]


def accuracy(rows, B=2000, seed=0):
    ious = np.array([prediction_iou(r.get("pred"), (r["gsA"], r["geA"])) for r in rows])
    parsed = np.array([1 if r.get("pred") else 0 for r in rows])
    n = len(rows)
    out = {"n": n, "qid_min": int(rows[0]["qid"]), "qid_max": int(rows[-1]["qid"]), "parse_rate": float(parsed.mean()),
           "R@0.3": float((ious >= 0.3).mean()), "R@0.5": float((ious >= 0.5).mean()), "R@0.7": float((ious >= 0.7).mean()),
           "mIoU": float(ious.mean())}
    vids = sorted({r["video"] for r in rows}); vidx = {v: i for i, v in enumerate(vids)}
    groups = [[] for _ in vids]
    for i, r in enumerate(rows):
        groups[vidx[r["video"]]].append(i)
    rng = np.random.default_rng(seed); r5 = []; mi = []
    G = len(groups)
    for _ in range(B):
        pick = rng.integers(0, G, G); idx = np.concatenate([groups[g] for g in pick])
        r5.append((ious[idx] >= 0.5).mean()); mi.append(ious[idx].mean())
    out["R@0.5_ci95"] = [float(np.percentile(r5, 2.5)), float(np.percentile(r5, 97.5))]
    out["mIoU_ci95"] = [float(np.percentile(mi, 2.5)), float(np.percentile(mi, 97.5))]
    out["n_videos"] = G; out["bootstrap"] = {"B": B, "seed": seed, "cluster": "video"}
    return out


# ============================================================================ paired accuracy


def vecs(rows):
    n = len(rows)
    iou = np.array([prediction_iou(r.get("pred"), (r["gsA"], r["geA"])) for r in rows])
    ans = np.array([1 if r.get("pred") else 0 for r in rows], dtype=bool)
    gl = np.array([float(r["geA"]) - float(r["gsA"]) for r in rows])
    span = np.array([(float(r["pred"][1]) - float(r["pred"][0])) if r.get("pred") else np.nan for r in rows])
    vid = [str(r["video"]) for r in rows]
    return dict(n=n, iou=iou, ans=ans, gl=gl, span=span, vid=vid)


def clusters(vid):
    order = sorted(set(vid))
    idx = {v: i for i, v in enumerate(order)}
    g = [[] for _ in order]
    for i, v in enumerate(vid):
        g[idx[v]].append(i)
    return [np.array(x) for x in g]


def boot_idx(groups, B, seed):
    rng = np.random.default_rng(seed)
    G = len(groups)
    for _ in range(B):
        yield np.concatenate([groups[k] for k in rng.integers(0, G, G)])


def _two_sided_p_null(draws, null=0.0):
    d = np.asarray(draws, dtype=float)
    lo = float((d <= null).mean()); hi = float((d >= null).mean())
    return float(min(1.0, 2.0 * min(lo, hi)))


def paired_accuracy(ref_rows, trained_rows, B=4000, seed=0, n_random=200):
    qr = [int(r["qid"]) for r in ref_rows]; qa = [int(r["qid"]) for r in trained_rows]
    if qr != qa:
        raise SystemExit("pair: qid sets differ (ref n=%d arm n=%d); only same-qid pairs are comparable" % (len(qr), len(qa)))
    R = vecs(ref_rows); A = vecs(trained_rows)
    if R["vid"] != A["vid"]:
        raise SystemExit("pair: video column differs between ref and arm")
    n = R["n"]; ans = A["ans"]; na = int(ans.sum())
    ri, ai = R["iou"], A["iou"]
    rh, ah = ri >= 0.5, ai >= 0.5
    out = {"n": n, "coverage_arm": float(ans.mean()), "coverage_ref": float(R["ans"].mean()), "n_answered_arm": na}
    out["point"] = {
        "ref_marginal_R@0.5": float(rh.mean()), "arm_marginal_R@0.5": float(ah.mean()),
        "delta_marginal": float(ah.mean() - rh.mean()),
        "arm_conditional_R@0.5": float(ah[ans].mean()) if na else None,
        "ref_on_arm_answered_R@0.5": float(rh[ans].mean()) if na else None,
        "ref_on_arm_abstained_R@0.5": float(rh[~ans].mean()) if na < n else None,
        "delta_conditional_paired": float(ah[ans].mean() - rh[ans].mean()) if na else None,
        "delta_arm_conditional_minus_ref_marginal": float(ah[ans].mean() - rh.mean()) if na else None,
        "ref_abstained_minus_answered": float(rh[~ans].mean() - rh[ans].mean()) if (na and na < n) else None,
        "arm_parse_on_ref": None,
    }
    out["point"]["ref_parse_on_arm_abstained"] = float(R["ans"][~ans].mean()) if na < n else None
    g = clusters(R["vid"])
    dm, dc, dsel, cond = [], [], [], []
    for idx in boot_idx(g, B, seed):
        a = idx[ans[idx]]; b = idx[~ans[idx]]
        dm.append(ah[idx].mean() - rh[idx].mean())
        if a.size:
            dc.append(ah[a].mean() - rh[a].mean()); cond.append(ah[a].mean())
        if a.size and b.size:
            dsel.append(rh[b].mean() - rh[a].mean())

    def ci(d, key):
        if not d:
            out[key] = {"reason": "no bootstrap draw with a non-empty subset (absent, not zero)"}
            return
        d = np.asarray(d, float)
        out[key] = {"mean": float(d.mean()), "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
                    "p_two_sided": _two_sided_p_null(d)}
    ci(dm, "delta_marginal_boot"); ci(dc, "delta_conditional_paired_boot"); ci(dsel, "ref_abstained_minus_answered_boot")
    if cond:
        c = np.asarray(cond, float)
        out["arm_conditional_R@0.5_ci95"] = [float(np.percentile(c, 2.5)), float(np.percentile(c, 97.5))]
    # coverage-matched RANDOM abstention control: REF keeps the same coverage but abstains at random
    k = int(round(float(ans.mean()) * n))
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_random):
        sel = rng.choice(n, size=max(k, 1), replace=False)
        draws.append(rh[sel].mean())
    d = np.asarray(draws, float)
    out["random_abstention_control"] = {"draws": n_random, "k": k, "coverage": k / n,
                                        "ref_R@0.5_mean": float(d.mean()),
                                        "ref_R@0.5_ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
                                        "ref_R@0.5_marginal": float(rh.mean())}
    out["n_videos"] = len(g); out["bootstrap"] = {"B": B, "seed": seed, "cluster": "video"}
    return out


# ============================================================================ readouts under evidence and placebo edits


def load_generation_rows(files):
    rows = {}
    for f in files:
        for r in json.load(open(f, encoding="utf-8")):
            q = int(r["qid"])
            if q in rows: raise SystemExit(f"duplicate qid {q} in {f}")
            rows[q] = r
    qq = sorted(rows)
    if qq and qq != list(range(qq[0], qq[-1] + 1)): raise SystemExit("qid gap in concatenated shards")
    return rows


def usable_questions(rows, ops):
    return {q: r for q, r in rows.items() if not r.get("degenerate") and "decode_error" not in r and all(f"{o}_hit" in r for o in ops)}


def _boot_mean(vals, vids, B, seed):
    vals = np.asarray(vals, float); uv = sorted(set(vids)); idx = {v: [i for i, x in enumerate(vids) if x == v] for v in uv}
    if not len(vals): return None, [None, None]
    rng = np.random.default_rng(seed); bs = []
    for _ in range(B):
        pick = rng.integers(0, len(uv), len(uv)); ii = np.concatenate([idx[uv[p]] for p in pick]); bs.append(vals[ii].mean())
    return float(vals.mean()), [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def generation_summary(rows, ops, B, seed):
    U = usable_questions(rows, ops); qq = sorted(U); vids = [U[q]["video"] for q in qq]
    out = {"n_rows": len(rows), "n_usable": len(qq), "n_videos": len(set(vids)), "n_degenerate": sum(1 for r in rows.values() if r.get("degenerate")),
           "n_decode_error": sum(1 for r in rows.values() if "decode_error" in r), "ops": {}}
    for o in ops:
        h = [U[q][f"{o}_hit"] for q in qq]; m, ci = _boot_mean(h, vids, B, seed)
        out["ops"][o] = {"R@0.5": m, "R@0.5_ci": ci, "parse_rate": float(np.mean([U[q][f"{o}_parsed"] for q in qq])) if qq else None,
                         "mIoU": float(np.mean([U[q][f"{o}_iou"] for q in qq])) if qq else None}
        if o != "none" and "none" in ops:
            d = [U[q]["none_hit"] - U[q][f"{o}_hit"] for q in qq]; dm, dci = _boot_mean(d, vids, B, seed)
            out["ops"][o]["drop_vs_none"] = dm; out["ops"][o]["drop_vs_none_ci"] = dci
    if "mask_evid" in ops and "mask_rand" in ops:
        c = [U[q]["mask_rand_hit"] - U[q]["mask_evid_hit"] for q in qq]; cm, cci = _boot_mean(c, vids, B, seed)
        out["mask_contrast"] = cm; out["mask_contrast_ci"] = cci
    if "swap_evid" in ops and "swap_rand" in ops:
        c = [U[q]["swap_rand_hit"] - U[q]["swap_evid_hit"] for q in qq]; cm, cci = _boot_mean(c, vids, B, seed)
        out["swap_contrast"] = cm; out["swap_contrast_ci"] = cci
    return out


def two_sided_p(draws):
    d = np.asarray(draws, dtype=float)
    if not d.size:
        return None
    return float(min(1.0, 2.0 * min((d <= 0).mean(), (d >= 0).mean())))


def ci95(draws):
    d = np.asarray(draws, dtype=float)
    return [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))] if d.size else [None, None]


def boot_means(arrays, vids, B, seed):
    """resample video clusters ONCE and return every array's mean per draw.
    Every estimator below is a function of condition means, so this keeps the pairing exact and is cheap."""
    idx = {}
    for i, v in enumerate(vids):
        idx.setdefault(v, []).append(i)
    groups = [np.array(g, dtype=int) for g in idx.values()]
    keys = list(arrays); A = {k: np.asarray(arrays[k], dtype=float) for k in keys}
    point = {k: (float(A[k].mean()) if A[k].size else None) for k in keys}
    if not groups or B <= 0 or not A[keys[0]].size:
        return point, {k: np.empty(0) for k in keys}, len(groups)
    rng = np.random.default_rng(seed); G = len(groups)
    draws = {k: np.empty(B) for k in keys}
    for b in range(B):
        pick = rng.integers(0, G, G); ii = np.concatenate([groups[p] for p in pick])
        for k in keys:
            draws[k][b] = A[k][ii].mean()
    return point, draws, G


def est(point_val, draw_vec):
    return {"est": (float(point_val) if point_val is not None and np.isfinite(point_val) else None),
            "ci95": ci95(draw_vec), "p_two_sided": two_sided_p(draw_vec)}


def safe_div(a, b):
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.asarray(a, dtype=float) / np.asarray(b, dtype=float)
    return r


def assert_pairing(B, A, qs):
    """the design is matched question by question; refuse to pair if any perturbation differs."""
    bad = []
    for q in qs:
        for k in PAIR_KEYS:
            if k in B[q] or k in A[q]:
                if B[q].get(k, "<absent>") != A[q].get(k, "<absent>"):
                    bad.append((q, k)); break
    return bad


def three_way(rows, qs, op):
    hit = np.array([float(rows[q]["%s_hit" % op]) for q in qs])
    par = np.array([float(rows[q]["%s_parsed" % op]) for q in qs])
    return {"hit": hit, "parsed": par, "parsed_wrong": par * (1.0 - hit), "refused": 1.0 - par}


def block(arrays_point, draws, ops, tag):
    """derive every per-product quantity from the (already paired) condition means."""
    P = lambda k: arrays_point[k]
    D = lambda k: draws[k]
    out = {"conditions": {}}
    for o in ops:
        out["conditions"][o] = {
            "R@0.5": est(P("%s.%s.hit" % (tag, o)), D("%s.%s.hit" % (tag, o))),
            "parse_rate": P("%s.%s.parsed" % (tag, o)),
            "split": {"hit": P("%s.%s.hit" % (tag, o)),
                      "parsed_wrong": P("%s.%s.parsed_wrong" % (tag, o)),
                      "refused": P("%s.%s.refused" % (tag, o))}}
    for ax, (ev, rd) in AXES.items():
        if ev not in ops or rd not in ops:
            out[ax] = {"note": "condition absent (n/a, not 0)"}; continue
        pe, pr = "%s.%s.hit" % (tag, ev), "%s.%s.hit" % (tag, rd)
        a = {"contrast": est(P(pr) - P(pe), D(pr) - D(pe)),
             "normalised_contrast": est(1.0 - P(pe) / P(pr) if P(pr) else None,
                                        1.0 - safe_div(D(pe), D(pr)))}
        if "black" in ops:
            pb = "%s.black.hit" % tag
            a["floor_margin_evid_minus_black"] = est(P(pe) - P(pb), D(pe) - D(pb))
            den = P(pr) - P(pb)
            a["floor_corrected_ratio"] = est((P(pr) - P(pe)) / den if den else None,
                                             safe_div(D(pr) - D(pe), D(pr) - D(pb)))
            a["R_black"] = P(pb)
        out[ax] = a
    if all(o in ops for o in ("mask_evid", "mask_rand", "swap_evid", "swap_rand")):
        me, mr = "%s.mask_evid.hit" % tag, "%s.mask_rand.hit" % tag
        se, sr = "%s.swap_evid.hit" % tag, "%s.swap_rand.hit" % tag
        out["mask_minus_swap"] = est((P(mr) - P(me)) - (P(sr) - P(se)),
                                     (D(mr) - D(me)) - (D(sr) - D(se)))
    return out


def paired_block(P, D, ops):
    out = {}
    for ax, (ev, rd) in AXES.items():
        if ev not in ops or rd not in ops:
            out[ax] = {"note": "condition absent (n/a, not 0)"}; continue
        be, br = "base.%s.hit" % ev, "base.%s.hit" % rd
        ae, ar = "arm.%s.hit" % ev, "arm.%s.hit" % rd
        did_p = (P(ar) - P(ae)) - (P(br) - P(be)); did_d = (D(ar) - D(ae)) - (D(br) - D(be))
        nb = 1.0 - P(be) / P(br) if P(br) else None
        na = 1.0 - P(ae) / P(ar) if P(ar) else None
        out[ax] = {"DiD_contrast_arm_minus_base": est(did_p, did_d),
                   "base_contrast": est(P(br) - P(be), D(br) - D(be)),
                   "arm_contrast": est(P(ar) - P(ae), D(ar) - D(ae)),
                   "normalised_contrast_diff": est((na - nb) if (na is not None and nb is not None) else None,
                                                   safe_div(D(ar) - D(ae), D(ar)) - safe_div(D(br) - D(be), D(br)))}
    if all(o in ops for o in ("mask_evid", "mask_rand", "swap_evid", "swap_rand")):
        f = lambda t, g: (g("%s.mask_rand.hit" % t) - g("%s.mask_evid.hit" % t)) - \
                         (g("%s.swap_rand.hit" % t) - g("%s.swap_evid.hit" % t))
        out["mask_minus_swap_diff"] = est(f("arm", P) - f("base", P), f("arm", D) - f("base", D))
    return out


def collect(base, arm, qs, ops, tag_ops=None):
    arrays = {}
    for tag, rows in (("base", base), ("arm", arm)):
        for o in ops:
            tw = three_way(rows, qs, o)
            for k, v in tw.items():
                arrays["%s.%s.%s" % (tag, o, k)] = v
    return arrays


def evidence_share(base_rows, trained_rows, ops, B, seed):
    qb, qa = set(base_rows), set(trained_rows)
    Ub = usable_questions(base_rows, ops); Ua = usable_questions(trained_rows, ops)
    qs = sorted(set(Ub) & set(Ua))
    info = {"n_base_rows": len(base_rows), "n_arm_rows": len(trained_rows),
            "n_shared_qid": len(qb & qa), "n_usable_base": len(Ub), "n_usable_arm": len(Ua),
            "n_paired": len(qs), "asserted_fields": list(PAIR_KEYS)}
    if not qs:
        return {"pairing": dict(info, note="no paired question (absence recorded, not silently 0)")}
    bad = assert_pairing(Ub, Ua, qs)
    if bad:
        raise SystemExit("PAIRING ASSERTION FAILED on %d question(s); first 5: %s -- refusing to report a "
                         "paired DiD over two different perturbations" % (len(bad), bad[:5]))
    info["pairing_mismatches"] = 0
    vids = [Ub[q]["video"] for q in qs]
    info["n_videos"] = len(set(vids))
    arrays = collect(Ub, Ua, qs, ops)
    pt, dr, G = boot_means(arrays, vids, B, seed)
    P = lambda k: pt[k]; D = lambda k: dr[k]
    out = {"pairing": info,
           "all_questions": {"n": len(qs), "n_videos": G,
                             "base": block(pt, dr, ops, "base"), "arm": block(pt, dr, ops, "arm"),
                             "paired": paired_block(P, D, ops)}}

    # ---- subset where EVERY requested condition parsed in BOTH products (removes the refusal component)
    sub = [q for q in qs if all(Ub[q]["%s_parsed" % o] and Ua[q]["%s_parsed" % o] for o in ops)]
    if sub:
        av = collect(Ub, Ua, sub, ops); vv = [Ub[q]["video"] for q in sub]
        p2, d2, G2 = boot_means(av, vv, B, seed)
        out["all_conditions_parsed_subset"] = {
            "n": len(sub), "n_videos": G2, "n_dropped": len(qs) - len(sub),
            "definition": "every requested condition parsed in BOTH products",
            "base": block(p2, d2, ops, "base"), "arm": block(p2, d2, ops, "arm"),
            "paired": paired_block(lambda k: p2[k], lambda k: d2[k], ops)}
    else:
        out["all_conditions_parsed_subset"] = {"n": 0, "note": "empty subset (recorded as n/a, not 0)"}

    # ---- capability-aligned: questions BOTH products answer correctly on the clean condition
    if "none" in ops:
        cap = [q for q in qs if Ub[q]["none_hit"] and Ua[q]["none_hit"]]
        out["capability_aligned"] = {"n": len(cap),
                                     "definition": "base clean-hit AND arm clean-hit; survival = R(evid) on "
                                                   "that subset; delta = base - arm"}
        if cap:
            cv = [Ub[q]["video"] for q in cap]
            ca = {}
            for ax, (ev, _rd) in AXES.items():
                if ev not in ops:
                    continue
                ca["base.%s" % ev] = np.array([float(Ub[q]["%s_hit" % ev]) for q in cap])
                ca["arm.%s" % ev] = np.array([float(Ua[q]["%s_hit" % ev]) for q in cap])
            if ca:
                p3, d3, G3 = boot_means(ca, cv, B, seed)
                for ax, (ev, _rd) in AXES.items():
                    kb, ka = "base.%s" % ev, "arm.%s" % ev
                    if kb not in p3:
                        out["capability_aligned"][ax] = {"note": "condition absent (n/a, not 0)"}; continue
                    out["capability_aligned"][ax] = {
                        "base_survival": p3[kb], "arm_survival": p3[ka],
                        "delta_base_minus_arm": est(p3[kb] - p3[ka], d3[kb] - d3[ka]), "n_videos": G3}
        else:
            out["capability_aligned"]["note"] = "no question answered correctly by both (n/a, not 0)"
    return out
