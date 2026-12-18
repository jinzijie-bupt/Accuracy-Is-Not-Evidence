"""The likelihood audit (Section 2 of the paper).

For a question that the model answers correctly (IoU >= 0.5 on the clean video, greedy decoding), the annotated
answer is scored teacher-forced in the model's answer format under the clean video, the evidence edit x_E (the
frames inside the annotated interval) and R = 3 placebo edits x_O (as many frames drawn outside it):

    d_E = l(x) - l(x_E),   d_O = l(x) - mean_r l(x_O^r),   psi = d_E - d_O      (l averaged over answer tokens)

and training is compared with the base on the questions both answer correctly, H_cap:

    Gamma = mean_{i in H_cap} (psi_trained_i - psi_base_i),

with a 95% bootstrap interval that resamples videos (B = 2000, seed 0).
"""
from __future__ import annotations

import os
import random

import numpy as np

from .data import VideoConfig, decode_video
from .edits import (AUDIT_EDITS, DONOR_EDITS, audit_edit, audit_rng, draw_placebo, evidence_frames,
                    jitter_window)
from .models import PROMPTS, answer_logprob, answer_text, chat_text, interval_iou, parse_answer, processor_inputs, \
    video_tensor


# ============================================================================ scoring one question
def audit_question(model, proc, item, *, video_dir, all_videos, video_cfg: VideoConfig = None, ops=("mask", "swap"),
                   R=3, thr=0.5, prompt_style="timer1_default", answer_style="timer1", text_first=False,
                   max_new_tokens=128, seed=1000, noise_sigma=40.0, gblur_sigma=3.0, pscram_grid=16, occ_side=0.6,
                   jitter="none", jitter_frac=0.10, rng=None, decode=None):
    """Audit one Charades-STA item {qid, video, gs, ge, caption}. Returns the per-question record.

    ``rng`` = None draws placebo frames and donors per (question, edit, replicate), identical for every model.
    ``decode(path)`` overrides video decoding (default: ``decode_video(path, video_cfg)``)."""
    import torch
    video_cfg = video_cfg or VideoConfig()
    decode = decode or (lambda p: decode_video(p, video_cfg))
    bad = [o for o in ops if o not in AUDIT_EDITS]
    if bad:
        raise ValueError(f"unknown edit(s) {bad}; known = {list(AUDIT_EDITS)}")
    legacy = rng is not None
    rng_mode = "legacy" if legacy else "per_qid_op_r"
    vpath = os.path.join(video_dir, item["video"])
    try:
        frames, times, dur, sfps = decode(vpath)
    except Exception as exc:
        return {"qid": item["qid"], "video": item["video"], "decode_error": f"{type(exc).__name__}: {exc}"}
    T = frames.shape[0]
    _js, _je = jitter_window(item["gs"], item["ge"], dur, jitter, jitter_frac)
    estar = evidence_frames(times, _js, _je)
    rec = {"qid": item["qid"], "video": item["video"], "n_estar": int(len(estar)), "nframes": int(T), "fps": float(sfps),
           "style": prompt_style, "target_mode": "gt", "sentinel": "none", "dilate_k": 0,
           "rng_mode": rng_mode, "jitter": jitter, "jitter_frac": jitter_frac}
    if len(estar) == 0 or len(estar) >= T:
        rec["degenerate"] = 1
        return rec
    prompt_text = PROMPTS[prompt_style].format(item["caption"])
    cache = {}
    text = chat_text(proc, prompt_text, text_first)
    cache["text"] = text
    inputs = processor_inputs(proc, text, video_tensor(frames), sfps)
    cache["plen"] = int(inputs.input_ids.shape[1])
    inputs = inputs.to(model.device)
    with torch.no_grad():
        gen = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True)
    clean_text = proc.batch_decode(gen[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]
    pw = parse_answer(clean_text, dur)
    clean = interval_iou(pw, (item["gs"], item["ge"])) if pw else 0.0
    rec.update({"clean_iou": float(clean), "hit": int(clean >= thr), "clean_parsed": int(pw is not None),
                "pred": pw, "clean_text": clean_text[-120:]})
    if clean < thr:
        return rec
    tgt_txt = answer_text(item["gs"], item["ge"], answer_style)
    rec["gt_target_text"] = tgt_txt

    def score(fr):
        with torch.no_grad():
            s, n = answer_logprob(model, proc, fr, sfps, prompt_text, tgt_txt, model.device, cache, text_first)
        return float(s), int(n)

    lp_c_sum, tgt_len = score(frames)
    rec["lp_clean_sum"] = lp_c_sum; rec["lp_clean_mean"] = lp_c_sum / max(1, tgt_len); rec["tgt_len"] = tgt_len
    nonev = [i for i in range(T) if i not in set(estar.tolist())]
    okw = dict(noise_sigma=noise_sigma, gblur_sigma=gblur_sigma, pscram_grid=pscram_grid, occ_side=occ_side)
    for op in ops:
        dvid = None; donor = None
        if legacy or op in DONOR_EDITS:
            drng = rng if legacy else audit_rng(seed, item["qid"], op, "donor")
            dvid = drng.choice([v for v in all_videos if v != item["video"]])
            dfr, _, _, _ = decode(os.path.join(video_dir, dvid))
            if dfr.shape[1:3] != frames.shape[1:3]:
                import cv2
                dfr = np.stack([cv2.resize(np.ascontiguousarray(f), (frames.shape[2], frames.shape[1])) for f in dfr])
            didx = drng.sample(range(dfr.shape[0]), min(dfr.shape[0], len(estar)))
            donor = dfr[didx]
        lp_e_sum, _ = score(audit_edit(frames, estar, op, donor, **okw))
        rand_sums = []; rand_idx = []
        for r_i in range(R):
            ridx = draw_placebo(nonev, min(len(nonev), len(estar)), seed, item["qid"], op, r_i, rng)
            rand_idx.append([int(x) for x in ridx])
            rs, _ = score(audit_edit(frames, ridx, op, donor, **okw))
            rand_sums.append(rs)
        rec[f"{op}_drop_evid"] = lp_c_sum - lp_e_sum
        rec[f"{op}_drop_rand"] = lp_c_sum - float(np.mean(rand_sums))
        rec[f"{op}_tokmean_drop_evid"] = (lp_c_sum - lp_e_sum) / max(1, tgt_len)
        rec[f"{op}_tokmean_drop_rand"] = (lp_c_sum - float(np.mean(rand_sums))) / max(1, tgt_len)
        rec[f"{op}_rand_sums"] = rand_sums; rec[f"{op}_rand_idx"] = rand_idx; rec[f"{op}_donor"] = dvid
    return rec


def audit_model(model, proc, items, *, video_dir, all_videos, legacy_seed=None, progress=None, **kw):
    """``audit_question`` over a list of items. ``legacy_seed`` reproduces the older single random stream."""
    rng = random.Random(legacy_seed) if legacy_seed is not None else None
    rows = []
    for j, it in enumerate(items):
        rows.append(audit_question(model, proc, it, video_dir=video_dir, all_videos=all_videos, rng=rng, **kw))
        if progress:
            progress(j, rows[-1])
    return rows


# ============================================================================ reading audit outputs
def hit_set(rows, ops):
    """{qid: row} of the answered-correctly questions that carry every requested edit."""
    out = {}
    for r in rows:
        if r.get("hit") == 1 and all(f"{op}_tokmean_drop_evid" in r and f"{op}_tokmean_drop_rand" in r for op in ops):
            out[int(r["qid"])] = r
    return out


def drops(hits, op, qids=None):
    """Mean d_E, d_O and psi (nats per token; *_seqsum in nats summed over the answer)."""
    keys = sorted(hits) if qids is None else [q for q in qids if q in hits]
    if not keys:
        return {"n": 0, "dE": None, "dO": None, "psi": None,
                "dE_seqsum": None, "dO_seqsum": None, "psi_seqsum": None, "tgt_len_mean": None}
    e = np.array([float(hits[q][f"{op}_tokmean_drop_evid"]) for q in keys])
    o = np.array([float(hits[q][f"{op}_tokmean_drop_rand"]) for q in keys])
    es = np.array([float(hits[q][f"{op}_drop_evid"]) for q in keys])
    os_ = np.array([float(hits[q][f"{op}_drop_rand"]) for q in keys])
    tl = np.array([float(hits[q]["tgt_len"]) for q in keys])
    return {"n": len(keys), "dE": float(e.mean()), "dO": float(o.mean()), "psi": float((e - o).mean()),
            "dE_seqsum": float(es.mean()), "dO_seqsum": float(os_.mean()), "psi_seqsum": float((es - os_).mean()),
            "tgt_len_mean": float(tl.mean())}


def video_bootstrap_ci(vals, vids, rng, B):
    """95% percentile interval of the mean, resampling videos. Returns (interval, number of videos)."""
    vals = np.asarray(vals, float)
    uv = sorted(set(vids))
    gi = {v: [i for i, x in enumerate(vids) if x == v] for v in uv}
    bs = []
    for _ in range(B):
        pick = rng.integers(0, len(uv), len(uv))
        idx = np.concatenate([gi[uv[p]] for p in pick])
        bs.append(vals[idx].mean())
    return [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], len(uv)


def gamma(base_rows, trained_rows, ops=("mask", "swap"), B=2000, seed=0, cohort=None):
    """Gamma of a trained model against its base, per edit, on H_cap (or on ``cohort`` intersected with both
    hit sets). One random stream (seed) is shared by the edits in order; the summed-over-tokens side channel uses
    seed + 10000."""
    ops = list(ops)
    hb, ha = hit_set(base_rows, ops), hit_set(trained_rows, ops)
    inter = sorted(set(hb) & set(ha))
    qids = inter if cohort is None else [q for q in cohort if q in hb and q in ha]
    q2v = {int(r["qid"]): r.get("video") for r in trained_rows}
    rng = np.random.default_rng(seed)
    rng_s = np.random.default_rng(seed + 10000)
    out = {}
    for op in ops:
        g = np.array([(float(ha[q][f"{op}_tokmean_drop_evid"]) - float(ha[q][f"{op}_tokmean_drop_rand"]))
                      - (float(hb[q][f"{op}_tokmean_drop_evid"]) - float(hb[q][f"{op}_tokmean_drop_rand"]))
                      for q in qids]) if qids else np.array([])
        gs = np.array([(float(ha[q][f"{op}_drop_evid"]) - float(ha[q][f"{op}_drop_rand"]))
                       - (float(hb[q][f"{op}_drop_evid"]) - float(hb[q][f"{op}_drop_rand"]))
                       for q in qids]) if qids else np.array([])
        vids = [q2v[q] for q in qids]
        if len(g):
            ci, nv = video_bootstrap_ci(g, vids, rng, B)
            ci_s, _ = video_bootstrap_ci(gs, vids, rng_s, B)
            gm, gm_s, pos = float(g.mean()), float(gs.mean()), float((g > 0).mean())
        else:
            ci = ci_s = [None, None]; nv = 0; gm = gm_s = pos = None
        out[op] = {"gamma": gm, "gamma_ci95": ci, "pos_frac": pos, "gamma_seqsum": gm_s, "gamma_seqsum_ci95": ci_s,
                   "n_cohort": len(qids), "n_videos": nv,
                   "base_all_hits": drops(hb, op), "trained_all_hits": drops(ha, op),
                   "base_on_cohort": drops(hb, op, qids), "trained_on_cohort": drops(ha, op, qids)}
    return {"n_hits_base": len(hb), "n_hits_trained": len(ha), "n_H_cap": len(inter), "cohort": qids,
            "clean_R50_base": float(np.mean([r.get("hit", 0) for r in base_rows])),
            "clean_R50_trained": float(np.mean([r.get("hit", 0) for r in trained_rows])),
            "bootstrap": {"B": B, "seed": seed, "cluster": "video"}, "per_op": out}


def model_drops(rows, ops=("mask", "swap")):
    """A single model's d_E, d_O and psi on its own correctly answered questions."""
    h = hit_set(rows, list(ops))
    return {op: drops(h, op) for op in ops}
