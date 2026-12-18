"""Accuracy and readouts on generated answers.

Evaluations (one greedy answer per question and condition):

    # R@0.5 on the Charades-STA test split (3,720 questions); --video-op black, --query-op foreign for the controls
    python scripts/evaluate.py accuracy --model Qwen/Qwen2.5-VL-7B-Instruct \\
        --adapter jinzijie-bupt/evidence-audit-qwen7b-pc-a05-s0 --subfolder transformers-v5 --out runs/pc_acc.json
    # TimeLens-Bench splits (re-annotated Charades-STA, QVHighlights)
    python scripts/evaluate.py timelens-bench --model ... --anno qvhighlights-timelens.json --video-dir DIR --out ...
    # answers regenerated with the evidence frames or as many placebo frames masked or swapped
    python scripts/evaluate.py generation --model ... --n 1000 \\
        --ops none,mask_evid,mask_rand,swap_evid,swap_rand,black --out runs/pc_gen.json

Readouts (CPU; 95% intervals resample videos):

    python scripts/evaluate.py read-accuracy runs/pc_acc.json
    python scripts/evaluate.py read-paired --base runs/base_acc.json --trained runs/pc_acc.json
    python scripts/evaluate.py read-generation runs/pc_gen.json --ops none,mask_evid,mask_rand
    python scripts/evaluate.py read-evidence-share --base runs/base_gen.json --trained runs/pc_gen.json

Accuracy follows each transformers version's video path: transformers 5 passes the sampled frames with their
metadata, transformers 4.51 the sampling rate. Run every model on the stack its model card names, and compare a
trained model only with a base evaluated on the same stack.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evidence_audit import readouts  # noqa: E402
from evidence_audit.data import (VideoConfig, charades_test_anno, charades_video_dir, decode_video,  # noqa: E402
                                 load_charades_sta, load_charades_sta_accuracy, load_timelens_bench,
                                 video_duration_cv2, video_list)
from evidence_audit.edits import generation_edit, generation_frames, resize_frames  # noqa: E402
from evidence_audit.models import (PROMPTS, chat_text, default_max_new_tokens, interval_iou, load_model,  # noqa: E402
                                   parse_answer, parse_answer_accuracy, parse_answer_generation, processor_inputs,
                                   transformers_major, video_tensor)

GENERATION_OPS = ("none", "mask_evid", "mask_rand", "swap_evid", "swap_rand", "black")
QUERY_OPS = ("none", "foreign")


# ============================================================================ shared
def _partial_path(out):
    return out + ".partial.jsonl"


def load_partial(out):
    """Rows already written by an interrupted run, keyed by qid (a torn last line is dropped)."""
    p = _partial_path(out); done = {}
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                done[int(r["qid"])] = r
    return done


def _model_args(ap):
    ap.add_argument("--model", required=True, help="base model (hub id or folder)")
    ap.add_argument("--adapter", default=None, help="LoRA adapter (hub id or folder)")
    ap.add_argument("--subfolder", default=None, help="adapter subfolder, e.g. transformers-v5")
    ap.add_argument("--no-key-check", action="store_true", help="skip the adapter module-name check")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--device-map", default=None, help="'auto' to split the model over the visible GPUs")
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--prompt-style", choices=sorted(PROMPTS), default="timer1_default")
    ap.add_argument("--fps", type=float, default=2.0)
    ap.add_argument("--total-pixels", type=int, default=3584 * 28 * 28)
    ap.add_argument("--min-pixels", type=int, default=16 * 28 * 28)
    ap.add_argument("--max-frames", type=int, default=768)
    ap.add_argument("--text-first", action="store_true", help="text before the video in the user message")
    ap.add_argument("--out", required=True)


def _load(args, trust_remote_code=False):
    import torch
    if args.device_map:
        dm = args.device_map
    else:
        torch.cuda.set_device(args.gpu)
        dm = {"": args.gpu}
    return load_model(args.model, args.adapter, subfolder=args.subfolder, device_map=dm,
                      check_keys=not args.no_key_check, trust_remote_code=trust_remote_code)


def _video_cfg(args):
    return VideoConfig(fps=args.fps, total_pixels=args.total_pixels, min_pixels=args.min_pixels,
                       max_frames=args.max_frames, image_patch_size=getattr(args, "image_patch_size", 14))


def _generate(model, proc, frames, sfps, prompt_text, text_first, max_new_tokens):
    import torch
    text = chat_text(proc, prompt_text, text_first)
    inputs = processor_inputs(proc, text, video_tensor(frames), sfps).to(model.device)
    with torch.no_grad():
        gen = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True)
    return proc.batch_decode(gen[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]


# ============================================================================ accuracy on Charades-STA
def build_partner_map(items, seed):
    """Mismatched query: each question gets the query of another question whose video differs. Items are ranked
    by qid; the partner of rank k is the first rank (k + off + d) % n, d = 0, 1, ..., on another video, with
    off = 1 + seed % (n - 1). The map depends only on the qids, their videos and the seed."""
    n = len(items)
    if n < 2:
        raise SystemExit("foreign query: need >= 2 questions, got %d" % n)
    order = sorted(range(n), key=lambda i: int(items[i]["qid"]))
    off = 1 + (int(seed) % (n - 1))
    pmap = {}
    for k, i in enumerate(order):
        for d in range(n):
            j = order[(k + off + d) % n]
            if str(items[j]["video"]) != str(items[i]["video"]):
                pmap[int(items[i]["qid"])] = int(items[j]["qid"])
                break
        else:
            raise SystemExit("foreign query: no partner on another video for qid %s" % items[i]["qid"])
    return pmap


def partner_map_sha16(pmap):
    blob = json.dumps({str(k): int(v) for k, v in sorted(pmap.items())}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def pick_query(it, query_op, pmap, by_qid):
    """(query used, partner qid, partner video)."""
    if query_op == "none":
        return it["caption"], None, None
    pj = pmap[int(it["qid"])]
    p = by_qid[pj]
    if str(p["video"]) == str(it["video"]):
        raise SystemExit("foreign query: partner qid %s shares the video of qid %s" % (pj, it["qid"]))
    return p["caption"], int(pj), str(p["video"])


def accuracy_inputs(proc, msgs, text, *, fps, video_op, j=0):
    """Video through qwen_vl_utils.process_vision_info, then the processor call of the installed transformers."""
    import torch
    from qwen_vl_utils import process_vision_info
    try:
        imgs, vids, vkw = process_vision_info(msgs, return_video_kwargs=True)
    except TypeError:
        imgs, vids = process_vision_info(msgs); vkw = {}
    if transformers_major() >= 5:
        if isinstance(vkw.get("fps"), list) and len(vkw["fps"]) == 1:
            vkw["fps"] = vkw["fps"][0]
        fps_v = vkw.get("fps", fps)
        if isinstance(fps_v, list):
            fps_v = fps_v[0]
        if video_op == "black":
            vids = [torch.zeros_like(vids[0])]
        nfr0 = int(vids[0].shape[0])
        meta = [{"fps": float(fps_v), "total_num_frames": nfr0, "duration": nfr0 / float(fps_v),
                 "video_backend": "decord", "frames_indices": list(range(nfr0))}]
        inputs = proc(text=[text], images=imgs, videos=vids, padding=True, return_tensors="pt", video_metadata=meta,
                      do_sample_frames=False)
    else:                       # transformers 4.51: the sampling rate as returned by qwen_vl_utils (a list)
        if video_op == "black":
            vids = [torch.zeros_like(vids[0])]
        inputs = proc(text=[text], images=imgs, videos=vids, padding=True, return_tensors="pt", **vkw)
    if j == 0:
        print("[accuracy] second_per_grid_ts=", inputs.get("second_per_grid_ts"), "video_grid_thw=",
              inputs.get("video_grid_thw"), flush=True)
    return inputs, vids


def run_accuracy(args):
    import torch
    anno = args.anno or charades_test_anno()
    video_dir = args.video_dir or charades_video_dir()
    items = load_charades_sta_accuracy(anno)[args.offset: (args.offset + args.n) if args.n else None]
    by_qid = {int(x["qid"]): x for x in items}
    assert len(by_qid) == len(items), "duplicate qid"
    pmap, pmap_sha = {}, None
    if args.query_op == "foreign":
        pmap = build_partner_map(items, args.query_seed); pmap_sha = partner_map_sha16(pmap)
        print("[accuracy] foreign query: partner map n=%d sha16=%s seed=%d" % (len(pmap), pmap_sha, args.query_seed),
              flush=True)
    proc, model = _load(args, trust_remote_code=True)
    mnt = args.max_new_tokens or default_max_new_tokens(args.prompt_style)
    done = load_partial(args.out); res = []; nparse = 0; t0 = time.time()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    pf = open(_partial_path(args.out), "a", encoding="utf-8")
    for j, it in enumerate(items):
        if int(it["qid"]) in done:
            r = done[int(it["qid"])]; res.append(r); nparse += int(r.get("pred") is not None); continue
        vpath = os.path.join(video_dir, it["video"])
        q, pqid, pvid = pick_query(it, args.query_op, pmap, by_qid)
        _vpart = {"type": "video", "video": vpath, "fps": args.fps, "total_pixels": args.total_pixels,
                  "min_pixels": args.min_pixels, "max_frames": args.max_frames}
        _tpart = {"type": "text", "text": PROMPTS[args.prompt_style].format(q)}
        msgs = [{"role": "user", "content": ([_tpart, _vpart] if args.text_first else [_vpart, _tpart])}]
        text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs, vids = accuracy_inputs(proc, msgs, text, fps=args.fps, video_op=args.video_op, j=j)
        inputs = inputs.to(model.device)
        nfr = int(vids[0].shape[0]) if vids is not None and hasattr(vids[0], "shape") else -1
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=mnt, do_sample=False, use_cache=True)
        ans = proc.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]
        dur = float(it.get("dur") or 0.0)
        if dur <= 0:
            dur = video_duration_cv2(vpath)
        pw = parse_answer_accuracy(ans, dur)
        nparse += int(pw is not None)
        res.append({"set": "orig", "qid": it["qid"], "video": it["video"], "caption": it["caption"], "dur": dur,
                    "pred": pw, "gsA": it["gsA"], "geA": it["geA"], "gsB": it.get("gsB"), "geB": it.get("geB"),
                    "raw": ans[-160:], "style": args.prompt_style, "fps": args.fps, "nframes": nfr,
                    "total_pixels": args.total_pixels, "video_op": args.video_op, "text_first": int(args.text_first),
                    "max_new_tokens": mnt, "query_op": args.query_op, "query_seed": args.query_seed,
                    "partner_qid": pqid, "partner_video": pvid, "orig_query": it["caption"], "used_query": q})
        pf.write(json.dumps(res[-1], ensure_ascii=False) + "\n"); pf.flush()
        if (j + 1) % 50 == 0:
            print(f"  [accuracy] {j + 1}/{len(items)} parse={nparse / (j + 1):.3f} ({time.time() - t0:.0f}s)", flush=True)
    pf.close()
    assert len(res) == len(items) and [r["qid"] for r in res] == [it["qid"] for it in items], "row/qid order mismatch"
    json.dump(res, open(args.out, "w", encoding="utf-8"), ensure_ascii=False)
    meta = {"instrument": "evidence_audit.accuracy", "args": vars(args), "n_rows": len(res),
            "parse_rate": nparse / max(len(res), 1), "partner_map_sha16": pmap_sha,
            "partner_map": {str(k): int(v) for k, v in sorted(pmap.items())} if pmap else None,
            "elapsed_s": round(time.time() - t0, 1)}
    json.dump(meta, open(args.out + ".meta.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(f"[accuracy] done n={len(res)} parse_rate={nparse / max(len(res), 1):.3f} -> {args.out}", flush=True)
    return res


# ============================================================================ TimeLens-Bench
def run_timelens_bench(args):
    import torch
    items_all, n_mismatch = load_timelens_bench(args.anno)
    items = items_all[args.offset: (args.offset + args.n) if args.n else None]
    proc, model = _load(args)
    cfg = _video_cfg(args)
    done = load_partial(args.out)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    pf = open(_partial_path(args.out), "a", encoding="utf-8")
    print(f"[timelens-bench] items_total={len(items_all)} (entries with unequal spans and queries: {n_mismatch}) "
          f"n={len(items)} style={args.prompt_style} video_op={args.video_op}", flush=True)
    res = []; t0 = time.time(); nparse = 0; nhit = 0
    for j, it in enumerate(items):
        if int(it["qid"]) in done:
            r = done[int(it["qid"])]; res.append(r); nparse += int(r.get("pred") is not None); continue
        vpath = os.path.join(args.video_dir, it["video"] + args.ext)
        rec = {"qid": it["qid"], "video": it["video"], "caption": it["caption"], "gsA": it["gs"], "geA": it["ge"],
               "gsB": None, "geB": None, "style": args.prompt_style, "text_first": int(args.text_first),
               "video_op": args.video_op}
        try:
            frames, times, dur, sfps = decode_video(vpath, cfg)
        except Exception as exc:
            rec.update({"decode_error": f"{type(exc).__name__}: {exc}", "pred": None, "dur": it["dur_anno"], "raw": "",
                        "fps": args.fps, "nframes": -1})
            res.append(rec); pf.write(json.dumps(rec, ensure_ascii=False) + "\n"); pf.flush(); continue
        if dur <= 0:
            dur = it["dur_anno"]
        prompt_text = PROMPTS[args.prompt_style].format(it["caption"])
        vid = video_tensor(frames)
        if args.video_op == "black":
            vid = torch.zeros_like(vid)
        text = chat_text(proc, prompt_text, args.text_first)
        inputs = processor_inputs(proc, text, vid, sfps).to(model.device)
        with torch.no_grad():
            gen = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False, use_cache=True)
        ans = proc.batch_decode(gen[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]
        pw = parse_answer(ans, dur)
        nparse += int(pw is not None)
        iou = interval_iou(pw, (it["gs"], it["ge"])) if pw is not None else 0.0
        nhit += int(iou >= 0.5)
        rec.update({"dur": float(dur), "pred": list(pw) if pw else None, "iou": float(iou), "raw": ans[-160:],
                    "fps": float(sfps), "nframes": int(frames.shape[0])})
        res.append(rec); pf.write(json.dumps(rec, ensure_ascii=False) + "\n"); pf.flush()
        if (j + 1) % 50 == 0:
            print(f"  [timelens-bench] {j + 1}/{len(items)} parse={nparse / (j + 1):.3f} R@0.5={nhit / (j + 1):.3f}",
                  flush=True)
    pf.close()
    assert len(res) == len(items) and [r["qid"] for r in res] == [it["qid"] for it in items], "row/qid order mismatch"
    json.dump(res, open(args.out, "w", encoding="utf-8"), ensure_ascii=False)
    meta = {"instrument": "evidence_audit.timelens_bench", "args": vars(args), "n_rows": len(res),
            "items_total": len(items_all), "len_mismatch_entries": n_mismatch, "elapsed_s": round(time.time() - t0, 1)}
    json.dump(meta, open(args.out + ".meta.json", "w", encoding="utf-8"), indent=1)
    print(f"[timelens-bench] done n={len(res)} R@0.5={nhit / max(1, len(res)):.3f} -> {args.out}", flush=True)
    return res


# ============================================================================ regenerated answers under edits
def run_generation(args):
    ops = [o for o in args.ops.split(",") if o]
    for o in ops:
        if o not in GENERATION_OPS:
            raise SystemExit("unknown op %r; choose from %s" % (o, list(GENERATION_OPS)))
    if len(set(ops)) != len(ops):
        raise SystemExit("duplicate op in %s" % ops)
    anno = args.anno or charades_test_anno()
    video_dir = args.video_dir or charades_video_dir()
    items = load_charades_sta(anno, args.n, args.offset)
    all_videos = video_list(load_charades_sta(anno))
    proc, model = _load(args)
    cfg = _video_cfg(args)
    done = load_partial(args.out)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    pf = open(_partial_path(args.out), "a", encoding="utf-8")
    print(f"[generation] n={len(items)} ops={ops} style={args.prompt_style}", flush=True)
    res = []; t0 = time.time(); nh = {c: 0 for c in ops}
    for j, it in enumerate(items):
        if int(it["qid"]) in done:
            r = done[int(it["qid"])]
            want = [] if "decode_error" in r else [c for c in ops if not (r.get("degenerate") and c not in ("none", "black"))]
            if not [c for c in want if f"{c}_hit" not in r]:
                res.append(r)
                for c in ops:
                    nh[c] += int(r.get(f"{c}_hit", 0) or 0)
                continue
        rec = {"qid": it["qid"], "video": it["video"], "caption": it["caption"], "gsA": it["gs"], "geA": it["ge"],
               "style": args.prompt_style, "prompt_style": args.prompt_style, "text_first": bool(args.text_first),
               "adapter": args.adapter, "seed": int(args.seed), "ops": ",".join(ops), "swap_frac": [],
               "image_patch_size": int(args.image_patch_size)}
        try:
            frames, times, dur, sfps = decode_video(os.path.join(video_dir, it["video"]), cfg)
        except Exception as exc:
            rec["decode_error"] = f"{type(exc).__name__}: {exc}"
            res.append(rec); pf.write(json.dumps(rec, ensure_ascii=False) + "\n"); pf.flush(); continue
        T = int(frames.shape[0])
        estar = np.asarray([i for i, t in enumerate(times) if it["gs"] - 1e-6 <= t <= it["ge"] + 1e-6], dtype=int)
        nonev = [i for i in range(T) if i not in set(estar.tolist())]
        degenerate = int(len(estar) == 0 or len(estar) >= T)
        rec.update({"dur": float(dur), "n_estar": int(len(estar)), "nframes": T, "fps": float(sfps), "degenerate": degenerate})
        prompt_text = PROMPTS[args.prompt_style].format(it["caption"])
        rng = random.Random(args.seed + int(it["qid"]))       # per question: identical across shards and models
        donor = None
        for op in ops:
            if degenerate and op not in ("none", "black"):
                continue
            if op == "none":
                fr = frames
            elif op == "black":
                fr = np.zeros_like(frames)
            else:
                kind = op.split("_")[0]
                idx = generation_frames(op, estar, nonev, rng)
                if kind == "swap":
                    if donor is None:
                        dvid = rng.choice([v for v in all_videos if v != it["video"]])
                        dfr, _, _, _ = decode_video(os.path.join(video_dir, dvid), cfg)
                        dfr = resize_frames(dfr, frames)
                        didx = rng.sample(range(dfr.shape[0]), min(dfr.shape[0], len(estar)))
                        donor = dfr[didx]; rec["swap_donor"] = dvid
                    fr = generation_edit(frames, idx, "swap", donor)
                else:
                    fr = generation_edit(frames, idx, "mask")
                rec[f"{op}_idx"] = idx
            txt = _generate(model, proc, fr, sfps, prompt_text, args.text_first, args.max_new_tokens)
            pw = parse_answer_generation(txt, dur)
            iou = interval_iou(pw, (it["gs"], it["ge"])) if pw else 0.0
            rec[f"{op}_pred"] = pw; rec[f"{op}_parsed"] = int(pw is not None); rec[f"{op}_iou"] = float(iou)
            rec[f"{op}_hit"] = int(iou >= args.thr); rec[f"{op}_raw"] = txt[-120:]
            nh[op] += rec[f"{op}_hit"]
        res.append(rec); pf.write(json.dumps(rec, ensure_ascii=False) + "\n"); pf.flush()
        if (j + 1) % 25 == 0:
            print(f"  [generation] {j + 1}/{len(items)} hits={nh} ({time.time() - t0:.0f}s)", flush=True)
    pf.close()
    assert len(res) == len(items) and [r["qid"] for r in res] == [it["qid"] for it in items], "row/qid order mismatch"
    json.dump(res, open(args.out, "w", encoding="utf-8"), ensure_ascii=False)
    meta = {"instrument": "evidence_audit.generation", "args": vars(args), "n_rows": len(res), "hits": nh,
            "elapsed_s": round(time.time() - t0, 1)}
    json.dump(meta, open(args.out + ".meta.json", "w", encoding="utf-8"), indent=1)
    print(f"[generation] done n={len(res)} hits={nh} -> {args.out}", flush=True)
    return res


# ============================================================================ readouts
def _rows_by_qid(path):
    d = json.load(open(path, encoding="utf-8"))
    rows = d["rows"] if isinstance(d, dict) and "rows" in d else d
    return {int(r["qid"]): r for r in rows}


def run_read_accuracy(args):
    out = readouts.accuracy(readouts.load_accuracy_rows(args.files), args.B, args.seed)
    print(json.dumps(out, indent=1))
    return out


def run_read_paired(args):
    ref = readouts.load_accuracy_rows([args.base])
    arm = readouts.load_accuracy_rows([args.trained])
    out = readouts.paired_accuracy(ref, arm, B=args.B, seed=args.seed)
    print(json.dumps(out, indent=1))
    return out


def run_read_generation(args):
    ops = [o for o in args.ops.split(",") if o]
    out = readouts.generation_summary(readouts.load_generation_rows(args.files), ops, args.B, args.seed)
    print(json.dumps(out, indent=1, default=str))
    return out


def run_read_evidence_share(args):
    ops = [o for o in args.ops.split(",") if o]
    base = readouts.load_generation_rows([args.base])
    trained = readouts.load_generation_rows([args.trained])
    out = readouts.evidence_share(base, trained, ops, args.B, args.seed)
    print(json.dumps(out, indent=1, default=str))
    return out


def build_argparser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("accuracy", help="greedy answers on Charades-STA test")
    _model_args(a)
    a.add_argument("--anno", default=None); a.add_argument("--video-dir", default=None)
    a.add_argument("--max-new-tokens", type=int, default=None, help="default: 128 (2048 tz_official, 1024 timer1_r1)")
    a.add_argument("--video-op", choices=["none", "black"], default="none", help="black: every frame zeroed")
    a.add_argument("--query-op", choices=list(QUERY_OPS), default="none",
                   help="foreign: ask each question with the query of a question on another video")
    a.add_argument("--query-seed", type=int, default=0)

    t = sub.add_parser("timelens-bench", help="greedy answers on a TimeLens-Bench split")
    _model_args(t)
    t.add_argument("--anno", required=True, help="charades-timelens.json or qvhighlights-timelens.json")
    t.add_argument("--video-dir", required=True); t.add_argument("--ext", default=".mp4")
    t.add_argument("--max-new-tokens", type=int, default=128)
    t.add_argument("--image-patch-size", type=int, default=14)
    t.add_argument("--video-op", choices=["none", "black"], default="none")

    g = sub.add_parser("generation", help="answers regenerated under evidence and placebo edits")
    _model_args(g)
    g.add_argument("--anno", default=None); g.add_argument("--video-dir", default=None)
    g.add_argument("--ops", default="none,mask_evid,mask_rand", help="comma list of " + ",".join(GENERATION_OPS))
    g.add_argument("--thr", type=float, default=0.5)
    g.add_argument("--max-new-tokens", type=int, default=128)
    g.add_argument("--seed", type=int, default=1000)
    g.add_argument("--image-patch-size", type=int, default=14)

    r = sub.add_parser("read-accuracy", help="R@0.3/0.5/0.7, mIoU and parse rate")
    r.add_argument("files", nargs="+"); r.add_argument("--B", type=int, default=2000); r.add_argument("--seed", type=int, default=0)
    p = sub.add_parser("read-paired", help="paired accuracy change of a trained model against its base")
    p.add_argument("--base", required=True); p.add_argument("--trained", required=True)
    p.add_argument("--B", type=int, default=4000); p.add_argument("--seed", type=int, default=0)
    s = sub.add_parser("read-generation", help="hit rates of one model's regenerated answers per condition")
    s.add_argument("files", nargs="+"); s.add_argument("--ops", default="none,mask_evid,mask_rand")
    s.add_argument("--B", type=int, default=2000); s.add_argument("--seed", type=int, default=0)
    e = sub.add_parser("read-evidence-share", help="evidence share of regenerated answers, trained against base")
    e.add_argument("--base", required=True); e.add_argument("--trained", required=True)
    e.add_argument("--ops", default=",".join(GENERATION_OPS))
    e.add_argument("--B", type=int, default=4000); e.add_argument("--seed", type=int, default=0)
    return ap


RUN = {"accuracy": run_accuracy, "timelens-bench": run_timelens_bench, "generation": run_generation,
       "read-accuracy": run_read_accuracy, "read-paired": run_read_paired, "read-generation": run_read_generation,
       "read-evidence-share": run_read_evidence_share}


def main(argv=None):
    args = build_argparser().parse_args(argv)
    return RUN[args.cmd](args)


if __name__ == "__main__":
    main()
