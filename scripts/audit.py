"""The likelihood audit (Section 2): per-question evidence and placebo drops of the annotated answer.

    # audit a released adapter on the first 200 Charades-STA test questions
    python scripts/audit.py --model Qwen/Qwen2.5-VL-7B-Instruct \\
        --adapter jinzijie-bupt/evidence-audit-qwen7b-pc-a05-s0 --subfolder transformers-v5 --n 200 --out runs/pc.json
    python scripts/audit.py --model Qwen/Qwen2.5-VL-7B-Instruct --n 200 --out runs/base.json

    # Gamma of the trained model against its base (95% interval over videos)
    python scripts/audit.py --gamma runs/base.json runs/pc.json

Edits: mask and swap (the paper's two), and noise, pscram (patch scrambling), gblur, freeze, occlude (never used
in training). Each question is answered greedily on the clean video first; only questions answered correctly
(IoU >= 0.5) are scored. Output: one record per question, plus ``<out>.meta.json``.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evidence_audit.audit import audit_model, gamma  # noqa: E402
from evidence_audit.data import (VideoConfig, charades_test_anno, charades_video_dir, load_charades_sta,  # noqa: E402
                                 load_qids, video_list)
from evidence_audit.edits import AUDIT_EDITS, JITTER_MODES  # noqa: E402
from evidence_audit.models import ANSWER_STYLES, PROMPTS, load_model  # noqa: E402


def build_argparser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--gamma", nargs=2, metavar=("BASE", "TRAINED"), default=None,
                    help="read two audit outputs and print Gamma (no model is loaded)")
    ap.add_argument("--model", default=None, help="base model (hub id or folder)")
    ap.add_argument("--adapter", default=None, help="LoRA adapter (hub id or folder)")
    ap.add_argument("--subfolder", default=None, help="adapter subfolder, e.g. transformers-v5")
    ap.add_argument("--anno", default=None, help="charades_sta_test.txt (default: under $DATA_ROOT)")
    ap.add_argument("--video-dir", default=None, help="Charades videos (default: under $DATA_ROOT)")
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--qid-file", default=None, help="audit only these questions (json list or one qid per line), "
                                                     "e.g. data_ids/audit_set_600_qids.json")
    ap.add_argument("--ops", default="mask,swap", help="comma list of " + ",".join(AUDIT_EDITS))
    ap.add_argument("--R", type=int, default=3, help="placebo draws per question and edit")
    ap.add_argument("--thr", type=float, default=0.5)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--prompt-style", choices=sorted(PROMPTS), default="timer1_default")
    ap.add_argument("--answer-style", choices=list(ANSWER_STYLES), default="timer1")
    ap.add_argument("--image-patch-size", type=int, default=14, help="14 for Qwen2.5-VL bases, 16 for Qwen3-VL")
    ap.add_argument("--fps", type=float, default=2.0)
    ap.add_argument("--total-pixels", type=int, default=3584 * 28 * 28)
    ap.add_argument("--min-pixels", type=int, default=16 * 28 * 28)
    ap.add_argument("--max-frames", type=int, default=768)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--legacy-rng", action="store_true",
                    help="one random stream over the run (consumed on answered questions only) instead of one per "
                         "question, edit and draw")
    ap.add_argument("--noise-sigma", type=float, default=40.0, help="noise: sigma in 0..255 pixel units")
    ap.add_argument("--gblur-sigma", type=float, default=3.0, help="gblur: Gaussian sigma in pixels")
    ap.add_argument("--pscram-grid", type=int, default=16, help="pscram: N x N block grid")
    ap.add_argument("--occ-side", type=float, default=0.6, help="occlude: box side as a fraction of height and width")
    ap.add_argument("--jitter", default="none", choices=list(JITTER_MODES),
                    help="move or resize the edited window (the scored answer stays the annotated interval)")
    ap.add_argument("--jitter-frac", type=float, default=0.10)
    ap.add_argument("--text-first", action="store_true", help="text before the video in the user message")
    ap.add_argument("--no-key-check", action="store_true", help="skip the adapter module-name check")
    ap.add_argument("--B", type=int, default=2000, help="--gamma: bootstrap resamples")
    ap.add_argument("--out", default=None)
    return ap


def _load_rows(path):
    d = json.load(open(path, encoding="utf-8"))
    return d["rows"] if isinstance(d, dict) and "rows" in d else d


def main(argv=None):
    ap = build_argparser()
    args = ap.parse_args(argv)
    ops = [o for o in args.ops.split(",") if o]
    bad = [o for o in ops if o not in AUDIT_EDITS]
    if bad:
        ap.error(f"unknown edit(s) {bad}; known = {list(AUDIT_EDITS)}")

    if args.gamma:
        res = gamma(_load_rows(args.gamma[0]), _load_rows(args.gamma[1]), ops=ops, B=args.B, seed=0)
        res.pop("cohort", None)
        for op, d in res["per_op"].items():
            g, ci = d["gamma"], d["gamma_ci95"]
            print(f"{op}: Gamma = {g:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}] on n = {d['n_cohort']} questions "
                  f"({d['n_videos']} videos)" if g is not None else f"{op}: no question answered by both models")
        if args.out:
            json.dump(res, open(args.out, "w", encoding="utf-8"), indent=1)
        return res

    if not args.model or not args.out:
        ap.error("--model and --out are required (or use --gamma BASE TRAINED)")
    import torch
    anno = args.anno or charades_test_anno()
    every = load_charades_sta(anno)
    if args.qid_file:
        by = {it["qid"]: it for it in every}
        sel = [by[q] for q in load_qids(args.qid_file)]
        items = sel[args.offset: (args.offset + args.n) if args.n else None]
    else:
        items = load_charades_sta(anno, args.n, args.offset)
    torch.cuda.set_device(args.gpu)
    proc, model = load_model(args.model, args.adapter, subfolder=args.subfolder, device_map={"": args.gpu},
                             check_keys=not args.no_key_check)
    video_cfg = VideoConfig(fps=args.fps, total_pixels=args.total_pixels, min_pixels=args.min_pixels,
                            max_frames=args.max_frames, image_patch_size=args.image_patch_size)
    rng_mode = "legacy" if args.legacy_rng else "per_qid_op_r"
    print(f"[audit] n={len(items)} ops={ops} R={args.R} style={args.prompt_style}/{args.answer_style} rng={rng_mode} "
          f"model={args.model} adapter={args.adapter}", flush=True)
    t0 = time.time()
    nhit = [0]

    def progress(j, rec):
        nhit[0] += int(rec.get("hit") == 1)
        if (j + 1) % 25 == 0:
            print(f"  [audit] {j + 1}/{len(items)} answered={nhit[0]} ({time.time() - t0:.0f}s)", flush=True)

    rows = audit_model(model, proc, items, video_dir=args.video_dir or charades_video_dir(), all_videos=video_list(every),
                       legacy_seed=(args.seed + args.gpu) if args.legacy_rng else None, progress=progress,
                       video_cfg=video_cfg, ops=ops, R=args.R, thr=args.thr, prompt_style=args.prompt_style,
                       answer_style=args.answer_style, text_first=args.text_first, max_new_tokens=args.max_new_tokens,
                       seed=args.seed, noise_sigma=args.noise_sigma, gblur_sigma=args.gblur_sigma,
                       pscram_grid=args.pscram_grid, occ_side=args.occ_side, jitter=args.jitter,
                       jitter_frac=args.jitter_frac)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(rows, open(args.out, "w", encoding="utf-8"), ensure_ascii=False)
    meta = {"instrument": "evidence_audit.audit", "args": vars(args), "ops": ops, "rng_mode": rng_mode,
            "n_rows": len(rows), "n_hits": nhit[0], "elapsed_s": round(time.time() - t0, 1)}
    json.dump(meta, open(args.out + ".meta.json", "w", encoding="utf-8"), indent=1)
    print(f"[audit] done n={len(rows)} answered={nhit[0]} -> {args.out}", flush=True)
    return rows


if __name__ == "__main__":
    main()
