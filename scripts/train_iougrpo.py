"""Train a LoRA adapter with IoU-GRPO, optionally plus the placebo-controlled term (Section 4).

    python scripts/train_iougrpo.py --config configs/qwen7b-iougrpo-2fps-s0.yaml --out runs/qwen7b-iougrpo
    python scripts/train_iougrpo.py --config configs/qwen7b-iougrpo-pc-lam001-s0.yaml --out runs/qwen7b-iougrpo-pc

J = J_GRPO + lam * J_ev. J_GRPO: G = 8 sampled answers per question at 2 fps, reward = format + temporal IoU,
group-normalised advantages, k3 KL to the base (beta 0.04), token-level aggregation over the step, 4 questions
per optimizer step. J_ev: the per-pair loss of scripts/train.py on the same question, with that pair's two
scheduled edits; Group-DRO weights are updated every 8 evidence records. ``--lam 0`` runs no evidence code.

Questions are taken in the order of the placebo-controlled objective's schedule (same pairs, same seed).
Outputs in ``--out``: the adapter, ``manifest.json``, ``grpo_schedule.jsonl``, ``grpo_trace.jsonl`` (one line per
step), ``train_videos.txt``, ``resume_state.pt`` and ``DONE.txt``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import time
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evidence_audit.cli import parse_with_config, require, sha256_file, versions  # noqa: E402
from evidence_audit.data import DATA_IDS, VideoConfig, charades_video_dir, decode_video  # noqa: E402
from evidence_audit.models import (PROMPTS, add_lora, answer_logprob, answer_text, build_score_inputs,  # noqa: E402
                                   completion_logps, eos_and_pad, load_base_model, logits_keep_kwarg, parse_answer_accuracy,
                                   prompt_inputs, sample_group)
from evidence_audit.objective import (ADV_DDOF, ADV_EPS, ADV_MODES, LOSS_TYPES, GroupDRO, ObjectiveConfig,  # noqa: E402
                                      aggregation_weights, build_edit_plan, build_schedule, chunk_loss, compute_rewards,
                                      constant_with_warmup_lambda, dro_update, evidence_backward, group_advantages,
                                      group_steps, grpo_per_token_loss, parse_edits, question_seed, select_groups,
                                      separation_stats)

TRAINER_NAME = "evidence_audit/train_iougrpo"
SCHEDULE_EDITS = "swap,mask,blur,tshift,shuffle"     # the objective's edits; fixes the question order and J_ev's edits
QUERY_GROUP_KEY = "query_group"


def build_argparser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pairs", default=os.path.join(DATA_IDS, "training_pairs_pool_8434.jsonl"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--model", default=None, help="base model (hub id or folder)")
    ap.add_argument("--video-dir", default=None, help="Charades videos (default: $DATA_ROOT/data/charades_sta/Charades_v1_480)")
    ap.add_argument("--limit", type=int, default=2400, help="first N training pairs")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--r", type=int, default=16, help="LoRA rank (alpha = 2r)")
    ap.add_argument("--attn-implementation", default=None, help="e.g. flash_attention_2")
    ap.add_argument("--fps", type=float, default=2.0)
    ap.add_argument("--total-pixels", type=int, default=3584 * 28 * 28)
    ap.add_argument("--min-pixels", type=int, default=16 * 28 * 28)
    ap.add_argument("--max-frames", type=int, default=768)
    ap.add_argument("--prompt-style", default="timer1_default", choices=sorted(PROMPTS))
    ap.add_argument("--answer-style", choices=["timer1", "vchat"], default="timer1",
                    help="answer format of the evidence term's target")
    # GRPO
    ap.add_argument("--num-generations", type=int, default=8)
    ap.add_argument("--questions-per-step", type=int, default=4)
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--beta", type=float, default=0.04, help="KL coefficient")
    ap.add_argument("--warmup-steps", type=int, default=20)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--adv-norm", choices=ADV_MODES, default="group_z")
    ap.add_argument("--loss-type", choices=LOSS_TYPES, default="dapo")
    ap.add_argument("--ga-loss-divisor", type=float, default=None,
                    help="divide every micro-loss by this; default = --questions-per-step")
    ap.add_argument("--score-batch", type=int, default=4, help="completions per log-prob forward")
    # run control
    ap.add_argument("--save-every", type=int, default=25, help="optimizer steps between checkpoints")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--max-steps", type=int, default=0, help="stop after this many optimizer steps (0 = full pass)")
    ap.add_argument("--smoke", action="store_true", help="3 questions, 1 optimizer step")
    ap.add_argument("--dry-shapes", action="store_true", help="build inputs and print token counts, no weights")
    ap.add_argument("--dry-n", type=int, default=5)
    ap.add_argument("--prefetch", type=int, default=1, choices=[0, 1], help="decode videos in the background")
    ap.add_argument("--max-skip-frac", type=float, default=0.02,
                    help="stop if more than this fraction of questions fail to decode (after 50)")
    ap.add_argument("--expected-schedule-fingerprint", default=None)
    ap.add_argument("--cpu-debug", action="store_true", help="tests only: run on CPU with a tiny model")
    # evidence term
    ev = ap.add_argument_group("evidence term (defaults = the placebo-controlled objective)")
    ev.add_argument("--lam", type=float, default=1.0, help="weight of J_ev; 0 = IoU-GRPO alone")
    ev.add_argument("--ev-objective", choices=["groupdro", "mean"], default="groupdro")
    ev.add_argument("--ev-beta", type=float, default=0.1)
    ev.add_argument("--ev-alpha", type=float, default=0.5)
    ev.add_argument("--ev-npole", type=int, choices=[0, 1], default=1, help="placebo contrast and bound")
    ev.add_argument("--ev-npole-symmetric", action="store_true")
    ev.add_argument("--ev-rand-hinge", type=float, default=1.0)
    ev.add_argument("--ev-rand-ratio", type=float, default=1.25)
    ev.add_argument("--ev-rand-slack", type=float, default=0.10)
    ev.add_argument("--ev-group-scheme", choices=["product", "validity"], default="product")
    ev.add_argument("--ev-min-group-exposure", type=int, default=20)
    ev.add_argument("--ev-dro-eta", type=float, default=0.05)
    ev.add_argument("--ev-dro-ema-decay", type=float, default=0.9)
    ev.add_argument("--ev-dro-update-clip", type=float, default=5.0)
    ev.add_argument("--ev-dro-group-standardize", type=int, choices=[0, 1], default=1)
    ev.add_argument("--ev-dro-every", type=int, default=8, help="evidence records per Group-DRO update")
    ev.add_argument("--ev-max-skip-frac", type=float, default=0.10,
                    help="stop if more than this fraction of questions get no evidence term (after 50)")
    ev.add_argument("--log-term-gnorm", type=int, choices=[0, 1], default=1,
                    help="log the gradient norms of both terms and their cosine")
    return ap


# ============================================================================ helpers
def objective_config(args) -> ObjectiveConfig:
    return ObjectiveConfig(alpha=float(args.ev_alpha), beta=float(args.ev_beta), placebo=bool(args.ev_npole),
                           placebo_symmetric=bool(args.ev_npole_symmetric), bound_weight=float(args.ev_rand_hinge),
                           bound_ratio=float(args.ev_rand_ratio), bound_slack=float(args.ev_rand_slack))


def _ident(args, pairs_sha, schedule_fp):
    keys = ("seed", "limit", "r", "fps", "total_pixels", "min_pixels", "max_frames", "prompt_style",
            "num_generations", "questions_per_step", "max_new_tokens", "temperature", "lr", "beta",
            "warmup_steps", "weight_decay", "max_grad_norm", "adv_norm", "loss_type", "ga_loss_divisor",
            "smoke", "model", "lam", "ev_objective", "ev_beta", "ev_alpha", "ev_npole", "ev_npole_symmetric",
            "ev_rand_hinge", "ev_rand_ratio", "ev_rand_slack", "ev_group_scheme", "ev_min_group_exposure",
            "ev_dro_eta", "ev_dro_ema_decay", "ev_dro_update_clip", "ev_dro_group_standardize", "ev_dro_every",
            "answer_style")
    d = {k: getattr(args, k) for k in keys}
    d.update({"pairs_sha256": pairs_sha, "schedule_fp": schedule_fp})
    return d


class Prefetcher:
    def __init__(self, fn, enabled: bool):
        self.fn = fn
        self.ex = None
        self.fut = {}
        if enabled:
            from concurrent.futures import ThreadPoolExecutor
            self.ex = ThreadPoolExecutor(max_workers=2)

    def want(self, keys):
        if self.ex is None:
            return
        for k in keys:
            if k not in self.fut:
                self.fut[k] = self.ex.submit(self.fn, k)

    def get(self, k):
        if self.ex is None:
            return self.fn(k)
        f = self.fut.pop(k, None)
        if f is None:
            f = self.ex.submit(self.fn, k)
        return f.result()

    def close(self):
        if self.ex is not None:
            self.ex.shutdown(wait=False, cancel_futures=True)


def _append_jsonl(path, rec):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _truncate_trace(path, last_step):
    if not os.path.isfile(path):
        return 0
    keep = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue          # torn last line
            if int(rec.get("step", 0)) <= last_step:
                keep.append(line)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write("".join(x + "\n" for x in keep))
    os.replace(tmp, path)
    return len(keep)


def grad_snapshot(params):
    return [None if p.grad is None else p.grad.detach().clone() for p in params]


def term_grad_norms(params, g_first):
    """||g_first||, ||g_now - g_first||, cos(g_first, g_now - g_first) over all trainable parameters (float64)."""
    import torch
    n0 = n1 = dot = None
    for p, a in zip(params, g_first):
        b = p.grad
        if a is None and b is None:
            continue
        a64 = a.double() if a is not None else torch.zeros_like(b, dtype=torch.float64)
        b64 = b.double() if b is not None else torch.zeros_like(a, dtype=torch.float64)
        d = b64 - a64
        x0, x1, xd = (a64 * a64).sum(), (d * d).sum(), (a64 * d).sum()
        n0 = x0 if n0 is None else n0 + x0
        n1 = x1 if n1 is None else n1 + x1
        dot = xd if dot is None else dot + xd
    if n0 is None:
        return 0.0, 0.0, None
    g0, g1 = float(n0.sqrt()), float(n1.sqrt())
    cos = float(dot) / (g0 * g1) if g0 > 0 and g1 > 0 else None
    return g0, g1, cos


def ev_skip_bucket(reason: str) -> str:
    if reason.startswith("donor decode"):
        return "donor_decode"
    if "degenerate" in reason:
        return "degenerate_estar"
    if "shuffle needs" in reason:
        return "shuffle_estar_lt2"
    return "other"


def _mean(xs):
    xs = [float(x) for x in xs if x is not None]
    return float(np.mean(xs)) if xs else None


def ev_step_summary(qs) -> dict:
    recs = [q["ev_rec"] for q in qs if q.get("ev_rec") is not None]
    br = [b for r in recs for b in r["branches"]]
    return {"ev_n": len(recs), "ev_loss_mean": _mean(r["loss"] for r in recs),
            "ev_clean_nll_mean": _mean(r["clean_nll"] for r in recs),
            "ev_margin_mean": _mean(b["margin"] for b in br), "ev_margin_n_mean": _mean(b.get("margin_n") for b in br),
            "ev_drop_e_tok_mean": _mean(b["drop_e_tok"] for b in br),
            "ev_drop_e_base_tok_mean": _mean(b["drop_e_base_tok"] for b in br),
            "ev_drop_rand_tok_mean": _mean(b.get("drop_rand_tok") for b in br),
            "ev_drop_rand_base_tok_mean": _mean(b.get("drop_rand_base_tok") for b in br),
            "ev_selectivity_tok_mean": _mean(b.get("selectivity_tok") for b in br),
            "ev_hinge_excess_mean": _mean(b.get("hinge_excess") for b in br),
            "ev_hinge_active_frac": _mean(float(b.get("hinge_active", False)) for b in br),
            "ev_loss_opt": float(sum(r["loss"] * r["grad_scale"] for r in recs))}


def evidence_term(model, proc, plan, device, *, group_names, aggregation, cfg, grad_scale):
    cache: dict = {}

    def score(fr):
        return answer_logprob(model, proc, fr, plan["sample_fps"], plan["prompt_text"], plan["completion"], device, cache)

    return evidence_backward(score, model, plan, group_names=group_names, aggregation=aggregation, cfg=cfg,
                             grad_scale=grad_scale)


def run_dry_shapes(args, rows, order, decode):
    from transformers import AutoProcessor
    import torch
    proc = AutoProcessor.from_pretrained(args.model)
    tok = proc.tokenizer
    video_pad_id = tok.convert_tokens_to_ids("<|video_pad|>")
    for ri in order[: args.dry_n]:
        ex = rows[ri]
        frames, times, dur, sfps = decode(ri)
        pin, text = prompt_inputs(proc, frames, sfps, str(ex["caption"]), args.prompt_style)
        ids = pin["input_ids"]
        vtok = int((ids == int(video_pad_id)).sum())
        gt = answer_text(float(ex["gs"]), float(ex["ge"]), args.answer_style)
        n_gt = len(tok(gt, add_special_tokens=False).input_ids)
        info = {k: (list(v.shape) if torch.is_tensor(v) else v) for k, v in pin.items()}
        print(f"[dry] row={ri} video={ex['video']} T={len(frames)} HxW={frames.shape[1]}x{frames.shape[2]} "
              f"dur={dur:.2f}s sample_fps={sfps:.3f} prompt_tokens={ids.shape[1]} video_tokens={vtok} "
              f"gt_answer_tokens={n_gt} score_seq<= {ids.shape[1] + args.max_new_tokens} keys={info}", flush=True)
    print("[dry] done (no weights loaded)", flush=True)


# ============================================================================ main
def main(argv=None) -> None:
    ap = build_argparser()
    args = parse_with_config(ap, argv, "train")
    require(ap, args, "out", "model")
    if args.smoke:
        args.questions_per_step = 3
        args.max_steps = 1
    if args.ga_loss_divisor is None:
        args.ga_loss_divisor = float(args.questions_per_step)
    if args.num_generations < 2:
        ap.error("--num-generations must be >= 2 (group advantages)")
    if args.score_batch <= 0 or args.temperature <= 0:
        ap.error("--score-batch and --temperature must be positive")
    if args.lam < 0:
        ap.error("--lam must be >= 0")
    if args.ev_beta <= 0 or args.ev_alpha < 0:
        ap.error("require ev_beta>0, ev_alpha>=0")
    if args.ev_rand_hinge < 0 or args.ev_rand_ratio <= 0 or args.ev_rand_slack < 0:
        ap.error("require ev_rand_hinge>=0, ev_rand_ratio>0, ev_rand_slack>=0")
    if args.ev_rand_hinge > 0 and not args.ev_npole:
        ap.error("--ev-rand-hinge needs --ev-npole 1 (the bound uses the placebo forward pass)")
    if args.ev_dro_every <= 0:
        ap.error("--ev-dro-every must be positive")
    use_ev = args.lam > 0
    parse_fn = parse_answer_accuracy
    video_dir = args.video_dir or charades_video_dir()
    video_cfg = VideoConfig(fps=args.fps, total_pixels=args.total_pixels, min_pixels=args.min_pixels,
                            max_frames=args.max_frames)

    # ---------------- questions: same rows and order as the placebo-controlled objective
    rows = [json.loads(line) for line in open(args.pairs, encoding="utf-8") if line.strip()]
    if args.limit is not None:
        rows = rows[: args.limit]
    pairs_sha = sha256_file(args.pairs)
    requested_ops = parse_edits(SCHEDULE_EDITS)
    schedule = build_schedule(rows, epochs=1, requested_ops=requested_ops, ops_per_example=2, seed=args.seed,
                              query_group_key=QUERY_GROUP_KEY)
    if args.expected_schedule_fingerprint and args.expected_schedule_fingerprint != schedule.fingerprint:
        raise SystemExit(f"STOP schedule fingerprint {schedule.fingerprint} != expected "
                         f"{args.expected_schedule_fingerprint}")
    order = [int(it.row_index) for it in schedule.items]
    item_by_row = {int(it.row_index): it for it in schedule.items}
    if len(item_by_row) != len(order):
        raise SystemExit("STOP schedule repeats a row (epochs must be 1)")
    if args.smoke:
        order = order[:3]
    steps = group_steps(order, args.questions_per_step)
    if args.max_steps and args.max_steps > 0:
        steps = steps[: args.max_steps]
    n_q_planned = sum(len(s) for s in steps)
    grp = select_groups(rows, schedule, scheme=args.ev_group_scheme, min_exposure=args.ev_min_group_exposure,
                        ops=requested_ops, query_group_key=QUERY_GROUP_KEY)
    group_names_by_row = grp["names_by_row"]
    print(f"[data] rows={len(rows)} scheduled={len(schedule.items)} fingerprint={schedule.fingerprint} "
          f"skipped_by_schedule={schedule.skipped_too_few_valid} -> {n_q_planned} questions in {len(steps)} "
          f"optimizer steps of {args.questions_per_step} x G={args.num_generations}", flush=True)
    print(f"[evidence] lam={args.lam} term {'on' if use_ev else 'off'}; groups scheme={grp['scheme']} "
          f"(requested {args.ev_group_scheme}) n={len(grp['groups'])} exposure={grp['exposure']}", flush=True)

    def decode(ri):
        return decode_video(os.path.join(video_dir, str(rows[ri]["video"])), video_cfg)

    def decode_bundle(ri):
        main_dec = decode(ri)                   # raises -> question skipped
        donor, derr = None, None
        try:
            donor = decode_video(os.path.join(video_dir, str(rows[ri]["distractor"])), video_cfg)[0]
        except Exception as exc:                # donor failure -> no evidence term for this question only
            derr = f"donor decode {type(exc).__name__}: {exc}"
        return main_dec, donor, derr

    if args.dry_shapes:
        run_dry_shapes(args, rows, order, decode)
        return

    os.makedirs(args.out, exist_ok=True)
    trace_path = os.path.join(args.out, "grpo_trace.jsonl")
    manifest_path = os.path.join(args.out, "manifest.json")
    rs_path = os.path.join(args.out, "resume_state.pt")
    with open(os.path.join(args.out, "grpo_schedule.jsonl"), "w", encoding="utf-8") as f:
        for si, st in enumerate(steps):
            f.write(json.dumps({"step": si + 1, "row_index": st, "qid": [rows[r].get("qid") for r in st],
                                "ops": [list(item_by_row[r].ops) for r in st]}) + "\n")
    train_videos = sorted({str(rows[r]["video"]) for r in order})
    with open(os.path.join(args.out, "train_videos.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(train_videos) + "\n")

    # ---------------- model
    import torch
    cuda = not args.cpu_debug
    if cuda:
        device = args.gpu
        torch.cuda.set_device(device)
    else:
        device = "cpu"
        print("[cpu-debug] CPU run -- for tests with a tiny model only", flush=True)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    proc, model = load_base_model(args.model, device_map={"": device}, max_memory=None,
                                  attn_implementation=args.attn_implementation)
    model = add_lora(model, args.r)
    model.print_trainable_parameters()
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model.train()
    lora_mods = [n for n, m in model.named_modules() if hasattr(m, "lora_A") and len(getattr(m, "lora_A", {})) > 0]
    n_vis = sum(1 for n in lora_mods if ".visual." in n or n.startswith("visual") or "vision" in n)
    print(f"[lora] wrapped modules={len(lora_mods)} (vision tower: {n_vis}, language: {len(lora_mods) - n_vis})",
          flush=True)
    params = [p for p in model.parameters() if p.requires_grad]
    n_trainable = int(sum(p.numel() for p in params))
    keep_name = logits_keep_kwarg(model)
    eos_ids, pad_id = eos_and_pad(proc, model)
    tok = proc.tokenizer
    gcfg = getattr(model, "generation_config", None)
    model_gen_cfg = {k: getattr(gcfg, k, None) for k in ("do_sample", "temperature", "top_p", "top_k",
                                                          "repetition_penalty", "eos_token_id", "pad_token_id")}
    print(f"[gen] sampling: argmax over logits/T + Gumbel noise (T={args.temperature}, full vocabulary), "
          f"max_new_tokens={args.max_new_tokens}, eos={eos_ids}, pad={pad_id}, eval mode", flush=True)

    opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, constant_with_warmup_lambda(args.warmup_steps))

    # ---------------- evidence-term state
    evcfg = objective_config(args)
    dro = None
    if use_ev and args.ev_objective == "groupdro":
        dro = GroupDRO(grp["groups"], eta=args.ev_dro_eta, ema_decay=args.ev_dro_ema_decay,
                       update_clip=args.ev_dro_update_clip)
    grp_run_mean = defaultdict(float)
    grp_run_n = defaultdict(int)
    dro_buf: list = []
    n_dro_updates = 0
    n_ev_done = 0
    n_ev_skipped = 0
    ev_skip_reasons: dict = defaultdict(int)
    ev_wired_checked = False

    ident = _ident(args, pairs_sha, schedule.fingerprint)
    step_done = 0
    t_prev = 0.0
    n_skipped = 0
    n_q_done = 0
    n_method_degenerate = 0
    if args.resume and os.path.isfile(rs_path):
        from peft import set_peft_model_state_dict
        rs = torch.load(rs_path, map_location="cpu", weights_only=False)
        if rs["ident"] != ident:
            diff = {k: (rs["ident"].get(k), ident.get(k)) for k in set(ident) | set(rs["ident"])
                    if rs["ident"].get(k) != ident.get(k)}
            raise SystemExit(f"[resume-abort] ident mismatch (ckpt, now): {diff}")
        res = set_peft_model_state_dict(model, rs["adapter"])
        unexpected = list(getattr(res, "unexpected_keys", []) or [])
        if unexpected:
            raise SystemExit(f"[resume-abort] unexpected adapter keys: {unexpected[:5]}")
        opt.load_state_dict(rs["opt"])
        sched.load_state_dict(rs["sched"])
        torch.set_rng_state(rs["rng"]["torch"])
        if cuda and rs["rng"].get("cuda") is not None:
            torch.cuda.set_rng_state_all(rs["rng"]["cuda"])
        random.setstate(rs["rng"]["python"])
        np.random.set_state(rs["rng"]["numpy"])
        step_done = int(rs["step"])
        t_prev = float(rs["elapsed"])
        n_skipped = int(rs.get("n_skipped", 0))
        n_q_done = int(rs.get("n_q_done", 0))
        n_method_degenerate = int(rs.get("n_method_degenerate", 0))
        evs = rs.get("ev") or {}
        if use_ev:
            if dro is not None and evs.get("groupdro") is not None:
                dro.load_state_dict(evs["groupdro"])
            grp_run_mean.update(evs.get("grp_run_mean", {}))
            grp_run_n.update(evs.get("grp_run_n", {}))
            dro_buf = list(evs.get("dro_buf", []))
            n_dro_updates = int(evs.get("n_dro_updates", 0))
            n_ev_done = int(evs.get("n_ev_done", 0))
            n_ev_skipped = int(evs.get("n_ev_skipped", 0))
            ev_skip_reasons.update(evs.get("ev_skip_reasons", {}))
            ev_wired_checked = bool(evs.get("ev_wired_checked", False))
        kept = _truncate_trace(trace_path, step_done)
        print(f"[resume] step={step_done}/{len(steps)} questions_done={n_q_done} trace_rows_kept={kept}", flush=True)
    elif args.resume:
        print("[resume] no resume_state.pt -> fresh start", flush=True)
        _truncate_trace(trace_path, 0)
    else:
        _truncate_trace(trace_path, 0)

    t0 = time.time() - t_prev
    manifest = {
        "trainer": TRAINER_NAME, "status": "running", "args": vars(args),
        "pairs_sha256": pairs_sha, "limit": args.limit,
        "schedule": {"fingerprint": schedule.fingerprint, "n_scheduled": len(schedule.items),
                     "skipped_by_schedule": schedule.skipped_too_few_valid, "schedule_edits": SCHEDULE_EDITS,
                     "operator_exposure": schedule.exposure,
                     "n_questions_planned": n_q_planned, "n_optimizer_steps_planned": len(steps)},
        "train_video_count": len(train_videos),
        "train_video_sha256": hashlib.sha256("\n".join(train_videos).encode()).hexdigest(),
        "lora": {"r": args.r, "alpha": 2 * args.r, "dropout": 0.05, "n_wrapped": len(lora_mods),
                 "n_wrapped_vision": n_vis, "n_trainable_params": n_trainable},
        "generation": {"model_generation_config": model_gen_cfg, "temperature": args.temperature,
                       "sampler": "Gumbel-max, one torch.Generator per question seeded by sha256(seed|row_index|grpo_sample)",
                       "max_new_tokens": args.max_new_tokens, "eos_ids": eos_ids, "pad_id": pad_id},
        "objective": {"form": "J = J_GRPO + lam * J_ev", "lam": args.lam,
                      "grpo": {"reward": "format + IoU", "adv_norm": args.adv_norm, "adv_eps": ADV_EPS,
                               "adv_ddof": ADV_DDOF, "loss_type": args.loss_type,
                               "ga_loss_divisor": args.ga_loss_divisor, "beta_kl": args.beta, "kl_estimator": "k3",
                               "ref": "base model (adapter disabled)"},
                      "evidence": {"enabled": use_ev, "grad_weight_per_question": args.lam / args.ga_loss_divisor,
                                   "groups": grp["groups"], "group_scheme": grp["scheme"],
                                   "group_scheme_requested": args.ev_group_scheme,
                                   "group_scheme_fallback": grp["fallback"], "group_exposure_selected": grp["exposure"],
                                   "groupdro_update": f"every {args.ev_dro_every} evidence records, at the end of a step"}},
        "optimizer": {"type": "torch.optim.AdamW", "lr": args.lr, "betas": [0.9, 0.999], "eps": 1e-8,
                      "weight_decay": args.weight_decay, "scheduler": f"constant_with_warmup({args.warmup_steps})",
                      "max_grad_norm": args.max_grad_norm},
        "logits_keep_kwarg": keep_name, "versions": versions(),
        "gpu": (torch.cuda.get_device_name(device) if cuda else "cpu-debug"),
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, sort_keys=True, ensure_ascii=False, default=str)

    def save_state(step: int) -> None:
        from peft import get_peft_model_state_dict
        rs = {"step": step, "ident": ident,
              "adapter": {k: v.detach().cpu() for k, v in get_peft_model_state_dict(model).items()},
              "opt": opt.state_dict(), "sched": sched.state_dict(),
              "rng": {"torch": torch.get_rng_state(), "cuda": (torch.cuda.get_rng_state_all() if cuda else None),
                      "python": random.getstate(), "numpy": np.random.get_state()},
              "elapsed": time.time() - t0, "n_skipped": n_skipped, "n_q_done": n_q_done,
              "n_method_degenerate": n_method_degenerate,
              "ev": {"groupdro": None if dro is None else dro.state_dict(), "grp_run_mean": dict(grp_run_mean),
                     "grp_run_n": dict(grp_run_n), "dro_buf": list(dro_buf), "n_dro_updates": n_dro_updates,
                     "n_ev_done": n_ev_done, "n_ev_skipped": n_ev_skipped, "ev_skip_reasons": dict(ev_skip_reasons),
                     "ev_wired_checked": ev_wired_checked}}
        tmp = rs_path + ".tmp"
        torch.save(rs, tmp)
        os.replace(tmp, rs_path)
        model.save_pretrained(args.out)

    pref = Prefetcher(decode_bundle if use_ev else decode, bool(args.prefetch))
    G = int(args.num_generations)
    sb = int(args.score_batch)
    kl_first = None
    try:
        for si in range(step_done, len(steps)):
            try:
                step_rows = steps[si]
                pref.want(step_rows)
                if si + 1 < len(steps):
                    pref.want(steps[si + 1])
                t_step = time.time()
                if cuda:
                    torch.cuda.reset_peak_memory_stats(device)
                # ---------------- phase 1: sample and reward (policy at the start of the step)
                qs = []
                t_dec = t_gen = 0.0
                for ri in step_rows:
                    ex = rows[ri]
                    ta = time.time()
                    try:
                        got = pref.get(ri)
                    except Exception as exc:          # decode failure -> skip the question
                        n_skipped += 1
                        print(f"  [skip] row={ri} video={ex.get('video')} decode {type(exc).__name__}: {exc}", flush=True)
                        _append_jsonl(trace_path, {"step": si + 1, "skip": True, "row_index": ri,
                                                   "qid": ex.get("qid"), "error": f"{type(exc).__name__}: {exc}"})
                        continue
                    if use_ev:
                        (frames, times, dur, sfps), donor, derr = got
                    else:
                        frames, times, dur, sfps = got
                    t_dec += time.time() - ta
                    tb = time.time()
                    gs, ge = float(ex["gs"]), float(ex["ge"])
                    n_estar = int(sum(1 for t in times if gs - 1e-6 <= t <= ge + 1e-6))
                    method_degenerate = bool(n_estar >= len(frames) - 1)
                    try:
                        pin_cpu, _ = prompt_inputs(proc, frames, sfps, str(ex["caption"]), args.prompt_style)
                        pin = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in pin_cpu.items()}
                        comp, cmask, lens = sample_group(model, pin, G, args.max_new_tokens, args.temperature,
                                                         question_seed(args.seed, ri), eos_ids, pad_id)
                    except torch.cuda.OutOfMemoryError:
                        torch.cuda.empty_cache()
                        n_skipped += 1
                        print(f"  [oom-gen] skip row={ri}", flush=True)
                        _append_jsonl(trace_path, {"step": si + 1, "skip": True, "row_index": ri,
                                                   "qid": ex.get("qid"), "error": "oom in generation"})
                        continue
                    t_gen += time.time() - tb
                    texts = [tok.decode(comp[i, : int(lens[i])].tolist(), skip_special_tokens=True) for i in range(G)]
                    rw = compute_rewards(texts, gs, ge, float(dur), parse_fn)
                    adv = group_advantages(rw["reward"], args.adv_norm)
                    truncated = [bool(int(lens[i]) == comp.shape[1] and int(comp[i, -1]) not in eos_ids) for i in range(G)]
                    qs.append({"ri": ri, "ex": ex, "pin": pin, "comp": comp, "mask": cmask, "lens": lens,
                               "adv": torch.tensor(adv, dtype=torch.float32, device=comp.device), "rw": rw,
                               "texts": texts, "dur": float(dur), "T": len(frames), "n_estar": n_estar,
                               "method_degenerate": method_degenerate, "truncated": truncated,
                               "P": int(pin["input_ids"].shape[1])})
                    n_method_degenerate += int(method_degenerate)
                    if use_ev:                         # CPU only: evidence frames and edits (no torch RNG used)
                        item = item_by_row[ri]
                        q = qs[-1]
                        q["ops"] = list(item.ops)
                        q["ev"], q["ev_skip"], q["ev_rec"] = None, None, None
                        if derr is not None:
                            q["ev_skip"] = derr
                        else:
                            try:
                                q["ev"] = build_edit_plan(
                                    ex, frames, times, sfps, donor, item.ops, seed=args.seed, epoch=item.epoch,
                                    row_index=ri, placebo=bool(args.ev_npole),
                                    answer=answer_text(gs, ge, args.answer_style),
                                    prompt=PROMPTS[args.prompt_style].format(str(ex["caption"])))
                            except ValueError as exc:
                                q["ev_skip"] = f"ValueError: {exc}"
                        if q["ev_skip"] is not None:
                            n_ev_skipped += 1
                            ev_skip_reasons[ev_skip_bucket(q["ev_skip"])] += 1
                            print(f"  [ev-skip] row={ri} ops={q['ops']} {q['ev_skip']}", flush=True)
                n_q_done += len(step_rows)
                if n_q_done >= 50 and n_skipped / max(1, n_q_done) > args.max_skip_frac:
                    raise SystemExit(f"STOP {n_skipped}/{n_q_done} questions skipped (> --max-skip-frac "
                                     f"{args.max_skip_frac}); check videos/decoder")
                if use_ev and n_q_done >= 50 and (n_ev_skipped + n_skipped) / max(1, n_q_done) > args.ev_max_skip_frac:
                    raise SystemExit(f"STOP evidence term missing on {n_ev_skipped + n_skipped}/{n_q_done} questions "
                                     f"(> --ev-max-skip-frac {args.ev_max_skip_frac}); reasons={dict(ev_skip_reasons)}")
                if not qs:
                    print(f"  [step {si + 1}] all questions skipped -> no update", flush=True)
                    continue

                # ---------------- phase 2a: GRPO loss and backward
                step_tokens = int(sum(int(q["mask"].sum()) for q in qs))
                tc = time.time()
                stats = {"kl_sum": 0.0, "pg_sum": 0.0, "loss_opt": 0.0, "tok": 0}
                oom = False
                gn_grpo = gn_ev = cos_ge = None
                mem_grpo = mem_ev = None
                t_ev = 0.0
                try:
                    opt.zero_grad(set_to_none=True)
                    for q in qs:
                        q_tokens = int(q["mask"].sum())
                        for c0 in range(0, G, sb):
                            sl = slice(c0, min(G, c0 + sb))
                            cm = q["mask"][sl]
                            Lc = int(cm.sum(1).max())
                            cids, cm = q["comp"][sl, :Lc], cm[:, :Lc]
                            inp, P = build_score_inputs(q["pin"], cids, cm, pad_id)
                            ref = None
                            if args.beta != 0.0:
                                model.eval()
                                with torch.no_grad(), model.disable_adapter():
                                    ref = completion_logps(model, inp, P, Lc, args.temperature, keep_name)
                                model.train()
                            logp = completion_logps(model, inp, P, Lc, args.temperature, keep_name)
                            per, kl = grpo_per_token_loss(logp, ref, q["adv"][sl], args.beta)
                            loss = chunk_loss(per, cm, args.loss_type, step_tokens=step_tokens, q_tokens=q_tokens,
                                              n_seq_question=G, ga_div=args.ga_loss_divisor)
                            loss.backward()
                            m = cm.to(per.dtype)
                            stats["loss_opt"] += float(loss.detach())
                            stats["tok"] += int(cm.sum())
                            stats["pg_sum"] += float((-(q["adv"][sl].unsqueeze(1)) * m).sum())
                            if kl is not None:
                                stats["kl_sum"] += float((kl.detach() * m).sum())
                            del inp, logp, per, kl, loss, ref

                    # ---------------- phase 2b: evidence term (same questions, same policy, train mode)
                    if use_ev and any(q.get("ev") is not None for q in qs):
                        te = time.time()
                        if cuda:
                            mem_grpo = torch.cuda.max_memory_allocated(device)
                            torch.cuda.reset_peak_memory_stats(device)
                        g_first = grad_snapshot(params) if args.log_term_gnorm else None
                        model.train()
                        for q in qs:
                            if q.get("ev") is None:
                                continue
                            names = group_names_by_row[q["ri"]]
                            groups = [names[op] for op in q["ops"]]
                            agg = aggregation_weights(groups, objective=args.ev_objective, dro=dro)
                            q["ev_rec"] = evidence_term(model, proc, q["ev"], device, group_names=names,
                                                        aggregation=agg, cfg=evcfg,
                                                        grad_scale=float(args.lam) / float(args.ga_loss_divisor))
                        if g_first is not None:
                            gn_grpo, gn_ev, cos_ge = term_grad_norms(params, g_first)
                            del g_first
                        if cuda:
                            mem_ev = torch.cuda.max_memory_allocated(device)
                        t_ev = time.time() - te
                except torch.cuda.OutOfMemoryError:
                    oom = True
                    model.train()                     # the OOM may have hit inside the eval-mode reference pass
                    opt.zero_grad(set_to_none=True)
                    torch.cuda.empty_cache()
                    print(f"  [oom-train] step {si + 1}: update skipped", flush=True)
                if oom:
                    _append_jsonl(trace_path, {"step": si + 1, "skip": True, "error": "oom in loss/backward",
                                               "row_index": [q["ri"] for q in qs]})
                    continue
                if use_ev and args.log_term_gnorm and not ev_wired_checked and gn_ev is not None:
                    ev_wired_checked = True
                    print(f"[check] first evidence step: ||g_GRPO||={gn_grpo:.3e} ||g_ev||={gn_ev:.3e} cos={cos_ge}",
                          flush=True)
                    if not gn_ev > 0.0:
                        raise SystemExit("STOP the evidence term produced a zero gradient")
                lr_used = float(sched.get_last_lr()[0])
                gnorm = float(torch.nn.utils.clip_grad_norm_(params, args.max_grad_norm))
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                t_train = time.time() - tc
                kl_mean = stats["kl_sum"] / max(1, stats["tok"])
                if kl_first is None:
                    kl_first = kl_mean
                    print(f"[check] first-step token-mean KL(policy||ref) = {kl_mean:.3e}", flush=True)

                # ---------------- Group-DRO update every --ev-dro-every evidence records
                dro_events = []
                if use_ev:
                    for q in qs:
                        if q.get("ev_rec") is not None:
                            n_ev_done += 1
                            dro_buf.append({"group_losses": dict(q["ev_rec"]["group_losses"])})
                    while len(dro_buf) >= args.ev_dro_every:
                        window, dro_buf = dro_buf[: args.ev_dro_every], dro_buf[args.ev_dro_every:]
                        sig = (dro_update(dro, window, grp_run_mean, grp_run_n, bool(args.ev_dro_group_standardize))
                               if dro is not None else None)
                        n_dro_updates += 1
                        dro_events.append({"update": n_dro_updates, "signal": sig,
                                           "separation": separation_stats(window)})

                all_r = np.concatenate([q["rw"]["reward"] for q in qs])
                all_f = np.concatenate([q["rw"]["fmt"] for q in qs])
                all_i = np.concatenate([q["rw"]["iou"] for q in qs])
                rec = {
                    "step": si + 1, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "row_index": [q["ri"] for q in qs], "qid": [q["ex"].get("qid") for q in qs],
                    "pair_id": [q["ex"].get("pair_id") for q in qs], "video": [q["ex"].get("video") for q in qs],
                    "gt": [[float(q["ex"]["gs"]), float(q["ex"]["ge"])] for q in qs],
                    "rewards": [[round(float(x), 6) for x in q["rw"]["reward"]] for q in qs],
                    "fmt": [[int(x) for x in q["rw"]["fmt"]] for q in qs],
                    "iou": [[round(float(x), 6) for x in q["rw"]["iou"]] for q in qs],
                    "pred": [q["rw"]["pred"] for q in qs],
                    "adv": [[round(float(x), 6) for x in q["adv"].tolist()] for q in qs],
                    "completion_len": [[int(x) for x in q["lens"].tolist()] for q in qs],
                    "truncated": [q["truncated"] for q in qs],
                    "n_unique": [len(set(q["texts"])) for q in qs],
                    "texts": [[t[:120] for t in q["texts"]] for q in qs],
                    "prompt_tokens": [q["P"] for q in qs], "frames": [q["T"] for q in qs],
                    "n_estar": [q["n_estar"] for q in qs], "method_degenerate": [q["method_degenerate"] for q in qs],
                    "mean_reward": float(all_r.mean()), "mean_iou": float(all_i.mean()), "format_rate": float(all_f.mean()),
                    "frac_zero_std_groups": float(np.mean([float(np.std(q["rw"]["reward"]) == 0.0) for q in qs])),
                    "kl": kl_mean, "pg_term_token_mean": stats["pg_sum"] / max(1, stats["tok"]),
                    "loss": stats["loss_opt"], "loss_unscaled": stats["loss_opt"] * float(args.ga_loss_divisor),
                    "step_tokens": step_tokens, "lr": lr_used, "grad_norm": gnorm,
                    "sec_step": round(time.time() - t_step, 3), "sec_decode_wait": round(t_dec, 3),
                    "sec_generate": round(t_gen, 3), "sec_train": round(t_train, 3),
                    "gpu_mem_max_gb": (round(max(torch.cuda.max_memory_allocated(device), mem_grpo or 0) / 2 ** 30, 2)
                                       if cuda else 0.0),
                    "elapsed": round(time.time() - t0, 1), "n_skipped_total": n_skipped,
                }
                if use_ev:
                    rec.update(ev_step_summary(qs))
                    rec.update({
                        "lam": args.lam, "ev_ops": [q.get("ops") for q in qs], "ev_skip": [q.get("ev_skip") for q in qs],
                        "ev_estar": [None if q.get("ev") is None else len(q["ev"]["estar"]) for q in qs],
                        "ev_q": [None if q.get("ev_rec") is None else round(q["ev_rec"]["loss"], 6) for q in qs],
                        "ev_branches": [None if q.get("ev_rec") is None else
                                        [{k: (round(v, 6) if isinstance(v, float) else v) for k, v in b.items()}
                                         for b in q["ev_rec"]["branches"]] for q in qs],
                        "loss_total_opt": stats["loss_opt"] + rec.get("ev_loss_opt", 0.0),
                        "gnorm_grpo": gn_grpo, "gnorm_ev": gn_ev, "cos_grpo_ev": cos_ge,
                        "dro_q": (None if dro is None else {g: round(v, 6) for g, v in dro.weights().items()}),
                        "dro_events": dro_events, "n_dro_updates": n_dro_updates,
                        "n_ev_done_total": n_ev_done, "n_ev_skipped_total": n_ev_skipped,
                        "sec_ev": round(t_ev, 3),
                        "gpu_mem_grpo_gb": (round(mem_grpo / 2 ** 30, 2) if mem_grpo is not None else None),
                        "gpu_mem_ev_gb": (round(mem_ev / 2 ** 30, 2) if mem_ev is not None else None),
                    })
                _append_jsonl(trace_path, rec)
                msg = (f"  step={si + 1}/{len(steps)} R={rec['mean_reward']:.3f} IoU={rec['mean_iou']:.3f} "
                       f"fmt={rec['format_rate']:.3f} KL={kl_mean:.4f} loss={rec['loss']:.4f} gnorm={gnorm:.3f} "
                       f"lr={lr_used:.2e} {rec['sec_step']:.1f}s")
                if use_ev and rec.get("ev_n"):
                    f6 = lambda x: "na" if x is None else f"{x:.4f}"   # noqa: E731
                    msg += (f" | ev n={rec['ev_n']} L={f6(rec['ev_loss_mean'])} m={f6(rec['ev_margin_mean'])} "
                            f"dE={f6(rec['ev_drop_e_tok_mean'])} dO={f6(rec['ev_drop_rand_tok_mean'])}"
                            f"/base {f6(rec['ev_drop_rand_base_tok_mean'])} bound={f6(rec['ev_hinge_active_frac'])}")
                print(msg, flush=True)
                del qs
                if args.save_every and (si + 1) % args.save_every == 0:
                    save_state(si + 1)
                    print(f"  [ckpt] step={si + 1} -> {args.out}", flush=True)
            finally:
                step_done = si + 1     # skipped steps are consumed, not retried
    finally:
        pref.close()

    save_state(step_done)
    ad = os.path.join(args.out, "adapter_model.safetensors")
    ad_sha = sha256_file(ad)[:16] if os.path.isfile(ad) else None
    with open(os.path.join(args.out, "DONE.txt"), "w", encoding="utf-8") as f:
        f.write(f"step={step_done}\nutc={time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\nadapter_sha16={ad_sha}\n")
    manifest.update({"status": "done", "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                     "optimizer_steps_done": step_done, "questions_done": n_q_done, "questions_skipped": n_skipped,
                     "questions_degenerate_evidence": n_method_degenerate, "first_step_kl": kl_first,
                     "evidence_done": n_ev_done, "evidence_skipped": n_ev_skipped,
                     "evidence_skip_reasons": dict(ev_skip_reasons), "groupdro_updates": n_dro_updates,
                     "groupdro_final_q": (None if dro is None else dro.weights()),
                     "elapsed_seconds": time.time() - t0, "adapter_sha16": ad_sha})
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, sort_keys=True, ensure_ascii=False, default=str)
    print(f"[done] adapter={args.out} sha16={ad_sha} steps={step_done}/{len(steps)} questions={n_q_done} "
          f"skipped={n_skipped} evidence={n_ev_done} (skipped {n_ev_skipped}) dro_updates={n_dro_updates}", flush=True)


if __name__ == "__main__":
    main()
