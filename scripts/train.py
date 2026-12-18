"""Train a LoRA adapter with the placebo-controlled objective (Section 4), or the SFT baseline.

    python scripts/train.py --config configs/qwen7b-pc-a05-s0.yaml --out runs/qwen7b-pc
    python scripts/train.py --config configs/qwen7b-sft-s0.yaml --out runs/qwen7b-sft

Every flag of the config can be overridden on the command line. One optimizer step averages ``--accum`` pairs;
each pair uses two edits chosen by the schedule (least-used valid edit first). Outputs in ``--out``: the adapter,
``schedule.jsonl``, ``manifest.json``, ``train_state.json``, ``q_trace.jsonl`` (Group-DRO weights per step),
``train_videos.txt`` and ``resume_state.pt``.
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

from evidence_audit.cli import parse_with_config, require  # noqa: E402
from evidence_audit.data import DATA_IDS, VideoConfig, charades_video_dir, decode_video  # noqa: E402
from evidence_audit.edits import HELD_OUT_EDITS, TRAIN_EDITS, training_evidence_frames  # noqa: E402
from evidence_audit.models import (ANSWER_STYLES, PROMPTS, add_lora, answer_logprob, answer_text,  # noqa: E402
                                   load_base_model)
from evidence_audit.objective import (SOFTPLUS0_PIN, GroupDRO, ObjectiveConfig, aggregation_weights,  # noqa: E402
                                      build_edit_plan, build_schedule, dro_update, evidence_backward, parse_edits,
                                      select_groups, separation_stats)

TRAINER_NAME = "evidence_audit/train"


def build_argparser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pairs", default=os.path.join(DATA_IDS, "training_pairs_pool_8434.jsonl"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--model", default=None, help="base model (hub id or folder)")
    ap.add_argument("--video-dir", default=None, help="Charades videos (default: $DATA_ROOT/data/charades_sta/Charades_v1_480)")
    ap.add_argument("--objective", default=None, choices=["mean", "groupdro"])
    ap.add_argument("--ops", default="swap,mask,blur,tshift,shuffle")
    ap.add_argument("--ops-per-example", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--query-group-key", default="query_group")
    ap.add_argument("--group-scheme", default="product", choices=["product", "validity"])
    ap.add_argument("--min-group-exposure", type=int, default=20,
                    help="if any product group is used fewer times in the schedule, use the validity groups")
    ap.add_argument("--expected-schedule-fingerprint", default=None)
    ap.add_argument("--plan-only", action="store_true", help="write the schedule and manifest, then stop")
    ap.add_argument("--fps", type=float, default=2.0)
    ap.add_argument("--total-pixels", type=int, default=3584 * 28 * 28)
    ap.add_argument("--min-pixels", type=int, default=16 * 28 * 28)
    ap.add_argument("--max-frames", type=int, default=768)
    ap.add_argument("--prompt-style", choices=sorted(PROMPTS), default="timer1_default")
    ap.add_argument("--answer-style", choices=list(ANSWER_STYLES), default="timer1")
    ap.add_argument("--image-patch-size", type=int, default=14, help="14 for Qwen2.5-VL bases, 16 for Qwen3-VL")
    ap.add_argument("--text-first", action="store_true", help="text before the video in the user message")

    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--npole", action="store_true", help="placebo contrast (and the placebo forward passes)")
    ap.add_argument("--npole-symmetric", action="store_true")
    ap.add_argument("--rand-hinge", type=float, default=0.0, help="weight h of the placebo bound (needs --npole)")
    ap.add_argument("--rand-ratio", type=float, default=1.25, help="bound: allowed multiple of the base placebo drop")
    ap.add_argument("--rand-slack", type=float, default=0.10, help="bound: slack in nats per token")
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--save-every", type=int, default=25)
    ap.add_argument("--resume", action="store_true", help="resume from --out/resume_state.pt if present")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--mp-max-mem", type=float, default=0.0,
                    help="if >0, split the model over all visible GPUs with this many GiB each")
    ap.add_argument("--r", type=int, default=16, help="LoRA rank (alpha = 2r)")
    ap.add_argument("--init-adapter", default=None, help="start LoRA from this adapter folder")

    ap.add_argument("--dro-eta", type=float, default=0.05)
    ap.add_argument("--dro-ema-decay", type=float, default=0.9)
    ap.add_argument("--dro-update-clip", type=float, default=5.0)
    ap.add_argument("--dro-group-standardize", action="store_true",
                    help="each group's loss relative to its own running mean")
    ap.add_argument("--separation-check-step", type=int, default=40,
                    help="at this optimizer step, stop if the group losses have not separated; 0 = off")
    ap.add_argument("--min-group-loss-spread", type=float, default=0.01)
    return ap


# ============================================================================ model
def load_init_adapter(model, path):
    """Load a finished adapter into the fresh LoRA; stop on unexpected or missing keys or an all-zero lora_B."""
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    sd = load_file(os.path.join(path, "adapter_model.safetensors"))
    res = set_peft_model_state_dict(model, sd)
    unexp = list(getattr(res, "unexpected_keys", []) or [])
    want = {k for k, _ in model.named_parameters() if "lora_" in k}
    got = {k if k in want else k.replace(".weight", ".default.weight") for k in sd}
    missing = sorted(want - got)
    bn = sum(float(p.detach().float().norm() ** 2) for k, p in model.named_parameters() if "lora_B" in k) ** 0.5
    print(f"[init-adapter] {path} keys={len(sd)} unexpected={len(unexp)} missing={len(missing)} lora_B_norm={bn:.4f}",
          flush=True)
    if unexp or missing or not (bn > 0):
        raise SystemExit(f"[init-adapter] ABORT unexpected={unexp[:3]} missing={missing[:3]} lora_B_norm={bn}")


# ============================================================================ one training pair
def train_pair(model, proc, ex, *, epoch, row_index, ops, dro, device, args, group_names, video_dir, video_cfg, cfg):
    """Decode the pair's video and donor, build the edits, run the forward passes and accumulate gradients."""
    frames, times, _dur, sfps = decode_video(os.path.join(video_dir, str(ex["video"])), video_cfg)
    training_evidence_frames(times, float(ex["gs"]), float(ex["ge"]), len(frames))   # degenerate -> ValueError
    donor_frames, _, _, _ = decode_video(os.path.join(video_dir, str(ex["distractor"])), video_cfg)
    completion = answer_text(float(ex["gs"]), float(ex["ge"]), args.answer_style)
    prompt_text = PROMPTS[args.prompt_style].format(str(ex["caption"]))
    plan = build_edit_plan(ex, frames, times, sfps, donor_frames, ops, seed=args.seed, epoch=epoch,
                           row_index=row_index, placebo=cfg.placebo, answer=completion, prompt=prompt_text)
    cache: dict = {}

    def score(fr):
        return answer_logprob(model, proc, fr, sfps, prompt_text, completion, device, cache, args.text_first)

    agg = aggregation_weights([group_names[op] for op in ops], objective=args.objective, dro=dro)
    return evidence_backward(score, model, plan, group_names=group_names, aggregation=agg, cfg=cfg,
                             grad_scale=1.0 / args.accum)


# ============================================================================ main
def main(argv=None) -> None:
    ap = build_argparser()
    args = parse_with_config(ap, argv, "train")
    require(ap, args, "out", "model", "objective")
    if args.accum <= 0:
        ap.error("--accum must be positive")
    if args.ops_per_example != 2:
        ap.error("the objective uses two edits per pair (--ops-per-example 2)")
    if args.beta <= 0 or args.lr <= 0 or args.alpha < 0:
        ap.error("require beta>0, lr>0, alpha>=0")
    if args.rand_hinge < 0 or args.rand_ratio <= 0 or args.rand_slack < 0:
        ap.error("require rand_hinge>=0, rand_ratio>0, rand_slack>=0")
    if args.rand_hinge > 0 and not args.npole:
        ap.error("--rand-hinge needs --npole (the bound uses the placebo forward pass)")
    import torch

    requested_ops = parse_edits(args.ops)
    video_dir = args.video_dir or charades_video_dir()
    video_cfg = VideoConfig(fps=args.fps, total_pixels=args.total_pixels, min_pixels=args.min_pixels,
                            max_frames=args.max_frames, image_patch_size=args.image_patch_size)
    cfg = ObjectiveConfig(alpha=args.alpha, beta=args.beta, placebo=bool(args.npole),
                          placebo_symmetric=bool(args.npole_symmetric), bound_weight=args.rand_hinge,
                          bound_ratio=args.rand_ratio, bound_slack=args.rand_slack)

    rows = [json.loads(line) for line in open(args.pairs, encoding="utf-8") if line.strip()]
    if args.limit is not None:
        rows = rows[: args.limit]
    schedule = build_schedule(rows, epochs=args.epochs, requested_ops=requested_ops,
                              ops_per_example=args.ops_per_example, seed=args.seed,
                              query_group_key=args.query_group_key)
    if not schedule.items:
        raise ValueError("schedule is empty; check valid_ops coverage")
    if args.expected_schedule_fingerprint and args.expected_schedule_fingerprint != schedule.fingerprint:
        raise ValueError(f"schedule fingerprint mismatch: expected={args.expected_schedule_fingerprint} "
                         f"actual={schedule.fingerprint}")

    # groups are decided on the schedule alone, before any training signal
    grp = select_groups(rows, schedule, scheme=args.group_scheme, min_exposure=args.min_group_exposure,
                        ops=requested_ops, query_group_key=args.query_group_key)
    scheme, fallback, exposure_groups = grp["scheme"], grp["fallback"], grp["exposure"]
    if fallback:
        print(f"[group-gate] product scheme group starvation {fallback['starved_groups']} -> validity scheme", flush=True)
    group_names_by_row = grp["names_by_row"]
    all_groups = grp["groups"]           # only groups that are actually scheduled

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "schedule.jsonl"), "w", encoding="utf-8") as f:
        for item in schedule.items:
            f.write(json.dumps(item.as_dict(), sort_keys=True) + "\n")
    train_videos = sorted({str(r["video"]) for r in rows})
    manifest = {
        "trainer": TRAINER_NAME,
        "objective": args.objective,
        "group_scheme": scheme,
        "group_scheme_requested": args.group_scheme,
        "group_scheme_fallback": fallback,
        "groups": all_groups,
        "group_exposure_selected": exposure_groups,
        "group_exposure_product": grp["exposure_product"],
        "group_exposure_validity": grp["exposure_validity"],
        "schedule": schedule.as_summary(),
        "training_edits": list(TRAIN_EDITS),
        "held_out_edits_never_trained": list(HELD_OUT_EDITS),
        "forward_passes_per_pair": 2 + 2 * args.ops_per_example + (2 * args.ops_per_example if args.npole else 0),
        "groupdro_update_timing": "end of each optimizer step; the weights used lag one step",
        "train_video_count": len(train_videos),
        "train_video_sha256": hashlib.sha256("\n".join(train_videos).encode()).hexdigest(),
        "pairs_sha256": hashlib.sha256(open(args.pairs, "rb").read()).hexdigest(),
        "args": vars(args),
    }
    with open(os.path.join(args.out, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, sort_keys=True, ensure_ascii=False)
    with open(os.path.join(args.out, "train_videos.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(train_videos) + "\n")
    print(f"[schedule] examples={len(schedule.items)} fingerprint={schedule.fingerprint} "
          f"op_exposure={schedule.exposure} skipped={schedule.skipped_too_few_valid}", flush=True)
    print(f"[groups] scheme={scheme} n={len(all_groups)} exposure={exposure_groups}", flush=True)
    if schedule.rows_with_query_group == 0:
        raise ValueError("no row carries a query group; use data_ids/training_pairs_pool_8434.jsonl")
    if args.plan_only:
        print(f"[plan-only] wrote schedule and manifest to {args.out}", flush=True)
        return

    device = args.gpu
    torch.cuda.set_device(device)
    if args.mp_max_mem > 0:
        _dm = "auto"; _mm = {i: f"{args.mp_max_mem}GiB" for i in range(torch.cuda.device_count())}
    else:
        _dm = {"": device}; _mm = None
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    proc, model = load_base_model(args.model, device_map=_dm, max_memory=_mm)
    model = add_lora(model, args.r)
    if args.init_adapter:
        load_init_adapter(model, args.init_adapter)
    model.print_trainable_parameters()
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model.train()

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr)
    dro = (GroupDRO(all_groups, eta=args.dro_eta, ema_decay=args.dro_ema_decay, update_clip=args.dro_update_clip)
           if args.objective == "groupdro" else None)

    st = {"step": 0, "committed": 0, "cur_pos": -1, "window_loss": 0.0, "window_examples": 0}
    resume_pos = 0
    committed_positions: list = []
    micro_pos: list = []
    micro_records: list = []
    grp_count = defaultdict(int)
    grp_loss_sum = defaultdict(float)
    grp_margin_sum = defaultdict(float)
    grp_run_mean = defaultdict(float)
    grp_run_n = defaultdict(int)
    completed_digest = hashlib.sha256()
    q_trace: list = []
    t0 = [time.time()]

    def ident():
        return {"alpha": args.alpha, "rand_hinge": args.rand_hinge, "seed": args.seed, "limit": args.limit,
                "text_first": bool(args.text_first), "image_patch_size": int(args.image_patch_size),
                "init_adapter": args.init_adapter, "model": args.model, "objective": args.objective,
                "schedule_fp": schedule.fingerprint}

    def save_state() -> None:
        model.save_pretrained(args.out)
        payload = {
            "trainer": TRAINER_NAME, "objective": args.objective, "group_scheme": scheme, "step": st["step"],
            "committed_examples": st["committed"], "planned_schedule": schedule.as_summary(),
            "completed_schedule_fingerprint": completed_digest.hexdigest(),
            "group_count": dict(grp_count),
            "group_mean_loss": {g: grp_loss_sum[g] / max(1, grp_count[g]) for g in grp_count},
            "group_mean_margin": {g: grp_margin_sum[g] / max(1, grp_count[g]) for g in grp_count},
            "groupdro": None if dro is None else dro.state_dict(),
            "elapsed_seconds": time.time() - t0[0], "args": vars(args),
        }
        with open(os.path.join(args.out, "train_state.json"), "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, sort_keys=True, ensure_ascii=False)
        with open(os.path.join(args.out, "q_trace.jsonl"), "w", encoding="utf-8") as f:
            for rec in q_trace:
                f.write(json.dumps(rec, sort_keys=True) + "\n")
        assert not micro_records, "save_state must be called at a clean micro-batch boundary"
        rs = {
            "step": st["step"], "committed": st["committed"], "pos_next": st["cur_pos"] + 1,
            "committed_positions": list(committed_positions), "opt": opt.state_dict(),
            "rng": {"torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all(),
                    "python": random.getstate(), "numpy": np.random.get_state()},
            "grp_count": dict(grp_count), "grp_loss_sum": dict(grp_loss_sum), "grp_margin_sum": dict(grp_margin_sum),
            "grp_run_mean": dict(grp_run_mean), "grp_run_n": dict(grp_run_n),
            "q_trace": list(q_trace), "elapsed": time.time() - t0[0],
            "groupdro": None if dro is None else dro.state_dict(), "ident": ident(),
        }
        tmp = os.path.join(args.out, "resume_state.pt.tmp")
        torch.save(rs, tmp)
        os.replace(tmp, os.path.join(args.out, "resume_state.pt"))

    def optimizer_step() -> None:
        nonlocal micro_records, micro_pos
        if not micro_records:
            return
        snapshot = list(micro_records)
        actual_micro = len(micro_records)
        if actual_micro < args.accum:          # a short last batch is scaled to a full one
            correction = args.accum / actual_micro
            for param in params:
                if param.grad is not None:
                    param.grad.mul_(correction)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if dro is not None:
            dro_update(dro, [rec for _, rec in micro_records], grp_run_mean, grp_run_n, bool(args.dro_group_standardize))

        st["step"] += 1
        committed_positions.extend(micro_pos)
        micro_pos = []
        for item, record in micro_records:
            st["committed"] += 1
            st["window_examples"] += 1
            st["window_loss"] += float(record["loss"])
            completed_digest.update((json.dumps(item.as_dict(), sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8"))
            for g, value in record["group_losses"].items():
                grp_count[g] += 1
                grp_loss_sum[g] += float(value)
                grp_margin_sum[g] += float(record["group_margins"][g])
        micro_records = []

        # q is only interpretable when the group losses separate (all margins near zero pin every
        # group loss at 2 softplus(0) and leave q uniform whatever the grouping)
        sep = separation_stats([rec for _, rec in snapshot], SOFTPLUS0_PIN)
        step = st["step"]
        if dro is not None:
            q = dro.weights()
            uniform = 1.0 / max(1, len(q))
            q_trace.append({"step": step, "committed": st["committed"], "q": q,
                            "max_abs_dev_from_uniform": max(abs(v - uniform) for v in q.values()),
                            "separation": sep, "elapsed": round(time.time() - t0[0], 1)})
            if step == args.separation_check_step and sep is not None:
                if sep["group_loss_spread"] < args.min_group_loss_spread:
                    print(f"\n[separation-abort] step={step} group loss range {sep['group_loss_spread']:.6f} "
                          f"< --min-group-loss-spread {args.min_group_loss_spread}; group means within "
                          f"{sep['softplus0_pin']:.6f} of 2 softplus(0)={SOFTPLUS0_PIN:.5f}. The margins are still "
                          f"near zero, so q cannot move. Train longer, raise the learning rate or start from a "
                          f"trained adapter.\n", flush=True)
                    save_state()
                    raise SystemExit(7)
                print(f"[separation-ok] step={step} spread={sep['group_loss_spread']:.6f} "
                      f"ratio={sep['separation_ratio']}", flush=True)
        if step % 5 == 0:
            if dro is None:
                q_text = ""
            else:
                q = dro.weights()
                uniform = 1.0 / max(1, len(q))
                dev = max(abs(v - uniform) for v in q.values())
                top = sorted(q.items(), key=lambda kv: -kv[1])[:3]
                q_text = f" qdev={dev:.4f} top={[(g, round(v, 4)) for g, v in top]}"
            print(f"  step={step} committed={st['committed']}/{len(schedule.items)} "
                  f"loss={st['window_loss'] / max(1, st['window_examples']):.4f}{q_text} "
                  f"elapsed={time.time() - t0[0]:.0f}s", flush=True)
            st["window_loss"] = 0.0
            st["window_examples"] = 0
        if args.save_every and step % args.save_every == 0:
            save_state()
            print(f"  [ckpt] step={step} -> {args.out}", flush=True)

    rs_path = os.path.join(args.out, "resume_state.pt")
    if args.resume and os.path.isfile(rs_path):
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file
        rs = torch.load(rs_path, map_location="cpu", weights_only=False)
        if rs["ident"] != ident():
            raise SystemExit("[resume-abort] ident mismatch: ckpt=%r now=%r" % (rs["ident"], ident()))
        set_peft_model_state_dict(model, load_file(os.path.join(args.out, "adapter_model.safetensors")))
        opt.load_state_dict(rs["opt"])
        torch.set_rng_state(rs["rng"]["torch"]); torch.cuda.set_rng_state_all(rs["rng"]["cuda"])
        random.setstate(rs["rng"]["python"]); np.random.set_state(rs["rng"]["numpy"])
        st["step"] = int(rs["step"]); st["committed"] = int(rs["committed"]); resume_pos = int(rs["pos_next"])
        committed_positions[:] = list(rs["committed_positions"])
        for p in committed_positions:
            completed_digest.update((json.dumps(schedule.items[p].as_dict(), sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8"))
        grp_count.update(rs["grp_count"]); grp_loss_sum.update(rs["grp_loss_sum"]); grp_margin_sum.update(rs["grp_margin_sum"])
        grp_run_mean.update(rs["grp_run_mean"]); grp_run_n.update(rs["grp_run_n"])
        q_trace[:] = list(rs["q_trace"]); t0[0] = time.time() - float(rs["elapsed"])
        if dro is not None and rs["groupdro"] is not None:
            dro.load_state_dict(rs["groupdro"])
        print("[resume] step=%d committed=%d/%d pos_next=%d" % (st["step"], st["committed"], len(schedule.items),
                                                               resume_pos), flush=True)
    elif args.resume:
        print("[resume] no resume_state.pt -> fresh start", flush=True)
    print(f"[train] objective={args.objective} scheme={scheme} ops={requested_ops} k={args.ops_per_example} "
          f"placebo={args.npole} alpha={args.alpha} accum={args.accum} standardize={args.dro_group_standardize}",
          flush=True)
    for cur_pos, item in enumerate(schedule.items):
        st["cur_pos"] = cur_pos
        if cur_pos < resume_pos:
            continue
        ex = rows[item.row_index]
        try:
            record = train_pair(model, proc, ex, epoch=item.epoch, row_index=item.row_index, ops=item.ops, dro=dro,
                                device=device, args=args, group_names=group_names_by_row[item.row_index],
                                video_dir=video_dir, video_cfg=video_cfg, cfg=cfg)
            micro_records.append((item, record))
            micro_pos.append(cur_pos)
        except torch.cuda.OutOfMemoryError:
            opt.zero_grad(set_to_none=True)
            dropped = len(micro_records)
            micro_records = []
            micro_pos = []
            torch.cuda.empty_cache()
            print(f"  [oom] reset uncommitted batch ({dropped} rows); skip {ex.get('video')}", flush=True)
            continue
        except ValueError as exc:
            opt.zero_grad(set_to_none=True)
            dropped = len(micro_records)
            micro_records = []
            micro_pos = []
            print(f"  [skip] reset uncommitted batch ({dropped} rows); {ex.get('video')} {exc}", flush=True)
            continue
        if len(micro_records) == args.accum:
            optimizer_step()

    optimizer_step()
    save_state()
    print(f"[done] adapter={args.out} committed={st['committed']}/{len(schedule.items)} "
          f"planned_fingerprint={schedule.fingerprint} completed_fingerprint={completed_digest.hexdigest()} "
          f"elapsed={time.time() - t0[0]:.0f}s", flush=True)


if __name__ == "__main__":
    main()
