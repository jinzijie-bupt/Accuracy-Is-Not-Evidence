"""The placebo-controlled objective and the IoU-GRPO loss it is combined with.

For one training pair and one edit (Section 4 of the paper), with c, e, n the log-likelihood sums of the annotated
answer under the clean video, the evidence edit and the placebo edit, and c0, e0, n0 the same under the frozen base:

    L_op = softplus(-beta[(c-c0)-(e-e0)])                       evidence margin
         + softplus(-beta[(n-n0)-(e-e0)])                       placebo contrast
         + h * relu((c-n)/tok - (ratio*(c0-n0)/tok + slack))    placebo bound (ratio 1.25, slack 0.10)

    L = alpha * NLL_tokenmean(clean) + sum_op w_op L_op,

with w_op Group-DRO weights normalised over the pair's two edits. ``evidence_backward`` runs the forward passes in
a fixed order (clean, base clean, then per edit: evidence, base evidence, placebo, base placebo) and streams the
backward pass edit by edit through a detached copy of the clean score.

The second half of the file holds the pure pieces of IoU-GRPO (rewards, group advantages, k3 KL, loss
aggregation, sampling seeds and learning-rate warm-up).
"""
from __future__ import annotations

import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, Mapping, MutableMapping, Sequence

import numpy as np

from .edits import (HELD_OUT_EDITS, TRAIN_EDITS, keyed_rng, stable_tiebreak, train_edit,
                    train_placebo_frames, training_evidence_frames)

TEMPORAL_QUERY_GROUPS = frozenset({"temporal_order", "state_change"})
SOFTPLUS0_PIN = 2.0 * float(np.log(2.0))   # every edit loss sits here when all margins are zero
assert not (set(TRAIN_EDITS) & set(HELD_OUT_EDITS))


# ============================================================================ which edits a pair may use
def parse_edits(value: str | Sequence[str]) -> list[str]:
    raw = value.split(",") if isinstance(value, str) else value
    ops = list(dict.fromkeys(str(x).strip() for x in raw if str(x).strip()))
    banned = [op for op in ops if op in HELD_OUT_EDITS]
    if banned:
        raise ValueError(f"held-out edits are never trained: {banned}")
    unknown = [op for op in ops if op not in TRAIN_EDITS]
    if unknown:
        raise ValueError(f"unsupported training edits {unknown}; supported={list(TRAIN_EDITS)}")
    if not ops:
        raise ValueError("at least one edit is required")
    return ops


def edits_with_causal_label(row: Mapping[str, object], requested: Sequence[str], *,
                            query_group_key: str = "query_group") -> list[str]:
    """Edits with a valid label for this query: shuffle/reverse only when the order of frames is meaningful."""
    explicit = row.get("valid_ops")
    allowed = set(str(x) for x in explicit) if explicit is not None else set(requested)
    group = str(row.get(query_group_key, "generic_action"))
    temporal_valid = bool(row.get("shuffle_valid", False)) or group in TEMPORAL_QUERY_GROUPS
    out: list[str] = []
    for op in requested:
        if op not in allowed:
            continue
        if op in {"shuffle", "reverse"} and not temporal_valid:
            continue
        out.append(op)
    return out


def valid_edits(row: Mapping[str, object], requested: Sequence[str], *, query_group_key: str) -> list[str]:
    """``edits_with_causal_label`` plus: shuffle needs at least two evidence frames."""
    ops = edits_with_causal_label(dict(row), requested, query_group_key=query_group_key)
    n_estar = int(row.get("n_estar", len(row.get("estar", []) or [])))
    if n_estar < 2:
        ops = [op for op in ops if op not in ("shuffle", "reverse")]
    return ops


def group_of(row: Mapping[str, object], op: str, *, scheme: str, query_group_key: str) -> str:
    if scheme == "product":
        return f"{str(row.get(query_group_key, 'generic_action'))}/{op}"
    if scheme == "validity":
        temporal = bool(row.get("shuffle_valid", False)) or str(
            row.get(query_group_key, "generic_action")
        ) in TEMPORAL_QUERY_GROUPS
        return f"{'tvalid' if temporal else 'tinvalid'}/{op}"
    raise ValueError(f"unknown group scheme: {scheme}")


# ============================================================================ schedule
@dataclass(frozen=True)
class ScheduleItem:
    epoch: int
    row_index: int
    ops: tuple[str, ...]

    def as_dict(self) -> dict[str, object]:
        return {"epoch": self.epoch, "row_index": self.row_index, "ops": list(self.ops)}


@dataclass(frozen=True)
class Schedule:
    items: tuple[ScheduleItem, ...]
    fingerprint: str
    exposure: dict[str, int]
    skipped_too_few_valid: int
    rows_with_explicit_validity: int
    rows_with_query_group: int

    def as_summary(self) -> dict[str, object]:
        return {
            "examples": len(self.items),
            "fingerprint": self.fingerprint,
            "operator_exposure": dict(self.exposure),
            "skipped_too_few_valid": self.skipped_too_few_valid,
            "rows_with_explicit_validity": self.rows_with_explicit_validity,
            "rows_with_query_group": self.rows_with_query_group,
        }


def build_schedule(rows: Sequence[Mapping[str, object]], *, epochs: int, requested_ops: Sequence[str],
                   ops_per_example: int, seed: int, query_group_key: str = "query_group") -> Schedule:
    """Pair order and edits: rows shuffled with seed 1234+epoch+1000*seed, least-used valid edits first,
    ties broken by a hash. The fingerprint is the sha256 of the item list."""
    requested = parse_edits(requested_ops)
    if epochs <= 0:
        raise ValueError("epochs must be positive")
    if not 1 <= ops_per_example <= len(requested):
        raise ValueError("ops_per_example must be in [1, len(requested_ops)]")

    exposure: Counter[str] = Counter({op: 0 for op in requested})
    items: list[ScheduleItem] = []
    skipped = 0
    for epoch in range(epochs):
        order = list(range(len(rows)))
        random.Random(1234 + epoch + 1000 * seed).shuffle(order)
        for row_index in order:
            valid = valid_edits(rows[row_index], requested, query_group_key=query_group_key)
            if len(valid) < ops_per_example:
                skipped += 1
                continue
            ranked = sorted(valid, key=lambda op: (exposure[op], stable_tiebreak(seed, epoch, row_index, op)))
            chosen = tuple(ranked[:ops_per_example])
            exposure.update(chosen)
            items.append(ScheduleItem(epoch, row_index, chosen))

    digest = hashlib.sha256()
    for item in items:
        digest.update((json.dumps(item.as_dict(), sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8"))
    return Schedule(
        items=tuple(items),
        fingerprint=digest.hexdigest(),
        exposure={op: int(exposure[op]) for op in requested},
        skipped_too_few_valid=skipped,
        rows_with_explicit_validity=sum(1 for r in rows if "valid_ops" in r),
        rows_with_query_group=sum(1 for r in rows if query_group_key in r),
    )


def group_exposure(schedule: Schedule, rows: Sequence[Mapping[str, object]], *, scheme: str,
                   query_group_key: str = "query_group") -> dict[str, int]:
    c: Counter[str] = Counter()
    for item in schedule.items:
        row = rows[item.row_index]
        for op in item.ops:
            c[group_of(row, op, scheme=scheme, query_group_key=query_group_key)] += 1
    return dict(sorted(c.items(), key=lambda kv: -kv[1]))


def select_groups(rows, schedule: Schedule, *, scheme: str = "product", min_exposure: int = 20, ops,
                  query_group_key: str = "query_group") -> dict:
    """Group-DRO groups. The product scheme (query group x edit) falls back to the validity scheme (whether the
    order of frames is meaningful x edit) when any product group is used fewer than ``min_exposure`` times in the
    schedule. With the paper's 2,400 pairs this gives nine groups."""
    exposure_product = group_exposure(schedule, rows, scheme="product", query_group_key=query_group_key)
    exposure_validity = group_exposure(schedule, rows, scheme="validity", query_group_key=query_group_key)
    fallback = None
    if scheme == "product" and exposure_product and min(exposure_product.values()) < min_exposure:
        starved = {g: n for g, n in exposure_product.items() if n < min_exposure}
        fallback = {"from": "product", "to": "validity",
                    "rule": f"min product-group exposure < --min-group-exposure({min_exposure})",
                    "starved_groups": starved, "evaluated_on": "schedule only (no training signal observed)"}
        scheme = "validity"
    exposure_groups = exposure_product if scheme == "product" else exposure_validity
    names_by_row = [{op: group_of(r, op, scheme=scheme, query_group_key=query_group_key) for op in ops}
                    for r in rows]
    return {"scheme": scheme, "fallback": fallback, "exposure": exposure_groups,
            "exposure_product": exposure_product, "exposure_validity": exposure_validity,
            "groups": sorted(exposure_groups.keys()), "names_by_row": names_by_row}


# ============================================================================ Group-DRO
class GroupDRO:
    """Exponentiated-gradient Group-DRO weights (step size eta, EMA of group losses, clipped signal)."""

    def __init__(self, groups: Iterable[str], *, eta: float = 0.05, ema_decay: float = 0.9,
                 update_clip: float = 5.0) -> None:
        groups = tuple(dict.fromkeys(str(g) for g in groups))
        if not groups:
            raise ValueError("GroupDRO requires at least one group")
        self.groups = groups
        self.eta = float(eta)
        self.ema_decay = float(ema_decay)
        self.update_clip = float(update_clip)
        self.log_q: Dict[str, float] = {g: -math.log(len(groups)) for g in groups}
        self.loss_ema: Dict[str, float | None] = {g: None for g in groups}

    def weights(self) -> Dict[str, float]:
        m = max(self.log_q.values())
        z = sum(math.exp(v - m) for v in self.log_q.values())
        return {g: math.exp(v - m) / z for g, v in self.log_q.items()}

    def update(self, losses) -> None:
        seen = [g for g in losses if g in self.log_q]
        if not seen:
            return
        for g in seen:
            value = float(losses[g].detach().float().mean().cpu())
            old = self.loss_ema[g]
            self.loss_ema[g] = value if old is None else self.ema_decay * old + (1 - self.ema_decay) * value
        available = [float(v) for v in self.loss_ema.values() if v is not None]
        center = sum(available) / len(available)
        for g in seen:
            signal = max(-self.update_clip, min(self.update_clip, float(self.loss_ema[g]) - center))
            self.log_q[g] += self.eta * signal
        shift = max(self.log_q.values())
        for g in self.log_q:
            self.log_q[g] -= shift

    def state_dict(self) -> Dict[str, object]:
        return {"groups": list(self.groups), "eta": self.eta, "ema_decay": self.ema_decay,
                "update_clip": self.update_clip, "log_q": dict(self.log_q), "loss_ema": dict(self.loss_ema)}

    def load_state_dict(self, state: MutableMapping[str, object]) -> None:
        if tuple(state["groups"]) != self.groups:
            raise ValueError("GroupDRO group list mismatch")
        self.log_q = {g: float(v) for g, v in dict(state["log_q"]).items()}
        self.loss_ema = {g: (None if v is None else float(v)) for g, v in dict(state["loss_ema"]).items()}


def aggregation_weights(sampled_groups: Sequence[str], *, objective: str, dro: GroupDRO | None = None) -> dict:
    """Weights of the pair's edits: uniform ("mean") or Group-DRO weights renormalised over the sampled groups."""
    groups = list(dict.fromkeys(sampled_groups))
    if not groups:
        raise ValueError("sampled_groups cannot be empty")
    if len(groups) != len(sampled_groups):
        raise ValueError("sampled_groups must be unique")
    if objective == "mean":
        return {g: 1.0 / len(groups) for g in groups}
    if objective != "groupdro":
        raise ValueError(f"unknown objective: {objective}")
    if dro is None:
        raise ValueError("groupdro objective requires a GroupDRO state")
    q = dro.weights()
    missing = [g for g in groups if g not in q]
    if missing:
        raise ValueError(f"unregistered GroupDRO groups: {missing}")
    denom = sum(q[g] for g in groups)
    return {g: q[g] / denom for g in groups}


def dro_update(dro, records, run_mean, run_n, standardize: bool) -> dict:
    """One Group-DRO update from a window of per-pair records; with ``standardize`` each group's mean loss is
    taken relative to that group's running mean."""
    import torch
    grouped = defaultdict(list)
    for record in records:
        for g, value in record["group_losses"].items():
            grouped[g].append(float(value))
    signal = {}
    for g, values in grouped.items():
        raw = sum(values) / len(values)
        if standardize:
            n = run_n[g]
            mu = run_mean[g]
            centered = raw - mu if n > 0 else 0.0
            run_mean[g] = raw if n == 0 else mu + (raw - mu) / (n + 1)
            run_n[g] = n + 1
            signal[g] = torch.tensor(centered, dtype=torch.float32)
        else:
            signal[g] = torch.tensor(raw, dtype=torch.float32)
    dro.update(signal)
    return {g: float(v) for g, v in signal.items()}


def separation_stats(records, softplus0_pin: float = SOFTPLUS0_PIN):
    """Spread of the group losses in a window (q is only interpretable when the groups separate)."""
    window_groups = defaultdict(list)
    for record in records:
        for g, value in record["group_losses"].items():
            window_groups[g].append(float(value))
    if len(window_groups) < 2:
        return None
    means = {g: sum(v) / len(v) for g, v in window_groups.items()}
    spread = max(means.values()) - min(means.values())
    within = float(np.mean([np.std(v) for v in window_groups.values() if len(v) > 1] or [0.0]))
    return {"group_loss_spread": round(spread, 6), "within_group_sd": round(within, 6),
            "separation_ratio": round(spread / within, 4) if within > 1e-12 else None,
            "softplus0_pin": round(abs(float(np.mean(list(means.values()))) - softplus0_pin), 6)}


# ============================================================================ the per-pair loss
@dataclass
class ObjectiveConfig:
    """Constants of the objective. Defaults are the paper's (main model: alpha 0.5).
    SFT is alpha 1, beta 1e-9, placebo=False, bound_weight 0 with uniform weights."""
    alpha: float = 0.5
    beta: float = 0.1
    placebo: bool = True              # placebo contrast and placebo forward passes
    placebo_symmetric: bool = False   # contrast (c-c0)-(n-n0) instead of (n-n0)-(e-e0)
    bound_weight: float = 1.0         # h; 0 switches the bound off
    bound_ratio: float = 1.25
    bound_slack: float = 0.10


def backward_with_clean_proxy(clean_score, loss_builder: Callable, *, weight: float):
    """Backpropagate one edit's loss through a detached copy of the clean score; returns (loss, d loss / d clean).
    The caller adds the returned derivative and backpropagates the real clean score once."""
    if clean_score.numel() != 1:
        raise ValueError("clean_score must be scalar")
    proxy = clean_score.detach().clone().requires_grad_(True)
    loss = loss_builder(proxy)
    if loss.numel() != 1:
        raise ValueError("operator loss must be scalar")
    (float(weight) * loss).backward()
    if proxy.grad is None:
        raise RuntimeError("loss_builder did not depend on the clean proxy")
    return loss.detach(), proxy.grad.detach().clone()


def edit_loss(clean_proxy, ref_clean, edited, ref_edited, placebo, ref_placebo, clean_tokens, cfg: ObjectiveConfig):
    """L_op for one edit (evidence margin + placebo contrast + placebo bound)."""
    import torch.nn.functional as F
    margin = cfg.beta * ((clean_proxy - ref_clean) - (edited - ref_edited))
    value = F.softplus(-margin)
    if cfg.placebo:
        assert placebo is not None and ref_placebo is not None
        if cfg.placebo_symmetric:
            margin_n = cfg.beta * ((clean_proxy - ref_clean) - (placebo - ref_placebo))
        else:
            margin_n = cfg.beta * ((placebo - ref_placebo) - (edited - ref_edited))
        value = value + F.softplus(-margin_n)
        if cfg.bound_weight > 0:
            tok = float(max(1, clean_tokens))
            drop_rand_arm = (clean_proxy - placebo) / tok
            drop_rand_base = (ref_clean - ref_placebo) / tok
            excess = drop_rand_arm - (cfg.bound_ratio * drop_rand_base + cfg.bound_slack)
            value = value + cfg.bound_weight * F.relu(excess)
    return value


def build_edit_plan(pair: Mapping, frames, times, sample_fps, donor_frames, ops, *, seed, epoch, row_index,
                    placebo: bool, answer: str, prompt: str) -> dict:
    """CPU half of the per-pair objective: evidence frames, donor resize and every edited video, built before
    any forward pass. Raises ValueError for a degenerate evidence set or shuffle with fewer than two frames."""
    gs, ge = float(pair["gs"]), float(pair["ge"])
    estar = training_evidence_frames(times, gs, ge, len(frames))
    if donor_frames.shape[1:3] != frames.shape[1:3]:
        import cv2
        H, W = int(frames.shape[1]), int(frames.shape[2])
        donor_frames = np.stack([cv2.resize(np.ascontiguousarray(f), (W, H)) for f in donor_frames])
    edits = []
    for op in ops:
        op_rng = keyed_rng(seed, epoch, row_index, op, "shufperm")
        corrupt_e = train_edit(frames, estar, donor_frames, op, rng=op_rng)
        corrupt_n, nonev_idx = None, None
        if placebo:
            local_rng = keyed_rng(seed, epoch, row_index, op, "npole")
            nonev_idx = train_placebo_frames(estar, len(frames), local_rng)
            n_rng = keyed_rng(seed, epoch, row_index, op, "shufperm_n")
            corrupt_n = train_edit(frames, nonev_idx, donor_frames, op, rng=n_rng)
        edits.append({"op": op, "corrupt_e": corrupt_e, "corrupt_n": corrupt_n,
                      "nonev_idx": None if nonev_idx is None else [int(x) for x in nonev_idx]})
    return {"frames": frames, "sample_fps": float(sample_fps), "estar": [int(x) for x in estar],
            "completion": answer, "prompt_text": prompt, "edits": edits, "ops": list(ops)}


def evidence_backward(score, model, plan, *, group_names, aggregation, cfg: ObjectiveConfig, grad_scale: float) -> dict:
    """GPU half: forward passes, per-edit streamed backward, alpha SFT term, one clean backward.

    ``score(frames)`` returns (log-likelihood sum of the answer, number of answer tokens) under ``model``;
    the frozen base is ``model.disable_adapter()``. Gradients are accumulated with weight ``grad_scale``."""
    import torch
    clean_score, clean_tokens = score(plan["frames"])
    with torch.no_grad(), model.disable_adapter():
        ref_clean, _ = score(plan["frames"])

    clean_gradient = torch.zeros_like(clean_score)
    group_losses: dict = {}
    group_margins: dict = {}
    branches = []
    reported_total = 0.0
    tok = float(max(1, clean_tokens))
    for e in plan["edits"]:
        op = e["op"]
        g = group_names[op]
        corrupt_score, _ = score(e["corrupt_e"])
        with torch.no_grad(), model.disable_adapter():
            ref_corrupt, _ = score(e["corrupt_e"])
        nonevidence_score = None
        ref_nonevidence = None
        if cfg.placebo:
            nonevidence_score, _ = score(e["corrupt_n"])
            with torch.no_grad(), model.disable_adapter():
                ref_nonevidence, _ = score(e["corrupt_n"])

        def build_loss(clean_proxy, _e=corrupt_score, _re=ref_corrupt, _n=nonevidence_score, _rn=ref_nonevidence):
            return edit_loss(clean_proxy, ref_clean, _e, _re, _n, _rn, clean_tokens, cfg)

        weight = aggregation[g]
        detached_loss, proxy_gradient = backward_with_clean_proxy(clean_score, build_loss, weight=weight * grad_scale)
        clean_gradient = clean_gradient + proxy_gradient
        group_losses[g] = float(detached_loss.float().cpu())
        primary_margin = cfg.beta * ((clean_score.detach() - ref_clean) - (corrupt_score.detach() - ref_corrupt))
        group_margins[g] = float(primary_margin.float().cpu())
        reported_total += weight * group_losses[g]

        c, c0 = float(clean_score.detach().float()), float(ref_clean.float())
        s_e, s_e0 = float(corrupt_score.detach().float()), float(ref_corrupt.float())
        br = {"op": op, "group": g, "weight": float(weight), "loss": group_losses[g], "margin": group_margins[g],
              "drop_e_tok": (c - s_e) / tok, "drop_e_base_tok": (c0 - s_e0) / tok}
        if cfg.placebo:
            s_n, s_n0 = float(nonevidence_score.detach().float()), float(ref_nonevidence.float())
            if cfg.placebo_symmetric:
                m_n = cfg.beta * ((c - c0) - (s_n - s_n0))
            else:
                m_n = cfg.beta * ((s_n - s_n0) - (s_e - s_e0))
            d_ra, d_rb = (c - s_n) / tok, (c0 - s_n0) / tok
            exc = d_ra - (cfg.bound_ratio * d_rb + cfg.bound_slack)
            br.update({"margin_n": m_n, "drop_rand_tok": d_ra, "drop_rand_base_tok": d_rb,
                       "selectivity_tok": (c - s_e) / tok - d_ra, "hinge_excess": exc,
                       "hinge_active": bool(cfg.bound_weight > 0 and exc > 0)})
        branches.append(br)

    clean_nll = float((-clean_score.detach() / max(1, clean_tokens)).float().cpu())
    if cfg.alpha > 0:
        clean_gradient = clean_gradient + torch.full_like(clean_score, -cfg.alpha * grad_scale / max(1, clean_tokens))
        reported_total += cfg.alpha * clean_nll
    clean_score.backward(clean_gradient)
    return {"loss": reported_total, "clean_nll": clean_nll, "group_losses": group_losses,
            "group_margins": group_margins, "aggregation_weights": dict(aggregation), "branches": branches,
            "clean_tokens": int(clean_tokens), "grad_scale": float(grad_scale)}


# ============================================================================ IoU-GRPO
ADV_EPS = 1e-6
ADV_DDOF = 0
LOSS_TYPES = ("dapo", "bnpo", "grpo")
ADV_MODES = ("group_z", "center")


def overlap_iou(a, b) -> float:
    """Temporal IoU with union = len(a) + len(b) - intersection (the IoU of the GRPO reward)."""
    s, e = max(a[0], b[0]), min(a[1], b[1])
    inter = max(0.0, e - s)
    union = (a[1] - a[0]) + (b[1] - b[0]) - inter
    return inter / union if union > 0 else 0.0


def reward_one(text: str, gs: float, ge: float, dur: float, parse_fn):
    """Format reward (1 if an interval parses) plus IoU reward."""
    pred = parse_fn(text, dur)
    fmt = 1.0 if pred is not None else 0.0
    iou = overlap_iou(pred, (float(gs), float(ge))) if pred is not None else 0.0
    return fmt, float(iou), pred


def compute_rewards(texts, gs, ge, dur, parse_fn) -> dict:
    fmt, iou, preds = [], [], []
    for t in texts:
        f, i, p = reward_one(t, gs, ge, dur, parse_fn)
        fmt.append(f); iou.append(i); preds.append(None if p is None else [float(p[0]), float(p[1])])
    fmt = np.asarray(fmt, dtype=np.float64)
    iou = np.asarray(iou, dtype=np.float64)
    return {"fmt": fmt, "iou": iou, "reward": fmt + iou, "pred": preds}


def group_advantages(rewards, mode: str = "group_z", eps: float = ADV_EPS, ddof: int = ADV_DDOF) -> np.ndarray:
    r = np.asarray(rewards, dtype=np.float64)
    if r.ndim != 1 or r.size == 0:
        raise ValueError(f"rewards must be a non-empty 1-D group, got shape {r.shape}")
    if not np.all(np.isfinite(r)):
        raise ValueError("non-finite reward in group")
    c = r - r.mean()
    if mode == "center":
        return c
    if mode == "group_z":
        return c / (r.std(ddof=ddof) + float(eps))
    raise ValueError(f"unknown adv mode {mode!r}; choose from {ADV_MODES}")


def question_seed(seed: int, row_index: int, tag: str = "grpo_sample") -> int:
    d = hashlib.sha256(f"{int(seed)}|{int(row_index)}|{tag}".encode("utf-8")).digest()
    return int.from_bytes(d[:8], "big") & ((1 << 63) - 1)


def group_steps(order, questions_per_step: int):
    q = int(questions_per_step)
    if q <= 0:
        raise ValueError("questions_per_step must be positive")
    order = list(order)
    return [order[i:i + q] for i in range(0, len(order), q)]


def constant_with_warmup_lambda(num_warmup_steps: int):
    """Same as transformers.get_constant_schedule_with_warmup."""
    w = int(num_warmup_steps)

    def lr_lambda(current_step: int) -> float:
        if current_step < w:
            return float(current_step) / float(max(1.0, w))
        return 1.0
    return lr_lambda


def k3_kl(logp, ref_logp):
    """Per-token KL estimator exp(ref - logp) - (ref - logp) - 1."""
    import torch
    d = ref_logp - logp
    return torch.exp(d) - d - 1.0


def grpo_per_token_loss(logp, ref_logp, adv, beta: float):
    """On-policy GRPO per-token loss; ratio = exp(logp - logp.detach()) == 1."""
    import torch
    ratio = torch.exp(logp - logp.detach())
    per = -ratio * adv.to(logp.dtype).unsqueeze(1)
    kl = None
    if ref_logp is not None:
        kl = k3_kl(logp, ref_logp)
        if beta != 0.0:
            per = per + float(beta) * kl
    return per, kl


def chunk_loss(per, mask, loss_type: str, *, step_tokens: int, q_tokens: int, n_seq_question: int, ga_div: float):
    """dapo: sum / answer tokens of the step; bnpo: sum / answer tokens of the question;
    grpo: mean over sequences of the token mean. All divided by ga_div."""
    m = mask.to(per.dtype)
    if loss_type == "dapo":
        val = (per * m).sum() / float(max(1, int(step_tokens)))
    elif loss_type == "bnpo":
        val = (per * m).sum() / float(max(1, int(q_tokens)))
    elif loss_type == "grpo":
        val = ((per * m).sum(1) / m.sum(1).clamp(min=1.0)).sum() / float(max(1, int(n_seq_question)))
    else:
        raise ValueError(f"unknown loss_type {loss_type!r}")
    return val / float(ga_div)


def gumbel_perturb(scores, generator, temperature: float):
    """argmax(scores/T + Gumbel noise) is an exact sample from softmax(scores/T)."""
    import torch
    u = torch.rand(scores.shape, generator=generator, device=scores.device, dtype=torch.float32)
    u = u.clamp_(min=torch.finfo(torch.float32).tiny, max=1.0 - 2.0 ** -24)
    g = -torch.log(-torch.log(u))
    return scores.float() / float(temperature) + g
