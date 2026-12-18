"""The objective of ``evidence_audit.objective`` against the research trainers, on CPU.

The language model is replaced by a small differentiable scorer with a trainable and a frozen ("base") parameter
vector, and video decoding by synthetic frames, so every edit, random stream, loss term, Group-DRO update and
gradient of the research code runs unchanged and is compared with the package."""
import argparse
import contextlib
import hashlib
import os
import subprocess
import sys
from collections import defaultdict

import numpy as np
import pytest
import torch

from evidence_audit import data as D
from evidence_audit import models as M
from evidence_audit import objective as O

ROWS = D.training_pairs(limit=2400)


# ============================================================================ fakes
def fake_decode(path, *_a, **_k):
    name = os.path.basename(str(path))
    h = int(hashlib.sha256(name.encode()).hexdigest()[:8], 16)
    H = 24 if h % 3 else 30
    T = 60
    frames = np.random.default_rng(h).integers(0, 256, (T, H, 32, 3), dtype=np.uint8)
    times = [i / 2.0 for i in range(T)]
    return frames, times, T / 2.0, 2.0


class FakeModel(torch.nn.Module):
    """score(frames) = (sum over 7 answer tokens of a log-likelihood-like value, 7); the base uses theta_ref."""
    N_TOK = 7

    def __init__(self, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.theta = torch.nn.Parameter(torch.randn(6, generator=g, dtype=torch.float64))
        self.theta_ref = torch.randn(6, generator=g, dtype=torch.float64) * 0.7
        self._ref = False

    @contextlib.contextmanager
    def disable_adapter(self):
        self._ref = True
        try:
            yield
        finally:
            self._ref = False

    def score(self, frames):
        f = torch.from_numpy(np.ascontiguousarray(frames)).double() / 255.0
        per = f.mean(dim=(1, 2, 3))
        T = per.shape[0]
        w = torch.linspace(-1.0, 1.0, T, dtype=torch.float64)
        t = self.theta_ref if self._ref else self.theta
        z = t[0] * per.mean() * 4 + t[1] * (per * w).sum() + t[2] * per.std() * 8 + t[3] * (per[: T // 3].mean() - per.mean()) * 20
        k = torch.arange(1, self.N_TOK + 1, dtype=torch.float64) / self.N_TOK
        tok = -torch.nn.functional.softplus(z * k + t[4] + t[5] * k * k)
        return tok.sum(), self.N_TOK


def fake_logprob(model, proc, frames, sfps, prompt_text, completion, device, cache):
    return model.score(frames)


def _args(**kw):
    a = dict(objective="groupdro", beta=0.1, alpha=0.5, npole=True, npole_symmetric=False, rand_hinge=1.0,
             rand_ratio=1.25, rand_slack=0.10, accum=8, seed=0, answer_style="timer1", prompt_style="timer1_default",
             fps=2.0, total_pixels=3584 * 28 * 28, min_pixels=16 * 28 * 28, max_frames=768, image_patch_size=14)
    a.update(kw)
    return argparse.Namespace(**a)


def _cfg(a):
    return O.ObjectiveConfig(alpha=a.alpha, beta=a.beta, placebo=a.npole, placebo_symmetric=a.npole_symmetric,
                             bound_weight=a.rand_hinge, bound_ratio=a.rand_ratio, bound_slack=a.rand_slack)


CONFIGS = {
    "main": {},
    "sft": dict(objective="mean", alpha=1.0, beta=1e-9, npole=False, rand_hinge=0.0),
    "no_bound": dict(rand_hinge=0.0),
    "symmetric": dict(npole_symmetric=True),
    "alpha0_mean": dict(objective="mean", alpha=0.0),
    "tight_bound": dict(rand_ratio=1.0, rand_slack=0.0, rand_hinge=2.0),
}


# ============================================================================ schedule and groups
def test_schedule_on_the_paper_pairs(old):
    V = old.trainer
    for seed in (0, 1, 2):
        a = V.build_schedule_v2(ROWS, epochs=1, requested_ops=V.parse_ops_v2("swap,mask,blur,tshift,shuffle"),
                                ops_per_example=2, seed=seed, query_group_key="query_group")
        b = O.build_schedule(ROWS, epochs=1, requested_ops=O.parse_edits("swap,mask,blur,tshift,shuffle"),
                             ops_per_example=2, seed=seed)
        assert a.fingerprint == b.fingerprint and a.exposure == b.exposure
        assert [it.as_dict() for it in a.items] == [it.as_dict() for it in b.items]
        assert a.as_summary() == b.as_summary()
        for scheme in ("product", "validity"):
            assert V.group_exposure(a, ROWS, scheme=scheme, query_group_key="query_group") == \
                O.group_exposure(b, ROWS, scheme=scheme)
        ga = old.grpo_pc.build_groups(V, ROWS, a, scheme="product", min_exposure=20,
                                      ops=V.parse_ops_v2("swap,mask,blur,tshift,shuffle"))
        gb = O.select_groups(ROWS, b, scheme="product", min_exposure=20, ops=O.parse_edits("swap,mask,blur,tshift,shuffle"))
        assert ga == gb
    assert len(gb["groups"]) == 9 and gb["scheme"] == "validity"   # nine groups, as in the paper


def test_edit_validity(old):
    for r in ROWS[:600]:
        req = ["swap", "mask", "blur", "tshift", "shuffle"]
        assert old.trainer.valid_ops_v2(r, req, query_group_key="query_group") == O.valid_edits(r, req, query_group_key="query_group")
    for bad in ("freeze", "mosaic", ""):
        with pytest.raises(ValueError):
            O.parse_edits(bad)
        with pytest.raises(ValueError):
            old.trainer.parse_ops_v2(bad)


def test_group_dro(old):
    groups = ["tvalid/mask", "tvalid/swap", "tinvalid/blur", "tinvalid/tshift", "tvalid/shuffle"]
    a = old.trainer.GroupDRO(groups, eta=0.05, ema_decay=0.9, update_clip=5.0)
    b = O.GroupDRO(groups, eta=0.05, ema_decay=0.9, update_clip=5.0)
    rng = np.random.default_rng(0)
    ra, na, rb, nb = defaultdict(float), defaultdict(int), defaultdict(float), defaultdict(int)
    for step in range(40):
        recs = [{"group_losses": {g: float(rng.normal(1.4, 0.3)) for g in rng.choice(groups, 2, replace=False)}}
                for _ in range(8)]
        for std in (True,):
            sa = old.grpo_pc.dro_update_from_records(a, recs, ra, na, std)
            sb = O.dro_update(b, recs, rb, nb, std)
        assert sa == sb and a.weights() == b.weights() and a.state_dict() == b.state_dict()
        assert old.grpo_pc.separation_stats(recs, old.trainer.SOFTPLUS0_PIN) == O.separation_stats(recs)
        pick = list(rng.choice(groups, 2, replace=False))
        for obj in ("mean", "groupdro"):
            assert old.trainer.conditional_aggregation_weights(pick, objective=obj, dro=a) == \
                O.aggregation_weights(pick, objective=obj, dro=b)
    b2 = O.GroupDRO(groups)
    b2.load_state_dict(a.state_dict())
    assert b2.weights() == a.weights()


# ============================================================================ per-pair loss and gradients
def _run_old(old, monkeypatch, a, items, model):
    V = old.trainer
    monkeypatch.setattr(V, "native_decode", fake_decode)
    monkeypatch.setattr(V, "native_completion_logprob", fake_logprob)
    grp = old.grpo_pc.build_groups(V, ROWS, _sched(old), scheme="product", min_exposure=20,
                                   ops=V.parse_ops_v2("swap,mask,blur,tshift,shuffle"))
    dro = V.GroupDRO(grp["groups"]) if a.objective == "groupdro" else None
    rm, rn = defaultdict(float), defaultdict(int)
    out, buf = [], []
    for it in items:
        model.zero_grad(set_to_none=True)
        try:
            rec = V._train_scheduled_example(model, None, ROWS[it.row_index], epoch=it.epoch, row_index=it.row_index,
                                             ops=it.ops, dro=dro, device="cpu", args=a,
                                             group_names=grp["names_by_row"][it.row_index])
        except ValueError as exc:
            out.append(("skip", str(exc)))
            continue
        out.append((rec, model.theta.grad.detach().clone()))
        buf.append(rec)
        if dro is not None and len(buf) == 8:
            old.grpo_pc.dro_update_from_records(dro, buf, rm, rn, True)
            buf = []
    return out


def _run_new(a, items, model):
    sched = O.build_schedule(ROWS, epochs=1, requested_ops=O.parse_edits("swap,mask,blur,tshift,shuffle"),
                             ops_per_example=2, seed=a.seed)
    grp = O.select_groups(ROWS, sched, ops=O.parse_edits("swap,mask,blur,tshift,shuffle"))
    dro = O.GroupDRO(grp["groups"]) if a.objective == "groupdro" else None
    cfg = _cfg(a)
    rm, rn = defaultdict(float), defaultdict(int)
    out, buf = [], []
    for it in items:
        model.zero_grad(set_to_none=True)
        ex = ROWS[it.row_index]
        names = grp["names_by_row"][it.row_index]
        frames, times, dur, sfps = fake_decode(ex["video"])
        donor = fake_decode(ex["distractor"])[0]
        try:
            plan = O.build_edit_plan(ex, frames, times, sfps, donor, it.ops, seed=a.seed, epoch=it.epoch,
                                     row_index=it.row_index, placebo=cfg.placebo,
                                     answer=M.answer_text(float(ex["gs"]), float(ex["ge"]), a.answer_style),
                                     prompt=M.PROMPTS[a.prompt_style].format(str(ex["caption"])))
        except ValueError as exc:
            out.append(("skip", str(exc)))
            continue
        agg = O.aggregation_weights([names[op] for op in it.ops], objective=a.objective, dro=dro)
        rec = O.evidence_backward(model.score, model, plan, group_names=names, aggregation=agg, cfg=cfg,
                                  grad_scale=1.0 / a.accum)
        out.append((rec, model.theta.grad.detach().clone()))
        buf.append(rec)
        if dro is not None and len(buf) == 8:
            O.dro_update(dro, buf, rm, rn, True)
            buf = []
    return out


_SCHED = {}


def _sched(old):
    if "s" not in _SCHED:
        V = old.trainer
        _SCHED["s"] = V.build_schedule_v2(ROWS, epochs=1, requested_ops=V.parse_ops_v2("swap,mask,blur,tshift,shuffle"),
                                          ops_per_example=2, seed=0, query_group_key="query_group")
    return _SCHED["s"]


@pytest.mark.parametrize("name", sorted(CONFIGS))
def test_trainer_loss_and_gradients(old, monkeypatch, name):
    a = _args(**CONFIGS[name])
    items = list(_sched(old).items[:40])
    ro = _run_old(old, monkeypatch, a, items, FakeModel(0))
    rn = _run_new(a, items, FakeModel(0))
    assert len(ro) == len(rn)
    n_used = n_hinge = 0
    for x, y in zip(ro, rn):
        if x[0] == "skip":
            assert y[0] == "skip" and x[1] == y[1]
            continue
        n_used += 1
        rec_o, g_o = x
        rec_n, g_n = y
        for k in ("loss", "clean_nll", "group_losses", "group_margins", "aggregation_weights"):
            assert rec_o[k] == rec_n[k], k
        assert torch.equal(g_o, g_n)
        n_hinge += sum(1 for b in rec_n["branches"] if b.get("hinge_active"))
    assert n_used >= 30
    if name == "main":
        assert n_hinge > 0           # the bound is exercised, not only the margins


def test_grpo_placebo_evidence_term(old, monkeypatch):
    """The evidence term of IoU-GRPO + placebo (research code: 30_, plan + backward with branch readouts)."""
    V = old.trainer_v1
    monkeypatch.setattr(V, "native_completion_logprob", fake_logprob)
    sched = _sched(old)
    grp = O.select_groups(ROWS, sched, ops=O.parse_edits("swap,mask,blur,tshift,shuffle"))
    dro_o, dro_n = V.GroupDRO(grp["groups"]), O.GroupDRO(grp["groups"])
    a = _args()
    lam, ga = 0.01, 4.0
    m_o, m_n = FakeModel(1), FakeModel(1)
    for it in list(sched.items[:24]):
        ex = ROWS[it.row_index]
        names = grp["names_by_row"][it.row_index]
        frames, times, dur, sfps = fake_decode(ex["video"])
        donor = fake_decode(ex["distractor"])[0]
        try:
            po = old.grpo_pc.evidence_plan(V, ex, frames, times, sfps, donor, it.ops, seed=0, epoch=it.epoch,
                                           row_index=it.row_index, npole=True, answer_style="timer1",
                                           prompt_style="timer1_default")
        except ValueError as exc:
            with pytest.raises(ValueError, match=str(exc)[:20].replace("|", "\\|").replace("*", "\\*")):
                O.build_edit_plan(ex, frames, times, sfps, donor, it.ops, seed=0, epoch=it.epoch,
                                  row_index=it.row_index, placebo=True, answer="", prompt="")
            continue
        pn = O.build_edit_plan(ex, frames, times, sfps, donor, it.ops, seed=0, epoch=it.epoch, row_index=it.row_index,
                               placebo=True, answer=M.answer_text(float(ex["gs"]), float(ex["ge"]), "timer1"),
                               prompt=M.PROMPTS["timer1_default"].format(str(ex["caption"])))
        assert po["estar"] == pn["estar"] and po["completion"] == pn["completion"] and po["prompt_text"] == pn["prompt_text"]
        for eo, en in zip(po["edits"], pn["edits"]):
            assert eo["op"] == en["op"] and eo["nonev_idx"] == en["nonev_idx"]
            assert np.array_equal(eo["corrupt_e"], en["corrupt_e"]) and np.array_equal(eo["corrupt_n"], en["corrupt_n"])
        groups = [names[op] for op in it.ops]
        agg_o = V.conditional_aggregation_weights(groups, objective="groupdro", dro=dro_o)
        agg_n = O.aggregation_weights(groups, objective="groupdro", dro=dro_n)
        assert agg_o == agg_n
        ro = old.grpo_pc.evidence_backward(V, m_o, None, po, "cpu", group_names=names, aggregation=agg_o,
                                           cfg=old.grpo_pc.ev_cfg_from_args(argparse.Namespace(
                                               ev_beta=0.1, ev_alpha=0.5, ev_npole=1, ev_npole_symmetric=False,
                                               ev_rand_hinge=1.0, ev_rand_ratio=1.25, ev_rand_slack=0.10)),
                                           grad_scale=lam / ga)
        rn = O.evidence_backward(m_n.score, m_n, pn, group_names=names, aggregation=agg_n, cfg=O.ObjectiveConfig(),
                                 grad_scale=lam / ga)
        assert ro == rn
        assert torch.equal(m_o.theta.grad, m_n.theta.grad)


# ============================================================================ IoU-GRPO pieces
def test_grpo_pure_functions(old):
    G29 = old.grpo
    rng = np.random.default_rng(0)
    texts = ["<answer> %.2f to %.2f </answer>" % tuple(sorted(rng.uniform(0, 30, 2))) for _ in range(6)] + \
            ["nothing", "<answer>[(3.0, 9.5)]</answer>"]
    ra = G29.compute_rewards(texts, 4.0, 11.0, 30.0, old.acc_eval.parse_native)
    rb = O.compute_rewards(texts, 4.0, 11.0, 30.0, M.parse_answer_accuracy)
    for k in ("fmt", "iou", "reward"):
        assert np.array_equal(ra[k], rb[k])
    assert ra["pred"] == rb["pred"]
    for mode in ("group_z", "center"):
        assert np.array_equal(G29.group_advantages(ra["reward"], mode), O.group_advantages(rb["reward"], mode))
        assert np.array_equal(G29.group_advantages(np.ones(8), mode), O.group_advantages(np.ones(8), mode))
    for s in (0, 1, 7):
        for r in (0, 5, 2399):
            assert G29.question_seed(s, r) == O.question_seed(s, r)
    order = list(range(2398))
    assert G29.group_steps(order, 4) == O.group_steps(order, 4) and len(O.group_steps(list(range(2400)), 4)) == 600
    fa, fb = G29.constant_with_warmup_lambda(20), O.constant_with_warmup_lambda(20)
    assert [fa(i) for i in range(30)] == [fb(i) for i in range(30)]


@pytest.mark.parametrize("loss_type", ["dapo", "bnpo", "grpo"])
def test_grpo_loss_tensors(old, loss_type):
    G29 = old.grpo
    g = torch.Generator().manual_seed(3)
    base = torch.randn(8, 11, generator=g)
    ref = torch.randn(8, 11, generator=g).clamp(max=0) - 0.1
    adv = torch.randn(8, generator=g)
    mask = (torch.rand(8, 11, generator=g) > 0.2).long()
    outs = []
    for mod in (G29, O):
        x = base.clone().requires_grad_(True)
        logp = torch.log_softmax(torch.stack([x, x * 0.5], -1), -1)[..., 0]
        per, kl = mod.grpo_per_token_loss(logp, ref, adv, 0.04)
        loss = mod.chunk_loss(per, mask, loss_type, step_tokens=int(mask.sum()) * 4, q_tokens=int(mask.sum()),
                              n_seq_question=8, ga_div=4.0)
        loss.backward()
        outs.append((loss.detach(), kl.detach(), x.grad.clone()))
    for u, v in zip(*outs):
        assert torch.equal(u, v)
    sa, sb = torch.Generator().manual_seed(11), torch.Generator().manual_seed(11)
    sc = torch.randn(4, 50)
    assert torch.equal(G29.gumbel_perturb(sc, sa, 1.0), O.gumbel_perturb(sc, sb, 1.0))


def test_grpo_plus_placebo_step(old, monkeypatch):
    """One optimizer step of J = J_GRPO + lam * J_ev with a shared parameter vector: gradients identical."""
    V = old.trainer_v1
    monkeypatch.setattr(V, "native_completion_logprob", fake_logprob)
    G29 = old.grpo
    sched = _sched(old)
    grp = O.select_groups(ROWS, sched, ops=O.parse_edits("swap,mask,blur,tshift,shuffle"))
    lam, ga, G = 0.01, 4.0, 8
    items = [it for it in sched.items[:12]][:4]
    tok_g = torch.Generator().manual_seed(5)
    tokens = torch.randint(0, 6, (4, G, 9), generator=tok_g)
    bias = torch.randn(4, G, 9, 6, generator=tok_g, dtype=torch.float64)
    masks = (torch.rand(4, G, 9, generator=tok_g) > 0.15).long()
    grads = []
    for impl in ("old", "new"):
        m = FakeModel(2)
        dro = (V.GroupDRO if impl == "old" else O.GroupDRO)(grp["groups"])
        step_tokens = int(masks.sum())
        for qi in range(4):
            logits = bias[qi] + m.theta.view(1, 1, 6)
            ref_logits = bias[qi] + m.theta_ref.view(1, 1, 6)
            logp = torch.log_softmax(logits, -1).gather(-1, tokens[qi].unsqueeze(-1)).squeeze(-1)
            ref = torch.log_softmax(ref_logits, -1).gather(-1, tokens[qi].unsqueeze(-1)).squeeze(-1)
            adv = torch.tensor(np.linspace(-1, 1, G), dtype=torch.float32)
            mod = G29 if impl == "old" else O
            per, _ = mod.grpo_per_token_loss(logp, ref, adv, 0.04)
            loss = mod.chunk_loss(per, masks[qi], "dapo", step_tokens=step_tokens, q_tokens=int(masks[qi].sum()),
                                  n_seq_question=G, ga_div=ga)
            loss.backward()
        for it in items:
            ex = ROWS[it.row_index]
            names = grp["names_by_row"][it.row_index]
            frames, times, dur, sfps = fake_decode(ex["video"])
            donor = fake_decode(ex["distractor"])[0]
            groups = [names[op] for op in it.ops]
            try:
                if impl == "old":
                    plan = old.grpo_pc.evidence_plan(V, ex, frames, times, sfps, donor, it.ops, seed=0, epoch=it.epoch,
                                                     row_index=it.row_index, npole=True, answer_style="timer1",
                                                     prompt_style="timer1_default")
                else:
                    plan = O.build_edit_plan(ex, frames, times, sfps, donor, it.ops, seed=0, epoch=it.epoch,
                                             row_index=it.row_index, placebo=True,
                                             answer=M.answer_text(float(ex["gs"]), float(ex["ge"]), "timer1"),
                                             prompt=M.PROMPTS["timer1_default"].format(str(ex["caption"])))
            except ValueError:
                continue
            if impl == "old":
                agg = V.conditional_aggregation_weights(groups, objective="groupdro", dro=dro)
                cfg = old.grpo_pc.ev_cfg_from_args(argparse.Namespace(
                    ev_beta=0.1, ev_alpha=0.5, ev_npole=1, ev_npole_symmetric=False, ev_rand_hinge=1.0,
                    ev_rand_ratio=1.25, ev_rand_slack=0.10))
                old.grpo_pc.evidence_backward(V, m, None, plan, "cpu", group_names=names, aggregation=agg, cfg=cfg,
                                              grad_scale=lam / ga)
            else:
                agg = O.aggregation_weights(groups, objective="groupdro", dro=dro)
                O.evidence_backward(m.score, m, plan, group_names=names, aggregation=agg, cfg=O.ObjectiveConfig(),
                                    grad_scale=lam / ga)
        grads.append(m.theta.grad.detach().clone())
    assert torch.equal(grads[0], grads[1])


def test_research_grpo_placebo_suite(old):
    """The CPU test suite that shipped with the IoU-GRPO + placebo trainer still passes on the research code
    (its tiny-model tests need a Qwen2.5-VL processor and are skipped without one)."""
    r = subprocess.run([sys.executable, "-m", "unittest", "-q", "test_30_grpo_plus_placebo_cpu"], cwd=old.code,
                       capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stderr[-2000:]
