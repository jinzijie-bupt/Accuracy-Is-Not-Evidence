"""Edits and placebo draws: same frames and seeds through the research code and the package give identical arrays."""
import random

import numpy as np
import pytest

from evidence_audit import edits as E

AUDIT_OPS = ("mask", "swap", "noise", "pscram", "gblur", "freeze", "occlude")


def _frames(seed, T=14, H=37, W=53):
    return np.random.default_rng(seed).integers(0, 256, (T, H, W, 3), dtype=np.uint8)


IDX_CASES = [[3, 4, 5], [0, 1], [2, 9, 13], [13], list(range(1, 7))]


@pytest.mark.parametrize("op", AUDIT_OPS)
@pytest.mark.parametrize("idx", IDX_CASES)
def test_audit_edit_identical(old, op, idx):
    fr = _frames(1)
    donor = _frames(2, T=5)
    kw = dict(noise_sigma=40.0, gblur_sigma=3.0, pscram_grid=16, occ_side=0.6)
    a = old.audit.apply_op(fr, idx, op, donor, **kw)
    b = E.audit_edit(fr, idx, op, donor, **kw)
    assert a.dtype == b.dtype and np.array_equal(a, b)


@pytest.mark.parametrize("op,kw", [("noise", {"noise_sigma": 5.0}), ("gblur", {"gblur_sigma": 8.0}),
                                   ("pscram", {"pscram_grid": 7}), ("occlude", {"occ_side": 0.3})])
def test_audit_edit_parameters(old, op, kw):
    fr = _frames(3, T=6, H=224, W=224)
    assert np.array_equal(old.audit.apply_op(fr, [1, 4], op, None, **kw), E.audit_edit(fr, [1, 4], op, None, **kw))


def test_unknown_audit_edit_raises(old):
    fr = _frames(4)
    for f in (lambda: old.audit.apply_op(fr, [0], "mosaic", None), lambda: E.audit_edit(fr, [0], "mosaic", None)):
        with pytest.raises(ValueError):
            f()


def test_freeze_sources(old):
    for T, idx in [(10, [4, 5, 6]), (10, [0, 1]), (10, [2, 7]), (5, [4]), (6, [0, 2, 4])]:
        assert old.audit._freeze_src(T, idx) == E.freeze_sources(T, idx)


def test_placebo_draws(old):
    nonev = list(range(3, 60))
    for qid in (0, 7, 199, 3719):
        for op in AUDIT_OPS:
            for r in range(3):
                for k in (1, 5, 20):
                    a = old.audit.draw_rand(nonev, k, 1000, qid, op, r)
                    b = E.draw_placebo(nonev, k, 1000, qid, op, r)
                    assert np.array_equal(a, b)
    ra, rb = random.Random(1000), random.Random(1000)        # single-stream mode
    for qid in range(20):
        assert np.array_equal(old.audit.draw_rand(nonev, 6, 1000, qid, "mask", 0, ra),
                              E.draw_placebo(nonev, 6, 1000, qid, "mask", 0, rb))


def test_donor_choice(old):
    vids = ["v%03d.mp4" % i for i in range(300)]
    for qid in range(50):
        a, b = old.audit.rng_for(1000, qid, "swap", "donor"), E.audit_rng(1000, qid, "swap", "donor")
        assert a.choice(vids) == b.choice(vids)
        assert a.sample(range(80), 12) == b.sample(range(80), 12)


@pytest.mark.parametrize("op", ["swap", "mask", "blur", "tshift", "shuffle"])
@pytest.mark.parametrize("donor_shape", [(9, 37, 53), (9, 24, 40)])
def test_train_edit_identical(old, op, donor_shape):
    fr = _frames(5, T=20)
    donor = np.random.default_rng(6).integers(0, 256, donor_shape + (3,), dtype=np.uint8)
    for row in range(6):
        for idx in ([4, 5, 6, 7], [0, 19], [10, 11, 12, 13, 14, 15]):
            ra = old.trainer._stable_rng(0, 0, row, op, "shufperm")
            rb = E.keyed_rng(0, 0, row, op, "shufperm")
            a = old.trainer.corrupt_op_v2(fr, np.asarray(idx), donor, op, rng=ra)
            b = E.train_edit(fr, np.asarray(idx), donor, op, rng=rb)
            assert np.array_equal(a, b)


def test_train_edit_shuffle_guard(old):
    fr = _frames(7)
    for f in (old.trainer.corrupt_op_v2, E.train_edit):
        with pytest.raises(ValueError):
            f(fr, np.asarray([3]), fr, "shuffle", rng=random.Random(0))


def test_basic_edit_unknown_is_copy(old):
    fr = _frames(8)
    a = old.base.corrupt_op(fr, [1, 2], fr, "unknown")
    b = E.basic_edit(fr, [1, 2], fr, "unknown")
    assert np.array_equal(a, b) and np.array_equal(b, fr)


def test_training_placebo_and_keys(old):
    for row in range(30):
        for op in ("mask", "shuffle"):
            for tag in ("npole", "shufperm", "shufperm_n"):
                ra, rb = old.trainer._stable_rng(3, 0, row, op, tag), E.keyed_rng(3, 0, row, op, tag)
                assert old.base._rand_nonev([5, 6, 7, 8], 40, ra) == E.train_placebo_frames([5, 6, 7, 8], 40, rb)
            assert old.trainer._stable_tiebreak(3, 0, row, op) == E.stable_tiebreak(3, 0, row, op)


def test_generation_frames_and_edits(old):
    estar = np.arange(10, 18)
    nonev = [i for i in range(40) if i not in set(estar.tolist())]
    fr = _frames(9, T=40)
    donor = _frames(10, T=8)
    for qid in range(30):
        ra, rb = random.Random(1000 + qid), random.Random(1000 + qid)
        for op in ("mask_evid", "mask_rand", "swap_evid", "swap_rand"):
            ia = old.gen_eval.pick_indices(op, estar, nonev, ra)
            ib = E.generation_frames(op, estar, nonev, rb)
            assert ia == ib
            kind = op.split("_")[0]
            assert np.array_equal(old.gen_eval.edit_frames(fr, ia, kind, donor), E.generation_edit(fr, ib, kind, donor))


def test_jitter_window(old):
    """The jitter lines of the research audit, executed from its source, against ``jitter_window``."""
    import inspect
    import re
    import types
    lines = inspect.getsource(old.audit.main).splitlines()
    i = next(k for k, l in enumerate(lines) if l.strip().startswith("_L = it["))
    block = []
    for l in lines[i:]:
        block.append(re.sub(r"\s+#.*$", "", l.strip()))
        if l.strip().startswith("_js, _je = max(0.0"):
            break
    code = compile(chr(10).join(block), "research_jitter", "exec")
    for mode in E.JITTER_MODES:
        for (gs, ge, dur) in [(1.0, 5.0, 30.0), (0.2, 3.0, 3.1), (10.0, 29.5, 30.0), (0.0, 4.0, 0.0)]:
            env = {"it": {"gs": gs, "ge": ge}, "args": types.SimpleNamespace(jitter_frac=0.10, jitter=mode), "dur": dur}
            exec(code, env)
            assert (env["_js"], env["_je"]) == E.jitter_window(gs, ge, dur, mode, 0.10)


def test_evidence_frames(old):
    """E* of the audit (inline in the research code) and of training (with nearest-frame fallback)."""
    times = [i / 2.0 for i in range(41)]
    for gs, ge in [(1.0, 4.0), (3.3, 3.4), (0.0, 20.0), (19.9, 30.0)]:
        want = np.asarray([i for i, t in enumerate(times) if gs - 1e-6 <= t <= ge + 1e-6], dtype=int)
        assert np.array_equal(want, E.evidence_frames(times, gs, ge))
    assert E.training_evidence_frames(times, 3.3, 3.4, 41).tolist() == [7]
    with pytest.raises(ValueError):
        E.training_evidence_frames(times, 0.0, 20.0, 41)
