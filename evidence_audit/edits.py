"""Frame edits and placebo frame draws.

Every edit keeps the number of frames and their positions; only the frames at the given indices change.

Training edits (``train_edit``): mask, swap, blur (16x16 block mean, called pixelation in the paper),
tshift (frame half the video away) and shuffle (keyed permutation that is never the identity).

Audit edits (``audit_edit``): mask and swap, plus five edits never used in training: noise (additive Gaussian
noise), pscram (16x16 block permutation), gblur (Gaussian blur), freeze (nearest earlier unselected frame) and
occlude (grey centre box).
"""
from __future__ import annotations

import hashlib
import random
import numpy as np

TRAIN_EDITS = ("swap", "mask", "blur", "tshift", "shuffle")
HELD_OUT_EDITS = ("freeze",)
AUDIT_EDITS = ("mask", "swap", "noise", "pscram", "gblur", "freeze", "occlude")
DONOR_EDITS = ("swap",)          # the only audit edit that needs a donor video
EDIT_SEED = 20260828             # seed of the noise and pscram edits
_PERM_CACHE: dict = {}


# ----------------------------------------------------------------------------- random streams
def audit_rng(seed, qid, op, tag) -> random.Random:
    """Audit stream for one (question, edit, tag); tag is a placebo replicate index or "donor"."""
    return random.Random(f"{seed}:{qid}:{op}:{tag}")


def draw_placebo(nonev, k, seed, qid, op, r, rng=None) -> np.ndarray:
    """k placebo frames drawn from the non-evidence frames ``nonev``.

    rng=None seeds each (question, edit, replicate) separately, so every model sees the same draws.
    Passing an rng reproduces the older single-stream mode."""
    return np.array((rng if rng is not None else audit_rng(seed, qid, op, r)).sample(nonev, k))


def keyed_rng(seed: int, epoch: int, row_index: int, op: str, tag: str) -> random.Random:
    """Training stream for one (seed, epoch, training pair, edit, tag)."""
    digest = hashlib.sha256(f"{seed}|{epoch}|{row_index}|{op}|{tag}".encode()).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def stable_tiebreak(seed: int, epoch: int, row_index: int, op: str) -> str:
    return hashlib.sha256(f"{seed}|{epoch}|{row_index}|{op}".encode("utf-8")).hexdigest()


def train_placebo_frames(estar, K, rng) -> list:
    """|E*| random non-evidence frame indices used by the training objective."""
    s = set(int(x) for x in estar)
    nonev = [i for i in range(K) if i not in s]
    return rng.sample(nonev, min(len(nonev), len(estar)))


def generation_frames(op, estar, nonev, rng) -> list:
    """Frames edited in the readouts on generated answers: *_evid -> E*, *_rand -> |E*| sorted placebo frames."""
    if op.endswith("_evid"):
        return [int(x) for x in estar]
    if op.endswith("_rand"):
        return sorted(int(x) for x in rng.sample(nonev, min(len(nonev), len(estar))))
    raise ValueError(op)


# ----------------------------------------------------------------------------- evidence frames
def evidence_frames(times, gs, ge) -> np.ndarray:
    """Indices of the frames whose timestamp lies in [gs, ge]."""
    return np.asarray([i for i, t in enumerate(times) if gs - 1e-6 <= t <= ge + 1e-6], dtype=int)


def training_evidence_frames(times, gs, ge, n_frames) -> np.ndarray:
    """Evidence frames for training: nearest frame when the window holds none; ValueError when |E*| >= T-1."""
    estar = evidence_frames(times, gs, ge)
    if len(estar) == 0:
        j = int(np.argmin([abs(t - 0.5 * (gs + ge)) for t in times]))
        estar = np.asarray([j], dtype=int)
    if len(estar) >= n_frames - 1:
        raise ValueError(f"degenerate evidence set |E*|={len(estar)} T={n_frames}")
    return estar


JITTER_MODES = ("none", "shrink", "expand", "shiftl", "shiftr")


def jitter_window(gs, ge, dur, mode="none", frac=0.10):
    """Annotated window moved by ``frac`` of its length; defines E* only (the scored answer is unchanged)."""
    _L = ge - gs
    _f = frac
    _js, _je = {"none": (gs, ge), "shrink": (gs + _f * _L, ge - _f * _L),
                "expand": (gs - _f * _L, ge + _f * _L), "shiftl": (gs - _f * _L, ge - _f * _L),
                "shiftr": (gs + _f * _L, ge + _f * _L)}[mode]
    _js, _je = max(0.0, _js), min(float(dur), _je) if dur and dur > 0 else _je
    return _js, _je


def resize_frames(donor_frames, frames):
    """Resize donor frames to the H x W of ``frames`` (OpenCV, as in training and the audit)."""
    if donor_frames.shape[1:3] == frames.shape[1:3]:
        return donor_frames
    import cv2
    H, W = int(frames.shape[1]), int(frames.shape[2])
    return np.stack([cv2.resize(np.ascontiguousarray(f), (W, H)) for f in donor_frames])


# ----------------------------------------------------------------------------- training edits
def basic_edit(frames, idx, donor_frames, op="swap"):
    """swap / mask / blur (16x16 block mean) / tshift; any other name returns an unchanged copy."""
    f = frames.copy(); e = np.asarray(idx, int); K = len(frames)
    if op == "swap":
        m = min(len(e), len(donor_frames)); f[e[:m]] = donor_frames[:m]
    elif op == "mask":
        f[e] = 0
    elif op == "blur":
        for i in e:
            h, w = f[i].shape[:2]
            gh = gw = 16
            bh, bw = max(1, h // gh), max(1, w // gw)
            hh, ww = gh * bh, gw * bw
            crop = f[i][:hh, :ww]
            s = crop.reshape(gh, bh, gw, bw, 3).mean(axis=(1, 3)).astype(np.uint8)
            blurred = np.repeat(np.repeat(s, bh, 0), bw, 1)
            f[i][:hh, :ww] = blurred
    elif op == "tshift":
        for i in e:
            f[i] = frames[(int(i) + K // 2) % K]
    return f


def train_edit(frames: np.ndarray, idx, donor_frames: np.ndarray, op: str, *, rng: random.Random) -> np.ndarray:
    """One training edit. The donor is resized to the frame size; shuffle uses ``rng`` and is never the identity."""
    if op != "shuffle":
        if donor_frames.shape[1:3] != frames.shape[1:3]:
            import cv2
            H, W = int(frames.shape[1]), int(frames.shape[2])
            donor_frames = np.stack(
                [cv2.resize(np.ascontiguousarray(fr), (W, H)) for fr in donor_frames]
            )
        return basic_edit(frames, idx, donor_frames, op)

    idx = np.asarray(idx, dtype=int)
    if len(idx) < 2:
        raise ValueError(f"shuffle needs |E*|>=2, got {len(idx)}")
    f = frames.copy()
    perm = list(idx)
    for _ in range(64):                      # keyed derangement: never the identity
        rng.shuffle(perm)
        if any(int(p) != int(i) for p, i in zip(perm, idx)):
            break
    else:
        perm = list(idx)[::-1]
    f[idx] = frames[np.asarray(perm, dtype=int)]
    return f


# ----------------------------------------------------------------------------- audit edits
def block_permutation(nblocks):
    """Fixed permutation of ``nblocks`` blocks (seed 20260828)."""
    if nblocks not in _PERM_CACHE:
        _PERM_CACHE[nblocks] = np.random.default_rng(EDIT_SEED).permutation(nblocks)
    return _PERM_CACHE[nblocks]


def scramble_frame(img, grid):
    """Permute the grid x grid pixel blocks of one frame; the remainder rows and columns stay untouched."""
    h, w = img.shape[:2]
    gh = max(1, min(int(grid), h)); gw = max(1, min(int(grid), w))
    bh, bw = max(1, h // gh), max(1, w // gw)
    hh, ww = gh * bh, gw * bw
    p = img[:hh, :ww].reshape(gh, bh, gw, bw, 3).transpose(0, 2, 1, 3, 4).reshape(gh * gw, bh, bw, 3)
    p = p[block_permutation(gh * gw)]
    out = img.copy()
    out[:hh, :ww] = p.reshape(gh, gw, bh, bw, 3).transpose(0, 2, 1, 3, 4).reshape(hh, ww, 3)
    return out


def gaussian_kernel(sigma):
    r = max(1, int(round(3.0 * float(sigma))))
    x = np.arange(-r, r + 1, dtype=np.float64)
    k = np.exp(-(x * x) / (2.0 * float(sigma) ** 2))
    return k / k.sum()


def gaussian_blur_frame(img, sigma):
    """Separable Gaussian blur with edge padding (numpy only)."""
    k = gaussian_kernel(sigma); r = len(k) // 2
    a = img.astype(np.float64)
    p = np.pad(a, ((r, r), (0, 0), (0, 0)), mode="edge")
    a = sum(k[i] * p[i:i + img.shape[0]] for i in range(len(k)))
    p = np.pad(a, ((0, 0), (r, r), (0, 0)), mode="edge")
    a = sum(k[i] * p[:, i:i + img.shape[1]] for i in range(len(k)))
    return np.clip(np.rint(a), 0, 255).astype(img.dtype)


def freeze_sources(T, idx):
    """For each selected index, the nearest earlier unselected index (else the nearest later one)."""
    sel = set(int(i) for i in idx); src = {}
    for i in sorted(sel):
        j = i - 1
        while j >= 0 and j in sel:
            j -= 1
        if j < 0:
            j = i + 1
            while j < T and j in sel:
                j += 1
        if j >= T:
            raise ValueError("freeze: every frame selected")
        src[i] = j
    return src


def audit_edit(frames, idx, op, donor_frames=None, noise_sigma=40.0, gblur_sigma=3.0, pscram_grid=16, occ_side=0.6):
    """One audit edit of the frames at ``idx``; an unknown edit raises ValueError."""
    f = frames.copy(); e = np.asarray(idx, int)
    if op == "mask":
        f[e] = 0
    elif op == "swap":
        m = min(len(e), len(donor_frames)); f[e[:m]] = donor_frames[:m]
    elif op == "noise":
        nrng = np.random.default_rng(EDIT_SEED)          # re-seeded per call: the same noise for every model
        for i in e:
            f[i] = np.clip(f[i].astype(np.int16) + nrng.normal(0, float(noise_sigma), f[i].shape), 0, 255).astype(f.dtype)
    elif op == "pscram":
        for i in e:
            f[i] = scramble_frame(f[i], pscram_grid)
    elif op == "gblur":
        for i in e:
            f[i] = gaussian_blur_frame(f[i], gblur_sigma)
    elif op == "freeze":
        for i, j in freeze_sources(frames.shape[0], e).items():
            f[i] = frames[j]
    elif op == "occlude":
        h, w = frames.shape[1:3]; bh, bw = int(round(h * occ_side)), int(round(w * occ_side))
        y0, x0 = (h - bh) // 2, (w - bw) // 2
        for i in e:
            f[i, y0:y0 + bh, x0:x0 + bw] = 128
    else:
        raise ValueError(op)
    return f


def generation_edit(frames, idx, kind, donor_frames=None):
    """mask or swap for the readouts on generated answers (same semantics as ``audit_edit``)."""
    f = frames.copy(); e = np.asarray(idx, int)
    if kind == "mask":
        f[e] = 0
    elif kind == "swap":
        m = min(len(e), len(donor_frames)); f[e[:m]] = donor_frames[:m]
    else:
        raise ValueError(kind)
    return f


__all__ = [
    "TRAIN_EDITS", "HELD_OUT_EDITS", "AUDIT_EDITS", "DONOR_EDITS", "JITTER_MODES",
    "audit_rng", "draw_placebo", "keyed_rng", "stable_tiebreak", "train_placebo_frames", "generation_frames",
    "evidence_frames", "training_evidence_frames", "jitter_window", "resize_frames",
    "basic_edit", "train_edit", "audit_edit", "generation_edit",
    "block_permutation", "scramble_frame", "gaussian_kernel", "gaussian_blur_frame", "freeze_sources",
]
