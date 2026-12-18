"""Videos, annotations and the question sets in ``data_ids/``.

Paths: Charades-STA is expected under ``$DATA_ROOT/data/charades_sta`` (``anno/charades_sta_test.txt`` and the
``Charades_v1_480`` videos). ``DATA_ROOT`` defaults to the current directory. Every function also takes
explicit paths.

``qid`` is the 0-based line index in ``charades_sta_test.txt``.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass

HERE = os.path.dirname(os.path.abspath(__file__))
# data_ids/ of the repository checkout (install with `pip install -e .`), or set EVIDENCE_AUDIT_DATA_IDS
DATA_IDS = os.environ.get("EVIDENCE_AUDIT_DATA_IDS") or os.path.join(os.path.dirname(HERE), "data_ids")


def data_root() -> str:
    return os.environ.get("DATA_ROOT") or os.getcwd()


def charades_video_dir() -> str:
    return os.path.join(data_root(), "data", "charades_sta", "Charades_v1_480")


def charades_test_anno() -> str:
    return os.path.join(data_root(), "data", "charades_sta", "anno", "charades_sta_test.txt")


# ============================================================================ video decoding
@dataclass
class VideoConfig:
    """Sampling of the native protocol: 2 fps, at most 768 frames, pixel budget total_pixels."""
    fps: float = 2.0
    total_pixels: int = 3584 * 28 * 28
    min_pixels: int = 16 * 28 * 28
    max_frames: int = 768
    image_patch_size: int = 14          # 14 for Qwen2.5-VL bases, 16 for Qwen3-VL (TimeLens-8B)


def decode_video(video_path: str, cfg: VideoConfig):
    """Frames sampled and resized exactly as qwen_vl_utils feeds the model.
    Returns (frames uint8 (T,H,W,3), time in seconds of each frame, duration in seconds, sample fps)."""
    import torch
    from qwen_vl_utils import fetch_video
    ele = {
        "type": "video", "video": video_path, "fps": float(cfg.fps),
        "total_pixels": int(cfg.total_pixels), "min_pixels": int(cfg.min_pixels),
        "max_frames": int(cfg.max_frames),
    }
    (vid, meta), sample_fps = fetch_video(ele, image_patch_size=int(getattr(cfg, "image_patch_size", 14)),
                                          return_video_sample_fps=True, return_video_metadata=True)
    fr = vid.round().clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1).contiguous().cpu().numpy()
    vfps = float(meta.get("fps") or 0.0) or float(cfg.fps)
    idx = list(meta.get("frames_indices") or range(fr.shape[0]))
    times = [float(i) / vfps for i in idx]
    total = float(meta.get("total_num_frames") or len(idx))
    dur = total / vfps if vfps > 0 else float(len(idx)) / float(sample_fps)
    return fr, times, dur, float(sample_fps)


def video_duration_cv2(path: str) -> float:
    """Frame count / fps read with OpenCV (the duration used by the accuracy evaluation); 0 on failure."""
    try:
        import cv2
        cap = cv2.VideoCapture(path)
        dur = (cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) / (cap.get(cv2.CAP_PROP_FPS) or 24.0)
        cap.release()
        return dur
    except Exception:
        return 0.0


# ============================================================================ annotations
def load_charades_sta(anno_path=None, n=None, offset=0):
    """Charades-STA test items {qid, video, gs, ge, caption} (caption stripped)."""
    items = []
    with open(anno_path or charades_test_anno(), encoding="utf-8") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            left, caption = line.split("##", 1)
            vid, s, e = left.split()
            items.append({"qid": i, "video": vid + ".mp4", "gs": float(s), "ge": float(e), "caption": caption.strip()})
    return items[offset: (offset + n) if n else None]


def load_charades_sta_accuracy(anno_path=None):
    """Charades-STA test items in the row format of the accuracy evaluation {qid, video, vid, caption, gsA, geA}."""
    items = []
    with open(anno_path or charades_test_anno()) as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            head, caption = line.split("##", 1)
            parts = head.split()
            items.append({"qid": i, "video": parts[0] + ".mp4", "vid": parts[0],
                          "caption": caption, "gsA": float(parts[1]), "geA": float(parts[2])})
    return items


def load_timelens_bench(anno_path):
    """TimeLens-Bench json {video: {duration, spans, queries}} -> items ordered by (sorted video, index).
    Returns (items, number of entries whose spans and queries differ in length)."""
    d = json.load(open(anno_path, encoding="utf-8"))
    items = []; n_mismatch = 0
    for k in sorted(d):
        v = d[k]; sp, qs = v["spans"], v["queries"]
        if len(sp) != len(qs):
            n_mismatch += 1
        for i in range(min(len(sp), len(qs))):
            s, e = float(sp[i][0]), float(sp[i][1])
            items.append({"qid": len(items), "video": k, "gs": min(s, e), "ge": max(s, e),
                          "caption": str(qs[i]).strip(), "dur_anno": float(v.get("duration") or 0.0)})
    return items, n_mismatch


# ============================================================================ data_ids
def load_jsonl(path):
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def load_qids(path):
    """A json list of qids or one qid per line."""
    raw = open(path, encoding="utf-8").read().strip()
    return [int(x) for x in (json.loads(raw) if raw.startswith("[") else raw.split())]


def training_pairs(path=None, limit=2400):
    """The first ``limit`` pairs of the 8,434-pair pool (the paper trains on the first 2,400)."""
    rows = load_jsonl(path or os.path.join(DATA_IDS, "training_pairs_pool_8434.jsonl"))
    return rows[:limit] if limit is not None else rows


def audit_set_200():
    """The first 200 Charades-STA test questions (79 videos)."""
    return load_jsonl(os.path.join(DATA_IDS, "audit_set_200.jsonl"))


def audit_set_600_qids():
    """The 600 further test questions of the second audit sample (484 other videos)."""
    return load_qids(os.path.join(DATA_IDS, "audit_set_600_qids.json"))


def generation_set_1000():
    return load_jsonl(os.path.join(DATA_IDS, "generation_set_1000.jsonl"))


def generation_placebo_draws():
    """Per question: evidence frames, placebo frames for mask and swap, swap donor (same for every model)."""
    return {int(r["qid"]): r for r in load_jsonl(os.path.join(DATA_IDS, "behavioural_placebo_draws.jsonl"))}


def mismatched_query_pairing():
    return {int(r["qid"]): r for r in load_jsonl(os.path.join(DATA_IDS, "mismatched_query_pairing.jsonl"))}


def video_list(items):
    return sorted({it["video"] for it in items})

