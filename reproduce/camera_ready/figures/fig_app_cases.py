"""Figure fig_app_cases (appendix): two test questions where the base and our model give the same correct interval.

Port of the paper's make_fig_app_cases.py. Qwen2.5-VL-7B base and our model (alpha=0.5, seed 0), native 2 fps protocol,
first 200 Charades-STA test questions (qid 157 and 52); token-mean drops under the swap edit; single questions.
Inputs:
  results/native_audit_20260917/14Ln_base_timer1_node4_nat_o0n200R3.json and
  results/native_audit_20260917/14Ln_natbase_a05_g1_s0_timer1_default_node4_nat_o0n200R3.json
      (per-question records: pred, clean_iou, swap_tokmean_drop_evid, swap_tokmean_drop_rand);
  reproduce/assets/source_videos/REAL_CASES_MANIFEST_20260922.json (query, annotated interval, native frame times,
      event-frame indices, sha256 of each source video);
  the two Charades-STA test videos named in the manifest (AK2KG.mp4, BL7OF.mp4), which the repository does not ship:
      put them in reproduce/assets/source_videos/ (or pass --videos DIR). Without them the figure is skipped.
Frames: ten frames sampled evenly from the native frames, decoded and cropped to 4:3 at 160 x 120 as in
reproduce/scripts/plot_figs_v6.py (fig8_cases), then resampled exactly as that figure embeds them (bilinear, 300 dpi);
the paper's figure reuses those embedded images.
Needs opencv-python-headless and PyMuPDF (requirements-analysis.txt).
usage: python fig_app_cases.py [root] [--out DIR] [--videos DIR]   -> fig_app_cases.{pdf,png}
"""
import hashlib
import io
import json
import os

import numpy as np

import _common as C

MAN = os.path.join(C.REPRO, "assets", "source_videos", "REAL_CASES_MANIFEST_20260922.json")
VID_DIR = os.path.join(C.REPRO, "assets", "source_videos")
REC = {"base": "results/native_audit_20260917/14Ln_base_timer1_node4_nat_o0n200R3.json",
       "ours": "results/native_audit_20260917/14Ln_natbase_a05_g1_s0_timer1_default_node4_nat_o0n200R3.json"}
CASES = [157, 52]          # (a), (b)
N_THUMB = 10
GREYTXT = "#5F6368"
# event colour: crstyle.B_EVENT #F29900 sits 5.1 OKLab dE from OURS under protanopia; #F9AB00 keeps the amber hue.
EVENT = "#F9AB00"


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def videos_present(man, vdir):
    missing = []
    for q in CASES:
        c = man[q]
        p = os.path.join(vdir, c["video"])
        if not os.path.isfile(p):
            missing.append(c["video"])
        else:
            assert sha256(p) == c["source_video"]["sha256"], p
    return missing


def frames(man, vdir):
    """The 20 thumbnails: decoded at 160 x 120 and resampled through the layout of the earlier case figure
    (4.62 x 3.02 in, two columns of 5 x 2 frames, bilinear, 300 dpi), read back from its PDF."""
    import cv2
    import pymupdf
    plt = C.pyplot()

    def frame160(cap, t):
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, fr = cap.read()
        assert ok
        fr = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
        h, w = fr.shape[:2]
        if w / h > 4 / 3:
            nw = int(h * 4 / 3); x0 = (w - nw) // 2; fr = fr[:, x0:x0 + nw]
        else:
            nh = int(w * 3 / 4); y0 = (h - nh) // 2; fr = fr[y0:y0 + nh]
        return cv2.resize(fr, (160, 120), interpolation=cv2.INTER_AREA)

    W, H = 4.62, 3.02
    with plt.rc_context({"savefig.dpi": 300}):
        fig = plt.figure(figsize=(W, H))
        cw, gapc = 2.18, 0.20
        for col, qid in enumerate(CASES):
            c = man[qid]
            x0 = 0.02 + col * (cw + gapc)
            t = c["native_times_seconds"]
            pick = np.unique(np.round(np.linspace(0, len(t) - 1, N_THUMB)).astype(int))
            cap = cv2.VideoCapture(os.path.join(vdir, c["video"]))
            ims = [frame160(cap, t[i]) for i in pick]
            cap.release()
            tw = (cw - 0.03 * 4) / 5
            th = tw * 0.75
            ytop = H - 0.40
            for i, im in enumerate(ims):
                r, j = divmod(i, 5)
                xx = x0 + j * (tw + 0.03)
                yy = ytop - th - r * (th + 0.17)
                ia = fig.add_axes([xx / W, yy / H, tw / W, th / H])
                ia.imshow(im, interpolation="bilinear")
                ia.set_axis_off()
        buf = io.BytesIO()
        fig.savefig(buf, format="pdf", dpi=300, bbox_inches=None, pad_inches=0, facecolor="white")
        plt.close(fig)
    doc = pymupdf.open(stream=buf.getvalue(), filetype="pdf")
    page = doc[0]
    info = sorted(page.get_image_info(xrefs=True), key=lambda d: (d["bbox"][0] > 165, d["bbox"][1], d["bbox"][0]))
    assert len(info) == 20
    out = []
    for d in info:
        pix = pymupdf.Pixmap(doc, d["xref"])
        assert pix.n == 3 and not pix.alpha
        out.append(np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3).copy())
    return out


def data(root):
    """Per case: query, annotated interval, frame times, event flags, predictions and drops (no frames)."""
    man = {c["qid"]: c for c in json.load(open(MAN, encoding="utf-8"))["cases"]}
    recs = {k: {r["qid"]: r for r in C.J(root, p) if r["qid"] in CASES} for k, p in REC.items()}
    out = []
    for q in CASES:
        c = man[q]
        t = c["native_times_seconds"]
        pick = np.unique(np.round(np.linspace(0, len(t) - 1, N_THUMB)).astype(int))
        ev = [int(i) in set(c["evidence_indices"]) for i in pick]
        rows = {}
        for k in ("base", "ours"):
            r = recs[k][q]
            assert r["video"] == c["video"] and r["hit"] == 1
            assert r["gt_target_text"].split() == ["<answer>", f"{c['gt_seconds'][0]:.2f}", "to",
                                                    f"{c['gt_seconds'][1]:.2f}", "</answer>"]
            rows[k] = dict(pred=r["pred"], iou=r["clean_iou"], dE=r["swap_tokmean_drop_evid"],
                           dO=r["swap_tokmean_drop_rand"])
        out.append(dict(qid=q, query=c["query"].rstrip("."), gt=c["gt_seconds"], T=t[-1],
                        times=[t[i] for i in pick], ev=ev, rows=rows))
    # the drops the appendix text quotes for (a); both predictions correct (IoU > 0.7), as the caption says
    a = out[0]["rows"]
    assert f"{a['base']['dE']:.2f}" == "0.06" and f"{a['ours']['dE']:.2f}" == "3.81"
    assert f"{a['base']['dO']:.2f}" == "0.11" and f"{a['ours']['dO']:.2f}" == "0.00"
    assert all(c["rows"][k]["iou"] > 0.7 for c in out for k in ("base", "ours"))
    return man, out


def fmt(v):
    return ("−" if v < 0 else "") + f"{abs(v):.2f}"


def plot(root, outdir, vdir=VID_DIR):
    man, Cs = data(root)
    missing = videos_present(man, vdir)
    if missing:
        print(f"fig_app_cases: skipped; Charades-STA test videos {', '.join(missing)} not found in {vdir} "
              "(see reproduce/assets/source_videos/REAL_CASES_MANIFEST_20260922.json for their sha256)")
        return None
    thumbs = frames(man, vdir)
    for ci, c in enumerate(Cs):
        c["frames"] = thumbs[10 * ci:10 * ci + 10]
    S = C.style()
    plt = C.pyplot()
    from matplotlib.patches import Rectangle
    P = S.use("B")
    FS = 7.0
    W, H = S.FULL_IN, 2.47
    fig = plt.figure(figsize=(W, H))
    SX0, SX1 = 0.82, 3.72                  # frame strip, inches
    GAP = 0.025
    FW = (SX1 - SX0 - GAP * (N_THUMB - 1)) / N_THUMB
    FH = FW * 93 / 124
    RX0, RW = 4.30, 1.00                   # drop panel
    XMAX = 4.4
    BLOCK = 1.22
    for ci, c in enumerate(Cs):
        top = H - 0.06 - ci * BLOCK
        fig.text(0.02 / W, (top - 0.13) / H, f"({'ab'[ci]}) “{c['query']}”", fontsize=8, color=P["INK"],
                 ha="left", va="bottom")
        fy0 = top - 0.20 - FH
        ax = fig.add_axes([SX0 / W, fy0 / H, (SX1 - SX0) / W, FH / H])
        ax.set_xlim(SX0, SX1)
        ax.set_ylim(0, FH)
        ax.set_axis_off()
        centers = []
        for k, (fr, e) in enumerate(zip(c["frames"], c["ev"])):
            x0 = SX0 + k * (FW + GAP)
            centers.append(x0 + FW / 2)
            ax.imshow(fr, extent=[x0, x0 + FW, 0, FH], interpolation="none", zorder=1)
            if e:
                ax.add_patch(Rectangle((x0, 0), FW, FH, fill=False, lw=1.3, ec=EVENT, zorder=2, clip_on=False))
        ax.text(SX0 - 0.06, FH / 2, "frames", fontsize=FS, ha="right", va="center", color=P["INK"])
        # intervals on the same time axis: frame k's centre sits at its own time
        ty0 = fy0 - 0.08 - 0.42
        tl = fig.add_axes([centers[0] / W, ty0 / H, (centers[-1] - centers[0]) / W, 0.42 / H])
        bars = [("annotation", c["gt"], EVENT, P["EVENT_TEXT"]),
                ("base", c["rows"]["base"]["pred"], P["BASE"], P["BASE"]),
                ("ours", c["rows"]["ours"]["pred"], P["OURS"], P["INK"])]
        for j, (lab, iv, col, tcol) in enumerate(bars):
            y = 2 - j
            tl.plot([0, c["T"]], [y, y], color=P["BAND"], lw=2.6, solid_capstyle="butt", zorder=1)
            tl.plot(iv, [y, y], color=col, lw=2.6, solid_capstyle="butt", zorder=2)
            tl.text(-0.04 * c["T"] - (centers[0] - SX0) / (centers[-1] - centers[0]) * c["T"], y, lab,
                    fontsize=FS, ha="right", va="center", color=tcol)
        tl.set_xlim(0, c["T"])
        tl.set_ylim(-0.6, 2.6)
        tl.set_yticks([])
        for s in ("left", "top", "right"):
            tl.spines[s].set_visible(False)
        tl.set_xticks([0, c["T"]])
        tl.set_xticklabels(["0 s", f"{c['T']:.0f} s"], fontsize=FS)
        tl.tick_params(axis="x", length=2, pad=1.5)
        # drops under the swap
        bx = fig.add_axes([RX0 / W, ty0 / H, RW / W, (fy0 + FH - 0.1 - ty0) / H])
        for j, k in enumerate(("base", "ours")):
            y = 1 - j
            r = c["rows"][k]
            for v, dy, col in ((r["dE"], 0.17, EVENT), (r["dO"], -0.17, P["PLACEBO"])):
                bx.barh(y + dy, v, height=0.30, color=col, lw=0, zorder=3)
                bx.text(max(v, 0) + 0.08, y + dy, fmt(v), fontsize=FS, ha="left", va="center",
                        color=P["EVENT_TEXT"] if col == EVENT else P["PLACEBO_TEXT"])
            bx.text(-0.08, y, k, transform=bx.get_yaxis_transform(), fontsize=FS, ha="right", va="center",
                    color=P["INK"] if k == "ours" else P["BASE"])
        bx.axvline(0, color=P["INK2"], lw=0.6, zorder=2)
        bx.set_xlim(-0.15, XMAX)
        bx.set_ylim(-0.55, 1.55)
        bx.set_yticks([])
        bx.spines["left"].set_visible(False)
        bx.set_xticks([0, 2, 4])
        bx.set_xticklabels(["0", "2", "4"], fontsize=FS)
        bx.tick_params(axis="x", length=2, pad=1.5)
        if ci == 0:
            fig.text((RX0 - 0.3) / W, (top - 0.13) / H, "drop under the swap", fontsize=8,
                     ha="left", va="bottom", color=P["INK"])
        else:
            bx.set_xlabel("nats per token", fontsize=FS, labelpad=1)
    fig.text((RX0 - 0.3) / W, (H - 0.06 - 0.13 - 0.15) / H, "event frames", fontsize=FS, ha="left", va="bottom",
             color=P["EVENT_TEXT"])
    fig.text((RX0 + 0.5) / W, (H - 0.06 - 0.13 - 0.15) / H, "elsewhere", fontsize=FS, ha="left", va="bottom",
             color=P["PLACEBO_TEXT"])
    return C.save(fig, outdir, "fig_app_cases")


if __name__ == "__main__":
    ap = C.args(__doc__)
    ap.add_argument("--videos", default=VID_DIR, help="folder holding the source videos named in the manifest")
    a = ap.parse_args()
    plot(a.root, a.out, a.videos)
