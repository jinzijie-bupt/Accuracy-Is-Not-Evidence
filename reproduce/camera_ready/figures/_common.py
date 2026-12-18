"""Shared helpers for the camera-ready figure scripts in this folder.

Inputs a figure script may read:
  <root>/results/...                       files of the public dataset (root = the folder that holds results/)
  reproduce/tables/*.tex                   tables rebuilt by reproduce/make_all.py
  reproduce/tables/cr_<key>_cells.json     cells rebuilt by reproduce/camera_ready/make_camera_ready.py
  reproduce/assets/source_videos/          the case manifest (and, if you add them, two source videos)
Style: reproduce/camera_ready/blocks/crstyle.py (the paper's figure style; optional fonts in camera_ready/fonts/).
"""
import argparse
import json
import os
import re
import sys
from decimal import Decimal, ROUND_HALF_UP

HERE = os.path.dirname(os.path.abspath(__file__))
CR = os.path.dirname(HERE)
REPRO = os.path.dirname(CR)
REPO = os.path.dirname(REPRO)
TABLES = os.path.join(REPRO, "tables")
OUTDIR = os.path.join(REPRO, "figures", "camera_ready")


def style():
    """crstyle module (palette, sizes, use())."""
    if os.path.join(CR, "blocks") not in sys.path:
        sys.path.insert(0, os.path.join(CR, "blocks"))
    import crstyle
    return crstyle


def pyplot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def J(root, rel):
    """Load a JSON file of the public dataset; rel is relative to root, with forward slashes."""
    p = os.path.join(root, *rel.split("/"))
    if not os.path.isfile(p):
        raise SystemExit(f"missing input {rel} under {root}; run reproduce/make_all.py --download first")
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def table_lines(name):
    """Lines of reproduce/tables/<name> (rebuilt by reproduce/make_all.py)."""
    p = os.path.join(TABLES, name)
    if not os.path.isfile(p):
        raise SystemExit(f"missing reproduce/tables/{name}; run reproduce/make_all.py first")
    with open(p, encoding="utf-8") as f:
        return f.read().splitlines()


def cells(key):
    """{(panel, row, col): printed value} from reproduce/tables/cr_<key>_cells.json."""
    p = os.path.join(TABLES, f"cr_{key}_cells.json")
    if not os.path.isfile(p):
        raise SystemExit(f"missing reproduce/tables/cr_{key}_cells.json; run make_camera_ready.py --root <root> first")
    with open(p, encoding="utf-8") as f:
        return {(c["panel"], c["row"], c["col"]): c["value"] for c in json.load(f)}


def num(s):
    """'+1.50' / '-0.07' / '0.00' -> float."""
    return float(s.replace("−", "-"))


def interval(s):
    """'[-0.01, 0.07]' -> (lo, hi)."""
    a, b = s.strip("[]").split(",")
    return float(a), float(b)


def rnd(x, nd):
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def check_row(lines, row, vals, nd=2, nth=0, signed=False, mathminus=False, strip=r"^(\\rowcolor\{pcrow\})?\s*(\\quad)?\s*"):
    """Assert that the nth table line whose label starts with `row` prints every value of `vals` (as the
    original figure scripts do against the paper's tables); returns vals."""
    hits = [ln for ln in lines if re.sub(strip, "", ln).startswith(row)]
    assert len(hits) > nth, (row, len(hits))
    ln = hits[nth]
    for v in vals:
        a = f"{abs(v):.{nd}f}"
        if mathminus:
            sgn = "-" if v < 0 else "+"
        else:
            sgn = "$-$" if v < 0 else ("+" if signed and v > 0 else "")
        assert sgn + a in ln, (row, v, ln[:200])
    return vals


def args(doc):
    ap = argparse.ArgumentParser(description=doc.strip().split("\n")[0])
    ap.add_argument("root", nargs="?", default=REPO, help="folder holding results/ (default: the repository root)")
    ap.add_argument("--out", default=OUTDIR, help="output folder (default reproduce/figures/camera_ready/)")
    return ap


def save(fig, outdir, name, dpi=300):
    os.makedirs(outdir, exist_ok=True)
    out = os.path.join(outdir, name)
    fig.savefig(out + ".pdf")
    fig.savefig(out + ".png", dpi=dpi)
    print("wrote", out + ".pdf", out + ".png")
    return out
