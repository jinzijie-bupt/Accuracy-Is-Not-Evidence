"""Camera-ready figure style (ICLR 2027, "Accuracy Is Not Evidence").

One visual system for every figure. Colour roles (each colour means one thing in every figure):
  OURS        our placebo-controlled objective (the only saturated hue)
  OURS_TEXT   OURS darkened for text (>= 4.5:1 on white)
  OURS_TINT   light OURS fill (table rows, bands, highlight boxes)
  ACC         models trained for accuracy (SFT, IoU-GRPO, public checkpoints)
  ACC_LIGHT   public / secondary accuracy-trained models
  BASE        the untrained base model (hollow marker)
  EVENT       masking the event frames (warm)
  PLACEBO     masking as many frames elsewhere (cool)
  EVENT_TEXT, PLACEBO_TEXT  text-safe versions
  BAND        seed-to-seed resolution band for Gamma
  INK, INK2   near-black text, secondary text
  BAR_BG      dark title bars (variant C only)

Three variants: A clean sans, B Georgia bold saturated (the one the paper uses), C dark accents.
Printed sizes at final width (ICLR text width 5.5 in): 7 pt ticks/values, 8 pt labels, 9 pt bold panel titles.
"""
from pathlib import Path

FULL_IN = 5.5     # ICLR text width
HALF_IN = 2.65

FS_SMALL, FS_BASE, FS_LARGE = 7.0, 8.0, 9.0

# optional folder reproduce/camera_ready/fonts/: any *.ttf placed there (e.g. Inter) is registered first.
# The repository ships no font files. Variant B needs Georgia (a system font on Windows and macOS); without it the
# figures fall back to DejaVu Serif, which ships with matplotlib: geometry and numbers are unchanged, glyph shapes
# and text widths differ.
FONT_DIR = Path(__file__).resolve().parent.parent / "fonts"
FALLBACK = {"Inter": "DejaVu Sans", "Georgia": "DejaVu Serif"}

# --- variant A: clean sans, one deep teal-green -------------------------------------------------------------
A_OURS = "#0E7C66"
A_OURS_TEXT = "#0B6654"
A_OURS_TINT = "#E3F2EE"
A_ACC = "#6B7280"
A_ACC_LIGHT = "#A8AFB9"
A_BASE = "#374151"
A_EVENT = "#E0861A"
A_EVENT_TEXT = "#A85C05"
A_PLACEBO = "#3B7DD8"
A_PLACEBO_TEXT = "#225FB3"
A_BAND = "#EEF0F3"
A_INK = "#1F2328"
A_INK2 = "#57606A"
A_BAR_BG = "#1F2328"

# --- variant B: Georgia bold, full saturation (used in the paper) ---------------------------------------------
B_OURS = "#34A853"
B_OURS_TEXT = "#1B7034"
B_OURS_TINT = "#E6F4EA"
B_ACC = "#80868B"
B_ACC_LIGHT = "#BDC1C6"
B_BASE = "#3C4043"
B_EVENT = "#F29900"
B_EVENT_TEXT = "#A15800"
B_PLACEBO = "#4285F4"
B_PLACEBO_TEXT = "#1759BC"
B_BAND = "#EEF0F2"
B_INK = "#202124"
B_INK2 = "#5F6368"
B_BAR_BG = "#202124"

# --- variant C: light page, dark title bars (matches a dark homepage) ----------------------------------------
C_OURS = "#059669"
C_OURS_TEXT = "#047857"
C_OURS_TINT = "#E1F4EC"
C_ACC = "#64748B"
C_ACC_LIGHT = "#A3AEBD"
C_BASE = "#334155"
C_EVENT = "#F59E0B"
C_EVENT_TEXT = "#B45309"
C_PLACEBO = "#3B82F6"
C_PLACEBO_TEXT = "#1D4ED8"
C_BAND = "#EDF0F4"
C_INK = "#0F172A"
C_INK2 = "#475569"
C_BAR_BG = "#0F172A"

FONTS = {"A": ("Inter", "normal"), "B": ("Georgia", "bold"), "C": ("Inter", "normal")}


def palette(v):
    g = globals()
    keys = ["OURS", "OURS_TEXT", "OURS_TINT", "ACC", "ACC_LIGHT", "BASE", "EVENT", "EVENT_TEXT", "PLACEBO",
            "PLACEBO_TEXT", "BAND", "INK", "INK2", "BAR_BG"]
    return {k: g[f"{v}_{k}"] for k in keys}


def use(v):
    """Apply rcParams for variant v ('A', 'B', 'C'); returns the palette dict."""
    import matplotlib as mpl
    from matplotlib import font_manager as fm
    import matplotlib._mathtext as mt
    for f in FONT_DIR.glob("*.ttf"):
        fm.fontManager.addfont(str(f))
    fam, weight = FONTS[v]
    try:
        fm.findfont(fm.FontProperties(family=fam), fallback_to_default=False)
    except ValueError:
        print(f"crstyle: font {fam!r} not found; using {FALLBACK[fam]!r} (text widths will differ from the paper)")
        fam = FALLBACK[fam]
    P = palette(v)
    mpl.rcParams.update({
        "font.family": fam, "font.weight": weight, "font.size": FS_BASE,
        "axes.labelweight": weight, "axes.titleweight": "bold",
        "axes.edgecolor": P["INK2"], "axes.labelcolor": P["INK"], "text.color": P["INK"],
        "xtick.color": P["INK2"], "ytick.color": P["INK2"],
        "xtick.labelsize": FS_SMALL, "ytick.labelsize": FS_SMALL, "axes.labelsize": FS_BASE,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "mathtext.fontset": "custom", "mathtext.rm": fam, "mathtext.it": f"{fam}:italic",
        "mathtext.bf": f"{fam}:bold",
        "savefig.dpi": 600,
    })
    mt.SHRINK_FACTOR = 0.75
    return P
