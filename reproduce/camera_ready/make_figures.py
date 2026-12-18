#!/usr/bin/env python3
"""Redraw the camera-ready data figures into reproduce/figures/camera_ready/.

    python reproduce/camera_ready/make_figures.py [--root ROOT] [--out DIR] [--only NAME ...] [--videos DIR]

Called by make_camera_ready.py --figures after the tables are rebuilt (two figures read
reproduce/tables/cr_t4_checks_cells.json and cr_t9_behaviour_cells.json). Each figure runs in its own Python process
so that one figure's style settings cannot leak into the next. Needs matplotlib (requirements-analysis.txt);
fig_app_cases also needs opencv-python-headless, PyMuPDF and two Charades-STA test videos (skipped without them).

    name              paper                                        script
    fig1_teaser       Figure 1: charts (b), (c); values of (a)     figures/fig1_teaser.py
    fig2_method       Figure 2: printed values only                figures/fig2_method.py
    fig_routes        Figure 3                                     figures/fig_routes.py
    fig_objective     Figure 4                                     figures/fig_objective.py
    fig_behaviour     Figure 5                                     figures/fig_behaviour.py
    fig_app_cases     Figure 6 (Appendix B)                        figures/fig_app_cases.py
    fig_app_alpha     Figure 7 (Appendix D)                        figures/fig_app_alpha.py
    fig_app_unseen    Figure 8 (Appendix F)                        blocks/f8_unseen.py --plot
    fig_app_dynamics  Appendix D, "Training dynamics" (its numbers) figures/fig_app_dynamics.py
The composed layouts of Figures 1 and 2 (video frames, icons, schematic panels) are not in this repository.
"""
import argparse
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(REPO, "reproduce", "figures", "camera_ready")
FIGS = ["fig1_teaser", "fig2_method", "fig_routes", "fig_objective", "fig_behaviour", "fig_app_alpha",
        "fig_app_dynamics", "fig_app_cases", "fig_app_unseen"]


def run(name, root, out, videos):
    if name == "fig_app_unseen":
        cmd = [sys.executable, os.path.join(HERE, "blocks", "f8_unseen.py"), root, "--plot", out]
        quiet = True   # f8_unseen.py also prints its table cells
    else:
        cmd = [sys.executable, os.path.join(HERE, "figures", name + ".py"), root, "--out", out]
        if name == "fig_app_cases" and videos:
            cmd += ["--videos", videos]
        quiet = False
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    lines = [ln for ln in p.stdout.splitlines() if not quiet or ln.startswith("wrote")]
    lines += [ln for ln in p.stderr.splitlines() if not ln.startswith("findfont:")]
    for ln in lines:
        print("   ", ln)
    return p.returncode


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default=REPO, help="folder holding results/ (default: the repository root)")
    ap.add_argument("--out", default=OUT, help="output folder (default reproduce/figures/camera_ready/)")
    ap.add_argument("--only", choices=FIGS, nargs="*", default=None)
    ap.add_argument("--videos", default=None, help="folder with the source videos of fig_app_cases")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    bad = []
    for name in a.only or FIGS:
        print(name)
        if run(name, a.root, a.out, a.videos):
            bad.append(name)
    print(f"figures -> {a.out}" + (f"; FAILED: {', '.join(bad)}" if bad else ""))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
