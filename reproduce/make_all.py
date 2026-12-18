#!/usr/bin/env python3
"""Rebuild the data tables and data figures of the paper from the result files of the Hugging Face dataset.

    python reproduce/make_all.py --download      # fetch results/ from the dataset, then build everything
    python reproduce/make_all.py                 # build everything from an existing results/
    python reproduce/make_all.py --only main     # one group (see GROUPS)
    python reproduce/make_all.py --tables        # tables only

Runs on CPU with requirements-analysis.txt. Outputs go to reproduce/tables/ (LaTeX) and reproduce/figures/.

Steps: build_numbers_v2.py collects every reader product into tables/paper_numbers_v2.json; canonical_v3.py picks
one evaluation environment per model and pairs every trained model with a base run from the same environment;
the table builders write tables/*.tex; rename_display_v3.py applies the display names used in the paper;
plot_figs_v6.py draws the data figures. The qualitative-case figure additionally needs the Charades-STA videos
listed in assets/source_videos/REAL_CASES_MANIFEST_20260922.json in that folder and is skipped without them.

camera_ready/make_camera_ready.py then rebuilds the camera-ready table blocks these builders do not cover, from
results/camera_ready/, and checks every rebuilt cell against the value printed in the paper (exit code 1 on any
difference); camera_ready/make_figures.py redraws the camera-ready data figures into figures/camera_ready/.
"""
import argparse
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
S = os.path.join(HERE, "scripts")
CR = os.path.join(HERE, "camera_ready")
PY = sys.executable
DATASET = "jinzijie-bupt/Accuracy-Is-Not-Evidence"

PREREQ = ["build_numbers_v2.py", "canonical_v3.py"]
GROUPS = {   # group -> table builders, with the files each one writes to tables/
    "main": ["build_tables_v3.py"],                   # T1_audit, T2_objectives, T3_families
    "split": ["build_split_tables_v3.py"],            # T4_split
    "appendix": ["build_appendix_tables_v3.py"],      # S1-S9, S17
    "query": ["build_query_spec_table_v3.py"],        # S11_query_specificity
    "newly": ["build_newly_correct_table_v3.py"],     # S12_newly_correct
    "order": ["build_order_table_v3.py"],             # S13_message_order
    "cd": ["build_cd_table_v3.py"],                   # S14_charades_cd
    "scale": ["build_scale_newly_tables_v3.py"],      # S15_scale, S16_newly_psi
}
FIGS = ["fig1_map", "fig2_findings", "fig5_mechanism", "fig6_dose", "fig5_readouts", "fig9_ood", "fig10_dynamics"]


def run(args):
    print(">>", " ".join(os.path.basename(a) for a in args[1:]), flush=True)
    subprocess.run(args, check=True, cwd=S)


def download():
    from huggingface_hub import snapshot_download
    snapshot_download(repo_id=DATASET, repo_type="dataset", local_dir=REPO, allow_patterns=["results/*", "results/**"])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--download", action="store_true", help=f"download results/ from the dataset {DATASET} first")
    ap.add_argument("--tables", action="store_true", help="tables only")
    ap.add_argument("--figures", action="store_true", help="figures only")
    ap.add_argument("--only", choices=sorted(GROUPS) + ["camera_ready", "figures"], default=None, help="one group")
    args = ap.parse_args()
    if args.download:
        download()
    if not os.path.isdir(os.path.join(REPO, "results")):
        raise SystemExit("results/ not found at the repository root; run with --download")
    for d in ("tables", "figures/data", "figures/data_redesign_v3", "figures/data_redesign_v4"):
        os.makedirs(os.path.join(HERE, d), exist_ok=True)

    do_tables = not args.figures and args.only != "figures"
    do_figs = not args.tables and (args.only in (None, "figures"))
    if do_tables and args.only != "camera_ready":
        builders = GROUPS[args.only] if args.only else [b for g in GROUPS.values() for b in g]
        for s in PREREQ + builders + ["rename_display_v3.py"]:
            run([PY, os.path.join(S, s)])
    if args.only in (None, "camera_ready", "figures"):   # make_figures.py reads two of its cell files
        run([PY, os.path.join(CR, "make_camera_ready.py"), "--root", REPO])
    if do_figs:
        if args.figures or args.only == "figures":
            for s in PREREQ:
                run([PY, os.path.join(S, s)])
        figs = list(FIGS)
        man = json.load(open(os.path.join(HERE, "assets", "source_videos", "REAL_CASES_MANIFEST_20260922.json"),
                             encoding="utf-8"))
        vids = {c["video"] for c in man["cases"]}
        if all(os.path.exists(os.path.join(HERE, "assets", "source_videos", v)) for v in vids):
            figs.append("fig8_cases")
        else:
            print("   fig8_cases skipped: place", sorted(vids), "in reproduce/assets/source_videos/")
        run([PY, os.path.join(S, "plot_figs_v6.py")] + figs)
        run([PY, os.path.join(CR, "make_figures.py"), "--root", REPO])
    print("done")


if __name__ == "__main__":
    main()
