#!/usr/bin/env python3
"""Rebuild the camera-ready table blocks and figure that the older builders of make_all.py do not cover.

    python reproduce/camera_ready/make_camera_ready.py            # tables, then check against the printed paper
    python reproduce/camera_ready/make_camera_ready.py --plot     # also redraw Figure 8 (needs matplotlib)
    python reproduce/camera_ready/make_camera_ready.py --figures  # also redraw every data figure (make_figures.py)

Reads results/camera_ready/ from the Hugging Face dataset (make_all.py --download fetches it) and a few files of
results/judgment_20260921/. For every key it writes reproduce/tables/cr_<key>.tex (the LaTeX rows) and compares each
rebuilt cell with expected/<key>.json, the value printed in the paper. Exit code 1 if any cell differs.

    key               paper                                     rebuilt cells
    t1_main           Table 1                                   all
    t2_families       Table 2, cells not in S1/S2/S8/S17/T3     QVHighlights and unseen-edit cells of three bases, lower block
    t4_checks         Table 4 (a)-(d)                           (e) is S15_scale.tex
    t6_matrix         Table 6, cells not in T1_audit/S1/S12/S16 600-question block
    t7_components     Table 7 (b)                               (a) is S7/S1
    t8_seeds_prompts  Table 8                                   all
    t9_behaviour      Table 9, cells not in S6/T4_split         lower block of (a), (c), (d)
    t10_beyond        Table 10 (a) last block, (c)-(e)          (b) is S14, (a) first blocks are S8
    f8_unseen         Figure 8                                  every plotted and printed value
"""
import argparse
import importlib.util
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
KEYS = ["t1_main", "t2_families", "t4_checks", "t6_matrix", "t7_components", "t8_seeds_prompts", "t9_behaviour",
        "t10_beyond", "f8_unseen"]


def load(key):
    spec = importlib.util.spec_from_file_location(key, os.path.join(HERE, "blocks", key + ".py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default=REPO, help="folder holding results/ (default: the repository root)")
    ap.add_argument("--plot", action="store_true", help="also redraw Figure 8 into reproduce/figures/camera_ready/")
    ap.add_argument("--figures", action="store_true",
                    help="also redraw every camera-ready data figure (make_figures.py) into reproduce/figures/camera_ready/")
    ap.add_argument("--videos", default=None, help="with --figures: folder with the source videos of fig_app_cases")
    ap.add_argument("--only", choices=KEYS, nargs="*", default=None)
    args = ap.parse_args()
    if not os.path.isdir(os.path.join(args.root, "results", "camera_ready")):
        raise SystemExit("results/camera_ready/ not found; run reproduce/make_all.py --download first")
    tdir = os.path.join(REPO, "reproduce", "tables")
    os.makedirs(tdir, exist_ok=True)
    total = bad = 0
    for key in args.only or KEYS:
        m = load(key)
        out = m.build(args.root)
        got = {(c["panel"], c["row"], c["col"]): c["value"] for c in out["cells"]}
        exp = json.load(open(os.path.join(HERE, "expected", key + ".json"), encoding="utf-8"))
        diff = [(k, c["value"], got.get(k)) for c in exp["cells"]
                for k in [(c["panel"], c["row"], c["col"])] if got.get(k) != c["value"]]
        total += len(exp["cells"])
        bad += len(diff)
        if out.get("tex"):
            open(os.path.join(tdir, f"cr_{key}.tex"), "w", encoding="utf-8", newline="\n").write(out["tex"] + "\n")
        json.dump(out["cells"], open(os.path.join(tdir, f"cr_{key}_cells.json"), "w", encoding="utf-8", newline="\n"),
                  indent=1, ensure_ascii=False)
        print(f"{exp['table']:<10} {key:<17} {len(exp['cells']):>4} cells  "
              + ("OK" if not diff else f"MISMATCH {len(diff)}: " + "; ".join(f"{' | '.join(k)}: printed {p}, rebuilt {r}" for k, p, r in diff[:3])))
    print(f"total {total} cells, {bad} mismatches")
    figbad = 0
    if args.figures:
        sys.path.insert(0, HERE)
        import make_figures
        figbad = make_figures.main(["--root", args.root] + (["--videos", args.videos] if args.videos else []))
    elif args.plot:
        odir = os.path.join(REPO, "reproduce", "figures", "camera_ready")
        os.makedirs(odir, exist_ok=True)
        load("f8_unseen").plot(args.root, odir)
        print("Figure 8 ->", odir)
    sys.exit(1 if bad or figbad else 0)


if __name__ == "__main__":
    main()
