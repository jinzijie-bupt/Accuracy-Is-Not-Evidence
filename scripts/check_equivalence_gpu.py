"""GPU check that the packaged audit reproduces the research audit with a real model.

Runs the research audit script (from the git tag ``iclr2027-research-code``) and ``scripts/audit.py`` with the same
model, adapter and questions, each in its own process, and compares the outputs question by question:
the same questions must be answered correctly, and on them the clean log-likelihood, every edit's evidence and
placebo drops and every placebo draw's score must agree within ``--tol`` (default 1e-3 nats).

    DATA_ROOT=/path/with/data/charades_sta python scripts/check_equivalence_gpu.py \\
        --model Qwen/Qwen2.5-VL-7B-Instruct --adapter <adapter> --n 20 --ops mask,swap,noise --workdir /tmp/eqcheck

Needs a CUDA GPU, the Charades-STA videos under $DATA_ROOT/data/charades_sta/ and a git checkout with the tag.
Exit code 0 = equivalent, 1 = a difference above the tolerance.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import subprocess
import sys
import tarfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TAG = "iclr2027-research-code"
RESEARCH_AUDIT = "code/14Ln_native_sentinel_probe_r8.py"


def extract_research_code(dst):
    blob = subprocess.run(["git", "-C", ROOT, "archive", "--format=tar", TAG, "code"], check=True,
                          capture_output=True).stdout
    with tarfile.open(fileobj=io.BytesIO(blob)) as tf:
        tf.extractall(dst)
    return os.path.join(dst, RESEARCH_AUDIT)


def compare(old_rows, new_rows, ops, tol):
    """Per-question comparison; returns (report dict, ok)."""
    o = {int(r["qid"]): r for r in old_rows}
    n = {int(r["qid"]): r for r in new_rows}
    rep = {"n_old": len(o), "n_new": len(n), "qid_sets_equal": sorted(o) == sorted(n), "hit_mismatch": [],
           "pred_mismatch": [], "compared": 0, "max_abs_diff": {}, "over_tol": []}
    worst = {}

    def upd(key, a, b, q):
        d = abs(float(a) - float(b))
        worst[key] = max(worst.get(key, 0.0), d)
        if d > tol:
            rep["over_tol"].append({"qid": q, "field": key, "old": a, "new": b, "abs_diff": d})

    for q in sorted(set(o) & set(n)):
        a, b = o[q], n[q]
        if a.get("hit") != b.get("hit"):
            rep["hit_mismatch"].append(q)
            continue
        if a.get("pred") != b.get("pred"):
            rep["pred_mismatch"].append(q)
        if a.get("hit") != 1:
            continue
        rep["compared"] += 1
        upd("lp_clean_sum", a["lp_clean_sum"], b["lp_clean_sum"], q)
        for op in ops:
            upd(f"{op}_drop_evid", a[f"{op}_drop_evid"], b[f"{op}_drop_evid"], q)
            upd(f"{op}_drop_rand", a[f"{op}_drop_rand"], b[f"{op}_drop_rand"], q)
            for i, (x, y) in enumerate(zip(a[f"{op}_rand_sums"], b[f"{op}_rand_sums"])):
                upd(f"{op}_rand_sums", x, y, q)
            if a[f"{op}_rand_idx"] != b[f"{op}_rand_idx"] or a[f"{op}_donor"] != b[f"{op}_donor"]:
                rep["over_tol"].append({"qid": q, "field": f"{op}_rand_idx/donor", "old": None, "new": None})
    rep["max_abs_diff"] = worst
    ok = rep["qid_sets_equal"] and not rep["hit_mismatch"] and not rep["over_tol"] and rep["compared"] > 0
    return rep, ok


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", default=None, help="adapter folder (with adapter_model.safetensors at its top)")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--ops", default="mask,swap")
    ap.add_argument("--prompt-style", default="timer1_default")
    ap.add_argument("--answer-style", default="timer1")
    ap.add_argument("--image-patch-size", type=int, default=14)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--tol", type=float, default=1e-3)
    ap.add_argument("--workdir", required=True)
    ap.add_argument("--research-code", default=None,
                    help="folder holding the tag's code/ (default: extract it from the git tag)")
    args = ap.parse_args(argv)
    if not os.environ.get("DATA_ROOT"):
        ap.error("set DATA_ROOT (the folder holding data/charades_sta/)")
    os.makedirs(args.workdir, exist_ok=True)
    if args.research_code:
        old_script = os.path.join(args.research_code, RESEARCH_AUDIT)
    else:
        old_script = extract_research_code(os.path.join(args.workdir, "research_code"))
    anno = os.path.join(os.environ["DATA_ROOT"], "data", "charades_sta", "anno", "charades_sta_test.txt")
    common = ["--model", args.model, "--anno", anno, "--n", str(args.n), "--offset", str(args.offset),
              "--ops", args.ops, "--prompt-style", args.prompt_style, "--answer-style", args.answer_style,
              "--image-patch-size", str(args.image_patch_size), "--gpu", str(args.gpu)]
    if args.adapter:
        common += ["--adapter", args.adapter]
    out_old = os.path.join(args.workdir, "research_audit.json")
    out_new = os.path.join(args.workdir, "package_audit.json")
    subprocess.run([sys.executable, old_script] + common + ["--out", out_old], check=True)
    subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "audit.py")] + common
                   + ["--out", out_new], check=True)  # keeps the adapter key check: a mismatch would be a silent no-op
    rep, ok = compare(json.load(open(out_old)), json.load(open(out_new)), [o for o in args.ops.split(",") if o], args.tol)
    rep["tol"] = args.tol
    rep["result"] = "EQUIVALENT" if ok else "DIFFERENT"
    json.dump(rep, open(os.path.join(args.workdir, "equivalence_report.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in rep.items() if k != "over_tol"}, indent=1))
    if rep["over_tol"]:
        print(f"{len(rep['over_tol'])} values above tolerance; first: {rep['over_tol'][:3]}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
