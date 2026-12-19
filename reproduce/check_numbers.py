#!/usr/bin/env python3
"""Recompute the numbers of the paper's tables from the result files and check them cell by cell.

    python reproduce/check_numbers.py --download   # fetch results/ from the Hugging Face dataset, then check
    python reproduce/check_numbers.py              # check against an existing results/ at the repository root

Runs on CPU with requirements-analysis.txt. Every output goes to reproduce/out/, which is emptied first.

Steps, in order:
  1. readers/derived/a1, a2, a3, a6 recompute the paired audit summaries the tables read (out/derived/);
  2. tables/build_numbers.py collects the reader outputs of results/judgment_20260921/ into one registry
     (out/paper_numbers.json);
  3. tables/canonical.py picks one evaluation environment per model and pairs every trained model with the base run
     of the same environment (out/CANONICAL_MANIFEST.json);
  4. the table builders tables/build_*.py write out/*.tex, and tables/rename_display.py applies the printed names;
  5. the camera-ready blocks camera_ready/*.py rebuild the cells of the camera-ready tables that step 4 does not cover.

Two references:
  * camera-ready blocks are checked against expected/camera_ready/*.json, the values printed in the paper;
  * the tables of step 4 are checked against expected/tables/*.json, the cells of the .tex files the paper was built from.
A rebuilt .tex is turned into cells by tex_cells() below, the same parser that produced expected/tables/; the cells
are written to out/<table>.json. One line is printed per table; the exit code is 1 if any cell differs or is
missing, or if any step fails.
"""
import argparse
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
OUT = os.path.join(HERE, "out")
EXP = os.path.join(HERE, "expected")
PY = sys.executable
DATASET = "jinzijie-bupt/Accuracy-Is-Not-Evidence"

DERIVED = ["a1_public_rl_vs_qwen.py", "a2_newly_correct.py", "a3_scale.py", "a6_vc_vs_qwen.py"]
BUILDERS = ["build_tables.py",                # T1_audit, T2_objectives, T3_families
            "build_split_tables.py",          # T4_split
            "build_appendix_tables.py",       # S1-S9, S17
            "build_query_spec_table.py",      # S11_query_specificity
            "build_newly_correct_table.py",   # S12_newly_correct
            "build_order_table.py",           # S13_message_order
            "build_cd_table.py",              # S14_charades_cd
            "build_scale_newly_tables.py"]    # S15_scale, S16_newly_psi
CAMERA_READY = ["t1_main", "t2_families", "t4_checks", "t6_matrix", "t7_components", "t8_seeds_prompts",
                "t9_behaviour", "t10_beyond", "f8_unseen"]


# ------------------------------------------------------------------------------------------------ LaTeX -> cells
def _skip_group(s, i):
    """s[i] is '{' or '['; return the index just after the matching close."""
    op = s[i]
    cl = "}" if op == "{" else "]"
    depth, j = 0, i
    while j < len(s):
        c = s[j]
        if c == "\\":
            j += 2
            continue
        if c == op:
            depth += 1
        elif c == cl:
            depth -= 1
            if depth == 0:
                return j + 1
        j += 1
    raise ValueError("unbalanced group in: " + s[i:i + 80])


def _split_top(s, row_break):
    """Split at '&' (row_break=False) or at '\\\\' (row_break=True) outside braces."""
    parts, depth, start, j = [], 0, 0, 0
    while j < len(s):
        c = s[j]
        if c == "\\":
            if row_break and depth == 0 and s[j + 1:j + 2] == "\\":
                parts.append(s[start:j])
                j += 2
                if s[j:j + 1] == "[":                      # \\[2pt]
                    j = _skip_group(s, j)
                start = j
                continue
            j += 2
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
        elif c == "&" and depth == 0 and not row_break:
            parts.append(s[start:j])
            start = j + 1
        j += 1
    parts.append(s[start:])
    return parts


# macro -> (number of brace arguments, output template); the template keeps the printed content only
_UNWRAP = {"est": (3, "{0} [{1}, {2}]"), "ci": (2, "[{0}, {1}]"), "multicolumn": (3, "{2}"), "textbf": (1, "{0}"),
           "textit": (1, "{0}"), "emph": (1, "{0}"), "textcolor": (2, "{1}"), "rowcolor": (1, "")}
_MACRO = re.compile(r"\\(" + "|".join(_UNWRAP) + r")(?![A-Za-z])")
_RULES = re.compile(r"\\(?:toprule|midrule|bottomrule|hline)(?![A-Za-z])|\\cmidrule(?:\([^)]*\))?\{[^}]*\}"
                    r"|\\addlinespace(?:\[[^\]]*\])?|\\boldmath(?![A-Za-z])|\\quad(?![A-Za-z])")


def _unwrap(s):
    while True:
        m = _MACRO.search(s)
        if not m:
            return s
        n, tpl = _UNWRAP[m.group(1)]
        j, args = m.end(), []
        for _ in range(n):
            while s[j:j + 1].isspace():
                j += 1
            k = _skip_group(s, j)
            args.append(s[j + 1:k - 1])
            j = k
        s = s[:m.start()] + tpl.format(*args) + s[j:]


def norm_cell(c):
    """Printed content of one cell: formatting removed, numbers, signs and labels kept."""
    c = _RULES.sub(" ", c)
    c = _unwrap(c)
    c = c.replace("$-$", "-")
    return re.sub(r"\s+", " ", c).strip()


def _strip_comments(text):
    out = []
    for ln in text.split("\n"):
        m = re.search(r"(?<!\\)%", ln)
        out.append(ln if m is None else ln[:m.start()])
    return "\n".join(out)


def tex_cells(text):
    """Cells of every tabular in a table file. Rows are split at '\\\\', cells at '&'; only rows after the first
    \\midrule of each tabular are data rows; a row with one cell is a section heading and labels the rows below."""
    text = _strip_comments(text)
    cells, t = [], 0
    for m in re.finditer(r"^[ \t]*\\begin\{tabular\}", text, re.M):
        j = _skip_group(text, m.end())                      # column spec
        end = text.index("\\end{tabular}", j)
        body = text[j:end]
        in_body, section, r = False, "", 0
        for row in _split_top(body, row_break=True):
            if "\\midrule" in row:
                in_body = True
            if not in_body:
                continue
            parts = [norm_cell(x) for x in _split_top(row, row_break=False)]
            if len(parts) == 1:
                if parts[0]:
                    section = parts[0]
                continue
            for k, v in enumerate(parts):
                cells.append({"tabular": t, "row": r, "section": section, "label": parts[0], "col": k, "value": v})
            r += 1
        t += 1
    return cells


def line_cell_count(text):
    """Independent count of the data cells of a .tex file: per line of a tabular after its first \\midrule, the number
    of unescaped '&' plus one, for lines that end a row and hold at least one '&'."""
    n, inside, body = 0, False, False
    for ln in text.split("\n"):
        s = ln.strip()
        if s.startswith("%"):
            continue
        if s.startswith("\\begin{tabular}"):
            inside, body = True, False
            continue
        if s.startswith("\\end{tabular}"):
            inside = False
            continue
        if inside and "\\midrule" in s:
            body = True
        amp = len(re.findall(r"(?<!\\)&", s))
        if inside and body and amp and s.endswith("\\\\"):
            n += amp + 1
    return n


def tex_label(text):
    m = re.search(r"\\label\{([^}]*)\}", text)
    return m.group(1) if m else "-"


# ------------------------------------------------------------------------------------------------ steps
def run(script, cwd):
    print(">>", os.path.relpath(script, HERE).replace("\\", "/"), flush=True)
    r = subprocess.run([PY, script], cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                       encoding="utf-8", errors="replace")
    if r.returncode != 0:
        print(r.stdout[-3000:])
        raise RuntimeError(f"{os.path.basename(script)} exited with code {r.returncode}")


def build_tables():
    os.makedirs(os.path.join(OUT, "derived"), exist_ok=True)
    for s in DERIVED:
        run(os.path.join(HERE, "readers", "derived", s), REPO)
    tdir = os.path.join(HERE, "tables")
    for s in ["build_numbers.py", "canonical.py"] + BUILDERS + ["rename_display.py"]:
        run(os.path.join(tdir, s), tdir)
        if s == "build_numbers.py":
            skipped = json.load(open(os.path.join(OUT, "paper_numbers.json"), encoding="utf-8"))["skipped"]
            if skipped:
                hint = (" On Windows, enable long paths or move the repository to a shorter path: some result files"
                        " have long names." if os.name == "nt" else "")
                raise RuntimeError(f"build_numbers.py could not read {len(skipped)} source(s): {skipped[:3]}.{hint}")


def diff_cells(exp, got, key):
    g = {key(c): c["value"] for c in got}
    e = {key(c): c["value"] for c in exp}
    bad = [(k, v, g.get(k)) for k, v in e.items() if g.get(k) != v]
    bad += [(k, None, v) for k, v in g.items() if k not in e]
    return bad


def fmt(bad, show=3):
    return "; ".join(f"{' | '.join(map(str, k))}: expected {p}, rebuilt {r}" for k, p, r in bad[:show])


def check_tables():
    total = nbad = 0
    key = lambda c: (c["tabular"], c["row"], c["col"])
    for f in sorted(os.listdir(os.path.join(EXP, "tables"))):
        exp = json.load(open(os.path.join(EXP, "tables", f), encoding="utf-8"))
        stem = f[:-5]
        p = os.path.join(OUT, stem + ".tex")
        total += len(exp["cells"])
        if not os.path.exists(p):
            nbad += len(exp["cells"])
            print(f"{exp['label']:<22} {stem:<24} {len(exp['cells']):>4} cells  MISSING: {stem}.tex was not rebuilt")
            continue
        got = tex_cells(open(p, encoding="utf-8").read())
        json.dump(got, open(os.path.join(OUT, stem + ".json"), "w", encoding="utf-8", newline="\n"),
                  indent=1, ensure_ascii=False)
        bad = diff_cells(exp["cells"], got, key)
        nbad += len(bad)
        print(f"{exp['label']:<22} {stem:<24} {len(exp['cells']):>4} cells  "
              + ("OK" if not bad else f"MISMATCH {len(bad)}: " + fmt(bad)))
    return total, nbad


def load_block(key):
    spec = importlib.util.spec_from_file_location(key, os.path.join(HERE, "camera_ready", key + ".py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def check_camera_ready():
    total = nbad = 0
    key = lambda c: (c["panel"], c["row"], c["col"])
    for k in CAMERA_READY:
        exp = json.load(open(os.path.join(EXP, "camera_ready", k + ".json"), encoding="utf-8"))
        total += len(exp["cells"])
        try:
            out = load_block(k).build(REPO)
        except Exception as e:
            nbad += len(exp["cells"])
            print(f"{exp['table']:<22} {k:<24} {len(exp['cells']):>4} cells  ERROR {type(e).__name__}: {e}")
            continue
        if out.get("tex"):
            open(os.path.join(OUT, f"cr_{k}.tex"), "w", encoding="utf-8", newline="\n").write(out["tex"] + "\n")
        json.dump(out["cells"], open(os.path.join(OUT, f"cr_{k}.json"), "w", encoding="utf-8", newline="\n"),
                  indent=1, ensure_ascii=False)
        bad = diff_cells(exp["cells"], out["cells"], key)
        nbad += len(bad)
        print(f"{exp['table']:<22} {k:<24} {len(exp['cells']):>4} cells  "
              + ("OK" if not bad else f"MISMATCH {len(bad)}: " + fmt(bad)))
    return total, nbad


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--download", action="store_true", help=f"download results/ from the dataset {DATASET} first")
    args = ap.parse_args()
    if args.download:
        from huggingface_hub import snapshot_download
        snapshot_download(repo_id=DATASET, repo_type="dataset", local_dir=REPO, allow_patterns=["results/*", "results/**"])
    if not os.path.isdir(os.path.join(REPO, "results")):
        raise SystemExit("results/ not found at the repository root; run with --download")
    shutil.rmtree(OUT, ignore_errors=True)
    os.makedirs(OUT)
    failed = False
    try:
        build_tables()
    except Exception as e:
        failed = True
        print(f"ERROR: {e}")
    print("\nTables rebuilt by tables/build_*.py, checked against expected/tables/ (the .tex the paper was built from)")
    t_total, t_bad = check_tables()
    print("\nCamera-ready blocks, checked against expected/camera_ready/ (the values printed in the paper)")
    try:
        c_total, c_bad = check_camera_ready()
    except Exception:
        traceback.print_exc()
        c_total, c_bad, failed = 0, 0, True
    print(f"\ntables: {t_total} cells, {t_bad} mismatches; camera-ready: {c_total} cells, {c_bad} mismatches"
          + ("; a step failed" if failed else ""))
    sys.exit(1 if (t_bad or c_bad or failed) else 0)


if __name__ == "__main__":
    main()
