# Accuracy Is Not Evidence: Measuring and Training Evidence Dependence in Video Temporal Grounding

🎉 **Accepted at ICLR 2027!**

**[Zijie Jin](https://jinzijie-bupt.github.io/)**<sup>1</sup>, **Shuai Zhao**<sup>1,†</sup>, **Haoran Tao**<sup>2</sup>, **Chaomin Huang**<sup>3</sup>, **Liwen Luo**<sup>4</sup>

<sup>1</sup>Beijing University of Posts and Telecommunications &nbsp; <sup>2</sup>Institute of Automation, Chinese Academy of Sciences &nbsp; <sup>3</sup>Peking University &nbsp; <sup>4</sup>Independent Researcher &nbsp; <sup>†</sup>Corresponding author

[![Homepage](https://img.shields.io/badge/Homepage-Project_page-2ea44f?logo=data%3Aimage%2Fsvg%2Bxml%3Bbase64%2CPHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHdpZHRoPSI5NiIgaGVpZ2h0PSI5NiIgdmlld0JveD0iMCAwIDMyIDMyIj48cGF0aCBmaWxsPSIjODNjYmZmIiBkPSJNMiAxNkMyIDguMjggOC4yOCAyIDE2IDJzMTQgNi4yOCAxNCAxNHMtNi4yOCAxNC0xNCAxNFMyIDIzLjcyIDIgMTZtMi4wNDEtMWgzLjk5YTE2IDE2IDAgMCAxIDEuMTI5LTVINS42MDlhMTEuOSAxMS45IDAgMCAwLTEuNTY4IDVtNS45OTQgMEgxNXYtNWgtMy42NTRhMTQgMTQgMCAwIDAtMS4zMSA1TTE1IDE3aC00Ljk2NWExNCAxNCAwIDAgMCAxLjMxIDVIMTV6bTAgN2gtMi40OTRBMTQgMTQgMCAwIDAgMTUgMjYuNzN6bTQuMDA1IDMuNjJBMTIgMTIgMCAwIDAgMjQuOTQgMjRoLTMuMDc0YTE2IDE2IDAgMCAxLTIuODYgMy42Mk0yMi44NCAyMmgzLjU1di4wMDJBMTEuOSAxMS45IDAgMCAwIDI3Ljk1OSAxN2gtMy45OWExNiAxNiAwIDAgMS0xLjEzIDVtLS44NzUtNUgxN3Y1aDMuNjU0YTE0IDE0IDAgMCAwIDEuMzEtNW0yLjAwNC0yaDMuOTlhMTEuOSAxMS45IDAgMCAwLTEuNTY5LTUuMDAyVjEwaC0zLjU1YTE2IDE2IDAgMCAxIDEuMTMgNW0tMy4zMTUtNUgxN3Y1aDQuOTY1YTE0IDE0IDAgMCAwLTEuMzEtNW0xLjIxMi0yaDMuMDczYTEyIDEyIDAgMCAwLTUuOTI2LTMuNjE4QTE2IDE2IDAgMCAxIDIxLjg2NSA4TTE3IDUuMjdWOGgyLjQ5NEExNCAxNCAwIDAgMCAxNyA1LjI3bS0yIDBBMTQgMTQgMCAwIDAgMTIuNTA2IDhIMTV6TTE3IDI0djIuNzNBMTQgMTQgMCAwIDAgMTkuNDk0IDI0ek01LjYwOSAyMmgzLjU1NGExNiAxNiAwIDAgMS0xLjEzMi01SDQuMDRjLjE1IDEuODEuNzAzIDMuNTA2IDEuNTY4IDVNMTMgMjcuNjIxQTE2IDE2IDAgMCAxIDEwLjE0IDI0SDcuMDZhMTIgMTIgMCAwIDAgNS45NDEgMy42MjFNMTAuMTM0IDhhMTYgMTYgMCAwIDEgMi44NTMtMy42MTdBMTIgMTIgMCAwIDAgNy4wNjEgOHoiLz48L3N2Zz4%3D)](https://jinzijie-bupt.github.io/Accuracy-Is-Not-Evidence/)
[![Paper](https://img.shields.io/badge/arXiv-2611.30320-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2611.30320)
[![Models](https://img.shields.io/badge/Hugging_Face-Models-ffd21e?logo=huggingface&logoColor=ffd21e)](https://huggingface.co/collections/jinzijie-bupt/accuracy-is-not-evidence-6b2cde09de83231e77da9de4)
[![Data](https://img.shields.io/badge/Hugging_Face-Data-ffd21e?logo=huggingface&logoColor=ffd21e)](https://huggingface.co/datasets/jinzijie-bupt/Accuracy-Is-Not-Evidence)

<p align="center"><img src="docs/static/images/teaser.png" width="80%"></p>

In video temporal grounding, a correct interval can come from finding the event, answering blind or fitting one annotation style, and Recall at IoU scores them alike. We measure **evidence dependence**, how much the answer rests on the event's frames. The fixed-answer audit edits either the frames inside the annotated interval or, as a placebo, as many frames elsewhere in the same video, and compares the two drops in the annotated answer's likelihood. Post-training for accuracy leaves evidence dependence where it was. Because the comparison is a difference of the model's own likelihoods, we can train on it. The placebo-controlled objective raises evidence dependence in all five base models we train, and added to IoU-reward training it keeps the accuracy gain.

This repository holds the `evidence_audit` package (audit, edits, training objective, evaluation), command-line scripts, one training configuration per released model, and a script that recomputes the numbers of the paper's tables from the released results.

## Installation

```bash
git clone https://github.com/jinzijie-bupt/Accuracy-Is-Not-Evidence
cd Accuracy-Is-Not-Evidence
pip install -r requirements-tf5.txt      # or requirements-tf451.txt, see the model table
pip install -e .
```

Two software stacks were used, and each adapter must be loaded on a stack its model card names:
`requirements-tf5.txt` (transformers 5) and `requirements-tf451.txt` (transformers 4.51).
`requirements-analysis.txt` covers `reproduce/check_numbers.py` (CPU only).

Videos and annotations are read from `$DATA_ROOT/data/charades_sta/` (`anno/charades_sta_test.txt` and the `Charades_v1_480/` videos). Every script also takes `--anno` and `--video-dir`.

## Quick start

Audit a released model and its base on the first 200 Charades-STA test questions, then compare them:

```python
from evidence_audit import audit_model, data, gamma, load_model

every = data.load_charades_sta()                  # Charades-STA test questions
items = every[:200]
rows = {}
for name, adapter in [("base", None), ("trained", "jinzijie-bupt/evidence-audit-qwen7b-pc-a05-s0")]:
    proc, model = load_model("Qwen/Qwen2.5-VL-7B-Instruct", adapter,
                             subfolder="transformers-v5" if adapter else None)   # transformers 5 stack
    rows[name] = audit_model(model, proc, items, video_dir=data.charades_video_dir(),
                             all_videos=data.video_list(every), ops=["mask", "swap"])
    del proc, model
print(gamma(rows["base"], rows["trained"])["per_op"])
```

The same from the command line:

```bash
python scripts/audit.py --model Qwen/Qwen2.5-VL-7B-Instruct --n 200 --out runs/base.json
python scripts/audit.py --model Qwen/Qwen2.5-VL-7B-Instruct --adapter jinzijie-bupt/evidence-audit-qwen7b-pc-a05-s0 \
    --subfolder transformers-v5 --n 200 --out runs/pc.json
python scripts/audit.py --gamma runs/base.json runs/pc.json
```

Each audit record holds, for every question answered correctly, the evidence drop and the placebo drop of the annotated answer's log-likelihood under each edit. `--ops` also accepts the edits never used in training (`noise`, `pscram`, `gblur`, `freeze`, `occlude`).

## Models

LoRA adapters, one repository each. Every model card lists the tables and figures the model appears in. The training settings are in `configs/<model>.yaml`.

| Model | Base | Training | transformers |
|---|---|---|---|
| [`evidence-audit-qwen7b-pc-a05-s0`](https://huggingface.co/jinzijie-bupt/evidence-audit-qwen7b-pc-a05-s0) | Qwen2.5-VL-7B-Instruct | placebo-controlled objective, α = 0.5 (main model) | 4.51; 5 with `subfolder="transformers-v5"` |
| [`evidence-audit-timezero7b-pc-a05-s0`](https://huggingface.co/jinzijie-bupt/evidence-audit-timezero7b-pc-a05-s0) | TimeZero-Charades-7B | placebo-controlled objective, α = 0.5 | 5 |
| [`evidence-audit-timer1-7b-pc-a05-s0`](https://huggingface.co/jinzijie-bupt/evidence-audit-timer1-7b-pc-a05-s0) | Time-R1-7B | placebo-controlled objective, α = 0.5 | 5 |
| [`evidence-audit-videochatr1-7b-pc-a05-s0`](https://huggingface.co/jinzijie-bupt/evidence-audit-videochatr1-7b-pc-a05-s0) | VideoChat-R1-7B | placebo-controlled objective, α = 0.5 | 4.51; 5 with `subfolder="transformers-v5"` |
| [`evidence-audit-timelens8b-pc-a05-s0`](https://huggingface.co/jinzijie-bupt/evidence-audit-timelens8b-pc-a05-s0) | TimeLens-8B | placebo-controlled objective, α = 0.5 | 5 |
| [`evidence-audit-qwen7b-iougrpo-pc-lam001-s0`](https://huggingface.co/jinzijie-bupt/evidence-audit-qwen7b-iougrpo-pc-lam001-s0) | Qwen2.5-VL-7B-Instruct | IoU-GRPO plus the placebo-controlled term, λ = 0.01 | 4.51 |
| [`evidence-audit-timezero7b-iougrpo-pc-lam001-s0`](https://huggingface.co/jinzijie-bupt/evidence-audit-timezero7b-iougrpo-pc-lam001-s0) | TimeZero-Charades-7B | IoU-GRPO plus the placebo-controlled term, λ = 0.01 | 4.51 |
| [`evidence-audit-qwen7b-sft-s0`](https://huggingface.co/jinzijie-bupt/evidence-audit-qwen7b-sft-s0) | Qwen2.5-VL-7B-Instruct | SFT baseline | 4.51; 5 with `subfolder="transformers-v5"` |
| [`evidence-audit-qwen7b-iougrpo-2fps-s0`](https://huggingface.co/jinzijie-bupt/evidence-audit-qwen7b-iougrpo-2fps-s0) | Qwen2.5-VL-7B-Instruct | IoU-GRPO baseline at 2 fps | 4.51 |

An adapter saved under one transformers version loads as a silent no-op under the other. `load_model` and the scripts check the adapter's module names and stop on a mismatch; `evidence_audit.models.convert_adapter_keys` converts a 4.51 adapter to transformers 5 names.

## Reproducing

**Measurements and training** (CUDA GPU). Run each model on a stack its model card names; the base model of a comparison runs on the same stack.

| Step | Command | Stack |
|---|---|---|
| Likelihood audit | `python scripts/audit.py --model <base> [--adapter <adapter>] --n 200 --out <file>` | either |
| Accuracy (R@0.5) | `python scripts/evaluate.py accuracy --model <base> [--adapter <adapter>] --out <file>` | either |
| Black video, mismatched query | `evaluate.py accuracy ... --video-op black`, `... --query-op foreign --query-seed 0` | either |
| Answers regenerated under edits | `python scripts/evaluate.py generation --model <base> [--adapter <adapter>] --ops none,mask_evid,mask_rand,swap_evid,swap_rand --out <file>` | either |
| TimeLens-Bench | `python scripts/evaluate.py timelens-bench --model <base> --anno <split json> --video-dir <dir> --out <file>` | either |
| Readouts | `python scripts/evaluate.py read-accuracy <file>`, `read-paired`, `read-generation`, `read-evidence-share`; `python scripts/audit.py --gamma <base> <trained>` | any (CPU) |
| Placebo-controlled objective, SFT | `python scripts/train.py --config configs/<model>.yaml --out runs/<model>` | as in the config |
| IoU-GRPO, with or without the placebo term | `python scripts/train_iougrpo.py --config configs/<model>.yaml --out runs/<model>` | 4.51 |

TimeLens-8B runs take `--prompt-style timelens --answer-style timelens --image-patch-size 16`, VideoChat-R1 runs `--prompt-style vchat --answer-style vchat`. The IoU-GRPO configs use FlashAttention-2.

**Checking the numbers of the paper** (CPU, `pip install -r requirements-analysis.txt`):

```bash
python reproduce/check_numbers.py --download   # fetch results/ from the dataset, recompute the tables, compare cell by cell
```

The script recomputes the tables from the per-question outputs in the dataset's `results/` and compares 3,074 cells: the 733 cells of the camera-ready blocks and Figure 8 with the values printed in the paper, and the other 2,341 with the table files the paper was built from. It prints one line per table, writes the rebuilt cells to `reproduce/out/`, and exits with code 1 on any difference. On Windows, enable long paths or clone to a short path, since some result files have long names.

**Tests.** `pytest tests` checks on CPU that the package gives the same numbers as the research code (it reads the code from the git tag below). `scripts/check_equivalence_gpu.py` runs both audits on a GPU with a real model and compares them question by question.

## Repository layout

| Path | Content |
|---|---|
| `evidence_audit/` | `edits.py` (evidence, placebo and unseen edits), `audit.py` (likelihood audit and Γ), `objective.py` (placebo-controlled objective, Group-DRO, IoU-GRPO terms), `models.py` (prompts, parsing, loading, scoring), `data.py` (video decoding, question sets), `readouts.py` (bootstrap readouts over videos) |
| `scripts/` | `audit.py`, `evaluate.py`, `train.py`, `train_iougrpo.py`, `check_equivalence_gpu.py` |
| `configs/` | One training configuration per released model: base model, transformers version and every training flag |
| `data_ids/` | Training pair pool (training uses its first 2,400 lines), the 200-question audit set, the 600-question audit sample, the generation set, placebo draws, query pairings and Charades-CD items |
| `reproduce/` | `check_numbers.py`, the readers and table builders it runs, and the expected values it compares with |
| `tests/` | CPU equivalence tests against the research code |
| `docs/` | Project page |

## Research code

The code exactly as it was run for the paper, including the scripts of the appendix experiments, is kept at the git tag [`iclr2027-research-code`](https://github.com/jinzijie-bupt/Accuracy-Is-Not-Evidence/tree/iclr2027-research-code).

## License

Apache-2.0 (`LICENSE`) covers the code written for this paper. Third-party material keeps its own license: the base models (Qwen2.5-VL, Qwen3-VL, TimeZero, Time-R1, VideoChat-R1, TimeLens-8B), the datasets (Charades-STA, Charades-CD, QVHighlights and TimeLens-Bench) whose question identifiers, queries and timestamps appear in `data_ids/` and `results/`, and the prompt templates of the public models' own evaluation code, reproduced as `--prompt-style` options.

## Citation

```bibtex
@inproceedings{jin2027accuracy,
  title     = {Accuracy Is Not Evidence: Measuring and Training Evidence Dependence in Video Temporal Grounding},
  author    = {Jin, Zijie and Zhao, Shuai and Tao, Haoran and Huang, Chaomin and Luo, Liwen},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027}
}
```
