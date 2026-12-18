# Accuracy Is Not Evidence: Measuring and Training Evidence Dependence in Video Temporal Grounding

🎉 **Accepted at ICLR 2027!**

**[Zijie Jin](https://jinzijie-bupt.github.io/)**<sup>1</sup>, **Shuai Zhao**<sup>1,†</sup>, **Haoran Tao**<sup>2</sup>, **Chaomin Huang**<sup>3</sup>, **Liwen Luo**<sup>4</sup>

<sup>1</sup>Beijing University of Posts and Telecommunications &nbsp; <sup>2</sup>Institute of Automation, Chinese Academy of Sciences &nbsp; <sup>3</sup>Peking University &nbsp; <sup>4</sup>Independent Researcher &nbsp; <sup>†</sup>Corresponding author

[![Homepage](https://img.shields.io/badge/Homepage-Project_page-2ea44f?logo=data%3Aimage%2Fsvg%2Bxml%3Bbase64%2CPHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHdpZHRoPSI5NiIgaGVpZ2h0PSI5NiIgdmlld0JveD0iMCAwIDMyIDMyIj48cGF0aCBmaWxsPSIjODNjYmZmIiBkPSJNMiAxNkMyIDguMjggOC4yOCAyIDE2IDJzMTQgNi4yOCAxNCAxNHMtNi4yOCAxNC0xNCAxNFMyIDIzLjcyIDIgMTZtMi4wNDEtMWgzLjk5YTE2IDE2IDAgMCAxIDEuMTI5LTVINS42MDlhMTEuOSAxMS45IDAgMCAwLTEuNTY4IDVtNS45OTQgMEgxNXYtNWgtMy42NTRhMTQgMTQgMCAwIDAtMS4zMSA1TTE1IDE3aC00Ljk2NWExNCAxNCAwIDAgMCAxLjMxIDVIMTV6bTAgN2gtMi40OTRBMTQgMTQgMCAwIDAgMTUgMjYuNzN6bTQuMDA1IDMuNjJBMTIgMTIgMCAwIDAgMjQuOTQgMjRoLTMuMDc0YTE2IDE2IDAgMCAxLTIuODYgMy42Mk0yMi44NCAyMmgzLjU1di4wMDJBMTEuOSAxMS45IDAgMCAwIDI3Ljk1OSAxN2gtMy45OWExNiAxNiAwIDAgMS0xLjEzIDVtLS44NzUtNUgxN3Y1aDMuNjU0YTE0IDE0IDAgMCAwIDEuMzEtNW0yLjAwNC0yaDMuOTlhMTEuOSAxMS45IDAgMCAwLTEuNTY5LTUuMDAyVjEwaC0zLjU1YTE2IDE2IDAgMCAxIDEuMTMgNW0tMy4zMTUtNUgxN3Y1aDQuOTY1YTE0IDE0IDAgMCAwLTEuMzEtNW0xLjIxMi0yaDMuMDczYTEyIDEyIDAgMCAwLTUuOTI2LTMuNjE4QTE2IDE2IDAgMCAxIDIxLjg2NSA4TTE3IDUuMjdWOGgyLjQ5NEExNCAxNCAwIDAgMCAxNyA1LjI3bS0yIDBBMTQgMTQgMCAwIDAgMTIuNTA2IDhIMTV6TTE3IDI0djIuNzNBMTQgMTQgMCAwIDAgMTkuNDk0IDI0ek01LjYwOSAyMmgzLjU1NGExNiAxNiAwIDAgMS0xLjEzMi01SDQuMDRjLjE1IDEuODEuNzAzIDMuNTA2IDEuNTY4IDVNMTMgMjcuNjIxQTE2IDE2IDAgMCAxIDEwLjE0IDI0SDcuMDZhMTIgMTIgMCAwIDAgNS45NDEgMy42MjFNMTAuMTM0IDhhMTYgMTYgMCAwIDEgMi44NTMtMy42MTdBMTIgMTIgMCAwIDAgNy4wNjEgOHoiLz48L3N2Zz4%3D)](https://jinzijie-bupt.github.io/Accuracy-Is-Not-Evidence/)
[![Paper](https://img.shields.io/badge/arXiv-2611.30320-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2611.30320)
[![Models](https://img.shields.io/badge/Hugging_Face-Models-ffd21e?logo=huggingface&logoColor=ffd21e)](#models)
[![Data](https://img.shields.io/badge/Hugging_Face-Data-ffd21e?logo=huggingface&logoColor=ffd21e)](https://huggingface.co/datasets/jinzijie-bupt/Accuracy-Is-Not-Evidence)

<p align="center"><img src="docs/static/images/teaser.png" width="80%"></p>

In video temporal grounding, a correct interval can come from finding the event, answering blind or fitting one annotation style, and Recall at IoU scores them alike. We measure **evidence dependence**, how much the answer rests on the event's frames. The fixed-answer audit edits either the frames inside the annotated interval or, as a placebo, as many frames elsewhere in the same video, and compares the two drops in the annotated answer's likelihood. Post-training for accuracy leaves evidence dependence where it was. Because the comparison is a difference of the model's own likelihoods, we can train on it. The placebo-controlled objective raises evidence dependence in all five base models we train, and added to IoU-reward training it keeps the accuracy gain.

This repository holds the `evidence_audit` package (audit, edits, training objective, evaluation), command-line scripts, one training configuration per released model, and the scripts that rebuild the tables and figures of the paper from the released results.

## Installation

```bash
git clone https://github.com/jinzijie-bupt/Accuracy-Is-Not-Evidence
cd Accuracy-Is-Not-Evidence
pip install -r requirements-tf5.txt      # or requirements-tf451.txt, see the model table
pip install -e .
```

Two software stacks were used, and each adapter must be loaded on a stack its model card names:
`requirements-tf5.txt` (transformers 5) and `requirements-tf451.txt` (transformers 4.51).
`requirements-analysis.txt` covers the table and figure scripts (CPU only).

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

**Tables and figures from the released results** (CPU, `pip install -r requirements-analysis.txt huggingface_hub`):

```bash
python reproduce/make_all.py --download      # fetch results/ from the dataset, then rebuild everything
```

One group at a time (after the download):

| Command | Writes to `reproduce/tables/` |
|---|---|
| `python reproduce/make_all.py --only main` | `T1_audit.tex`, `T2_objectives.tex`, `T3_families.tex` |
| `python reproduce/make_all.py --only split` | `T4_split.tex` |
| `python reproduce/make_all.py --only appendix` | `S1`-`S9`, `S17` |
| `python reproduce/make_all.py --only query` | `S11_query_specificity.tex` |
| `python reproduce/make_all.py --only newly` | `S12_newly_correct.tex` |
| `python reproduce/make_all.py --only order` | `S13_message_order.tex` |
| `python reproduce/make_all.py --only cd` | `S14_charades_cd.tex` |
| `python reproduce/make_all.py --only scale` | `S15_scale.tex`, `S16_newly_psi.tex` |
| `python reproduce/make_all.py --only camera_ready` | `cr_<block>.tex` and `cr_<block>_cells.json` for the camera-ready blocks listed below, each cell checked against the value printed in the paper |
| `python reproduce/make_all.py --only figures` | data figures, in `reproduce/figures/` and `reproduce/figures/camera_ready/` |

The camera-ready builders are in `reproduce/camera_ready/` and read `results/camera_ready/` of the dataset; `make_all.py` stops with an error if any rebuilt cell differs from the paper. The qualitative-case figures also need the two Charades-STA videos named in `reproduce/assets/source_videos/` and are skipped without them. The schematic figures are built by `reproduce/concept_figures/*/build.py`.

**Where each output appears in the paper.** Table and figure numbers are those of the camera-ready PDF. The paper merges and trims the outputs: a table may show only some rows or columns of an output, and intervals for the appendix cells are kept in the released data. Values the paper takes from an output are the output's values.

| Output | Camera-ready |
|---|---|
| `T1_audit.tex` | Table 6 (Appendix C, both panels), Table 7 (Appendix D, accuracy column), Table 1 (the three released checkpoints' ΔR@0.5 only) |
| `T2_objectives.tex` | Table 7 (Appendix D) |
| `T3_families.tex` | Table 2 (swap Γ and own placebo drop at α = 0.5), Table 6 (Appendix C) |
| `T4_split.tex` | Table 9 (Appendix E) |
| `S1_audit_matrix.tex` | Table 6 (Appendix C), Table 7 (Appendix D) |
| `S2_alpha_beta_grid.tex` | Table 2, Table 7 (Appendix D), Figure 7 |
| `S3_black_screen.tex` | Table 5(a) (Appendix B) |
| `S4_foreign_query.tex` | not a table in the paper; quoted in Appendix E ("The query") and drawn in Figure 5(d) |
| `S5_reannotation.tex` | Table 5(b) (Appendix B), Figure 3(b,c) |
| `S6_behavioural.tex` | Table 9 (Appendix E), Figure 5(a) |
| `S7_operator_components.tex` | Table 7 (Appendix D) |
| `S8_out_of_distribution.tex` | Table 10 (Appendix F), Table 2 (QVHighlights columns) |
| `S9_window_oracle.tex` | Table 5(c) (Appendix B) |
| `S11_query_specificity.tex` | not a table in the paper; quoted in Appendix E ("The query") and drawn in Figure 5(b) |
| `S12_newly_correct.tex`, `S16_newly_psi.tex` | Table 6(b) (Appendix C) |
| `S13_message_order.tex` | not a table in the paper; the ΔR@0.5 values are quoted in Appendix A ("Message order") |
| `S14_charades_cd.tex` | Table 10 (Appendix F, Charades-CD panel) |
| `S15_scale.tex` | Table 4(e) (Appendix B) |
| `S17_unseen_operators.tex` | Figure 8(c), Table 2 (patch-scrambling column) |
| `cr_t1_main` | Table 1 |
| `cr_t2_families` | Table 2 (QVHighlights and patch-scrambling cells of Time-R1, VideoChat-R1 and TimeLens-8B, and the lower block) |
| `cr_t4_checks` | Table 4(a-d) (Appendix B) |
| `cr_t6_matrix` | Table 6, the block on the 600 further questions (Appendix C) |
| `cr_t7_components` | Table 7(b) (Appendix D) |
| `cr_t8_seeds_prompts` | Table 8 (Appendix D) |
| `cr_t9_behaviour` | Table 9, lower block of (a), and (c), (d) (Appendix E) |
| `cr_t10_beyond` | Table 10, last block of (a), and (c)-(e) (Appendix F) |
| `figures/camera_ready/` | Figures 1(b,c), 3, 4, 5, 6, 7 and 8 as printed; the values shown in Figure 1(a) and Figure 2; the training-dynamics values of Appendix D |
| `fig1_map` | Figure 1(b,c), drawn from the same readouts with a different layout |
| `fig2_findings` | Figure 3, same readouts, different layout |
| `fig5_mechanism` | Figure 4, same readouts, different layout |
| `fig6_dose` | Figure 7, same readouts, different layout |
| `fig5_readouts` | Figure 5, same readouts, different layout |
| `fig8_cases` | Figure 6 (the same two questions, redrawn) |
| `fig9_ood` | no figure in the paper; its values are in Table 10 and Table 2 |
| `fig10_dynamics` | no figure in the paper; the trend is described in Appendix D ("Training dynamics") |

Table 3 is the notation table. The composed layouts of Figure 1 and Figure 2 (video frames, icons, schematic panels) are not rebuilt here. The fixed-window baseline quoted in Appendix B is `results/camera_ready/b1_label_prior/`.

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

**Tests.** `pytest tests` checks on CPU that the package gives the same numbers as the research code (it reads the code from the git tag below). `scripts/check_equivalence_gpu.py` runs both audits on a GPU with a real model and compares them question by question.

## Repository layout

| Path | Content |
|---|---|
| `evidence_audit/` | `edits.py` (evidence, placebo and unseen edits), `audit.py` (likelihood audit and Γ), `objective.py` (placebo-controlled objective, Group-DRO, IoU-GRPO terms), `models.py` (prompts, parsing, loading, scoring), `data.py` (video decoding, question sets), `readouts.py` (bootstrap readouts over videos) |
| `scripts/` | `audit.py`, `evaluate.py`, `train.py`, `train_iougrpo.py`, `check_equivalence_gpu.py` |
| `configs/` | One training configuration per released model |
| `data_ids/` | Training pairs, audit and generation question sets, placebo draws, query pairings, Charades-CD items |
| `reproduce/` | `make_all.py`, the table and figure scripts, readers of the released results |
| `tests/` | CPU equivalence tests against the research code |
| `docs/` | Project homepage |

`FILES.md` gives a short guide to every file.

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
