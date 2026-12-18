# File guide

## `evidence_audit/`

| File | Content |
|---|---|
| `edits.py` | Frame edits: mask, swap, blur, temporal shift and shuffle (training), noise, patch scrambling, Gaussian blur, freeze and occlusion (audit only); evidence frames of an interval; placebo draws keyed by question, edit and draw. |
| `audit.py` | Likelihood audit of one question or a list of questions; d_E, d_O, ψ and Γ with 95% bootstrap intervals over videos. |
| `objective.py` | Placebo-controlled objective: edit schedule, Group-DRO over edit groups, the evidence and placebo terms with the streamed clean-score backward; IoU-GRPO rewards, advantages and loss. |
| `models.py` | Prompt and answer formats of each base model, answer parsing, IoU, model and adapter loading, adapter key check and conversion, answer log-likelihood, generation and sampling. |
| `data.py` | Video decoding of the native protocol (2 fps), Charades-STA and TimeLens-Bench loaders, the question sets in `data_ids/`. |
| `readouts.py` | Readouts of accuracy outputs and of answers regenerated under edits (paired differences, evidence share). |
| `cli.py` | YAML configs as argument defaults; run metadata. |

## `scripts/`

| File | Content |
|---|---|
| `audit.py` | Likelihood audit of a model; `--gamma BASE TRAINED` compares two audit outputs. |
| `evaluate.py` | `accuracy`, `timelens-bench`, `generation`, and the readouts `read-accuracy`, `read-paired`, `read-generation`, `read-evidence-share`. |
| `train.py` | Placebo-controlled objective and SFT (LoRA). |
| `train_iougrpo.py` | IoU-GRPO, with the placebo-controlled term when `--lam` > 0. |
| `check_equivalence_gpu.py` | Runs the research audit and `scripts/audit.py` on a GPU and compares their outputs. |

## `configs/`

One YAML file per released model: base model, transformers version of the training run, requirements file, script, and every training flag under `train`. `--config` reads it; flags given on the command line override it.

## `data_ids/`

| File | Content |
|---|---|
| `training_pairs_pool_8434.jsonl` | Training pair pool (Charades-STA training split); training uses its first 2,400 lines. |
| `audit_set_200.jsonl` | The 200 audit questions (first 200 Charades-STA test questions). |
| `audit_set_600_qids.json` | The 600-question audit sample from videos outside the first 200 questions. |
| `generation_set_1000.jsonl` | Questions of the answers regenerated under edits. |
| `behavioural_placebo_draws.jsonl` | Per question: evidence frames, placebo frames for mask and swap, swap donor video. |
| `partner_event_pairs.jsonl` | Question to partner event of the same video (query-crossed audit). |
| `reworded_queries_map.json` | Question to a second human-written description of the same interval. |
| `mismatched_query_pairing.jsonl` | Question to a query taken from a different video. |
| `charades_cd/` | Charades-CD test-iid and test-ood items. |

## `reproduce/`

| Path | Content |
|---|---|
| `make_all.py` | Rebuilds the tables and data figures from `results/` (`--download` fetches it from the dataset). |
| `scripts/build_numbers_v2.py`, `canonical_v2.py`, `canonical_v3.py` | Collect the reader products and pair each trained model with a base run from the same software stack. |
| `scripts/build_*_v3.py`, `rename_display_v3.py`, `table_emph_v3.py` | Table builders and display names. |
| `scripts/plot_figs_v6.py` (with `plot_figs_v1/v3/v5.py`, `paper_style.py`, `plot_fig8_cases_v3.py`) | Data figures. |
| `scripts/labelswap_ranks.py` | Rank agreement of models across the two Charades-STA label sets. |
| `readers/` | Readers of accuracy outputs and of the behavioural split; `derived/` holds analyses that combine audit outputs, with their JSON outputs. |
| `camera_ready/make_camera_ready.py`, `camera_ready/blocks/` | Builders of the camera-ready table blocks and Figure 8 that the builders above do not cover; they read `results/camera_ready/` and write `tables/cr_*`. |
| `camera_ready/expected/` | The value printed in the camera-ready paper for every rebuilt cell, parsed from its LaTeX source; `make_camera_ready.py` compares each rebuilt cell with it. |
| `camera_ready/make_figures.py`, `camera_ready/figures/` | The camera-ready data figures, written to `figures/camera_ready/`; `camera_ready/fonts/` may hold the Inter font files of the paper (not shipped; the scripts fall back to the matplotlib default). |
| `concept_figures/` | Schematic figures. |
| `tables/`, `figures/` | The outputs as they appear in the paper, for comparison with a rebuild. |

## `tests/`

CPU tests that run the package and the research code (read from the git tag `iclr2027-research-code`) on the same inputs and require equal outputs: edits and placebo draws, parsing and prompts, the audit loop, the objective and IoU-GRPO steps, the training and evaluation scripts, the readers, and the configs.
