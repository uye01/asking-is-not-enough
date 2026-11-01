# Paper Link (arXiv)

[https://arxiv.org/abs/2605.27752](https://arxiv.org/abs/2605.27752)

# Code Reproducibility Notes

This directory contains the scripts and cached outputs used for the paper.
The paper-facing terminology is:

- **model-generated answer**: the answer produced by the evaluated model and scored for correctness.
- **gold reference**: the dataset reference answer, used for evaluation and for the teacher-forced scored-answer check.
- **Tspan**: geometric mean token probability over the target answer span (stored in legacy fields with a `t1` prefix).
- **Tfirst**: token probability of the first target answer token (stored in legacy fields with a `t2` prefix).
- **`t3_first_step_neg_entropy`**: an auxiliary first-step entropy diagnostic retained in the JSONL schema; it is not a main token-probability confidence readout.
- **Alternative calibration estimators**: KDE-ECE, KS-calibration, and smoothed ECE are reported one by one. An earlier version averaged them into a single composite; that composite is no longer computed by `paired_context.py` and no reported number depends on it. The legacy scripts that still print it are marked as such.

## Main Scripts

| File | Role |
|---|---|
| `reproduce.py` | Runs model inference and writes per-example JSONL files under `results*/`. |
| `paired_context.py` | Runs the corrected main analysis: holds the verbalized answer and correctness label fixed, then scores that answer at the natural bare assistant-turn start and after verbalized `Guess:`. An assistant-side `Answer:` arm matches the target boundary. Produces paired JSONL records and bootstrap summaries. |
| `reciprocal_control.py` | Runs the bare-origin reciprocal transfer control: fixes a probability-free answer, elicits confidence for that supplied answer, and scores it in its natural source context, after assistant-side `Answer:`, and after `Guess:`. |
| `generate_bare_short.py` | Generates short probability-free answers in batches for the format-matched reciprocal control. |
| `mc_option_format_control.py` | Repeats the paired test on native one-letter SciQ/MMLU option answers, including the boundary-matched `Answer:`/`Guess:` comparison. |
| `paired_scorer_sensitivity.py` | Recomputes the paired gaps under the main containment scorer and normalized exact match. |
| `additional_paired_analysis.py` | Runs the fully offline tie-aware risk--coverage, cross-context calibration-transfer, and format-compliant-subset analyses on the cached same-answer records. |
| `plausible_wrong_validation.py` | Runs the offline plausible-wrong audit: benchmark-native incorrect-option verification plus a conservative manual review of near-reference candidates. |
| `analyze.py` | Converts legacy protocol-grid JSONL files to ECE and histogram summaries; not used for the corrected paired headline results. |
| `fig1_2x2.py` | Legacy question-matched grid retained for provenance; it is not used by the revised paper because its bare and verbalized arms refer to different generated answers. |
| `generated_vs_gold.py` | Legacy answer--label misalignment stress test retained for provenance; it is not a calibration comparison because the gold likelihood and generated-answer correctness label refer to different answers. |
| `metric_robustness.py` | Legacy question-matched metric check; the paired estimator and AUROC checks now run inside `paired_context.py`. |
| `scorer_sensitivity.py`, `protocol_variance.py` | Legacy question-matched checks retained for provenance; superseded by `paired_scorer_sensitivity.py` and by the per-axis table computed from the paired records. |
| `bin_sweep_aligned.py` | Sweeps the equal-width ECE bin count on the paired same-answer records; source of the reported bin-sweep result. |
| `bin_sweep.py` | Legacy bin sweep retained for provenance; its estimator axis uses the discarded composite, and it is superseded by `bin_sweep_aligned.py`. |
| `discrimination.py` | Legacy question-matched AUROC analysis retained for provenance; not used in the revised paper because answers and labels differ across arms. |
| `parseable_subset.py` | Legacy base-model parseable-subset check; base models are outside the revised main comparison. |
| `provenance.py`, `provenance_analyze.py` | Runs and summarizes the supplied-answer provenance experiments. |
| `token_probs.py` | Implements T1/T2 readouts and the auxiliary entropy diagnostic. |

## Common Commands

```bash
python reproduce.py --model_pairs llama3-8b mistral-7b-v03 qwen25-7b --variants rlhf --datasets triviaqa sciq truthfulqa mmlu --prompt_modes verbalized_primary
python paired_context.py --model_pairs llama3-8b mistral-7b-v03 qwen25-7b --variants rlhf --results_root results --out_root results_paired_context
python paired_context.py --summarize_only --out_root results_paired_context --out_cells results_csv/paired_context_cells.csv --out_macro results_csv/paired_context_macro.csv --B 1000
python paired_scorer_sensitivity.py --root results_paired_context --out results_csv/paired_scorer_sensitivity.csv
python additional_paired_analysis.py
python plausible_wrong_validation.py
python validate_scoring_artifacts.py

# Deferred GPU reruns: canonical TriviaQA gold and format-matched reciprocal.
python provenance.py --model_pairs llama3-8b mistral-7b-v03 qwen25-7b --variants rlhf --datasets triviaqa --conditions forced_canonical_gold
python generate_bare_short.py --model_pairs llama3-8b mistral-7b-v03 qwen25-7b
python reciprocal_control.py --source_mode bare_short --out_root results_reciprocal_control_short --out_cells results_csv/reciprocal_control_short_cells.csv --out_macro results_csv/reciprocal_control_short_macro.csv
python mc_option_format_control.py
```

## Five Models, Twenty Settings

This setup adds Qwen3.5-9B (non-thinking mode) and Ministral-3-8B to the
three 7--8B models. Ministral uses the official BF16 release
(`mistralai/Ministral-3-8B-Instruct-2512-BF16`, loaded as an image-text model
and given text only) with its released chat template, including the default
system prompt.

**Batch size.** Qwen3.5-9B gives different generations *and* different
answer-span scores when inputs are padded, so all of its generation and
scoring runs use `--batch_size 1`. Ministral-3-8B gives different generations
under padding but the same scores (max difference .005), so its generation
uses batch size 1 and its scoring uses the default 16. `reproduce.py` always
generates one example at a time.

**Per-model runs** write to model-specific roots (`results_qwen35/`,
`results_ministral3/`, `results_paired_context_qwen35_bs1/`,
`results_paired_context_ministral3/`, `results_gold_string_*`,
`results_reciprocal_control_short_*`, `results_mc_option_control_*`,
`results_provenance_*`). For example:

```bash
python reproduce.py --results_root results_ministral3 --model_pairs ministral3-8b --variants rlhf --prompt_modes verbalized_primary
python paired_context.py --model_pairs ministral3-8b --variants rlhf --results_root results_ministral3 --out_root results_paired_context_ministral3 --skip_summary
python paired_context.py --model_pairs qwen35-9b --variants rlhf --results_root results_qwen35 --out_root results_paired_context_qwen35_bs1 --batch_size 1 --skip_summary
```

The integer 0--100 check and the base-model check are run the same way for the
two new models (`results_promptscale_*`, `results_base_*`), and are summarized
with `WITH_CHECKS=1 ./run_naacl_summaries.sh`. As in the earlier version, the
0--100 check scores only outputs with an explicit `Probability:` marker:

```bash
python reproduce.py --results_root results_promptscale_qwen35 --model_pairs qwen35-9b --variants rlhf --prompt_modes verbalized_abl_int
python paired_context.py --model_pairs qwen35-9b --variants rlhf --results_root results_promptscale_qwen35 --out_root results_paired_context_promptscale_qwen35 --source_file verbalized_abl_int.jsonl --verb_spec abl_int --require_format_marker --batch_size 1 --skip_summary
python reproduce.py --results_root results_base_qwen35 --model_pairs qwen35-9b --variants base --prompt_modes verbalized_primary
python paired_context.py --model_pairs qwen35-9b --variants base --results_root results_base_qwen35 --out_root results_paired_context_base_qwen35 --batch_size 1 --skip_summary
```

**Larger-model check outside Qwen2.5.** `ministral3-14b`
(`mistralai/Ministral-3-14B-Instruct-2512-BF16`) is run like the Qwen2.5-14B/32B
checks: main generation plus same-answer scoring, into `results_ministral3_14b/`
and `results_paired_context_ministral3_14b/`. Its scores do not depend on the
batch size (max difference .004 on 64 items).

**Instruction x marker decomposition.** `context_factorial.py` scores fixed
answers on a 4 x 2 grid between the `Answer:` slot and the `Guess:` slot:
instruction Q (bare question), S (answer-only instruction), C' (the confidence
prompt with every mention of the probability deleted), C (the confidence
prompt) crossed with an assistant-side `Answer:` or `Guess:` marker. Phase `a`
uses the main answers and phase `b` the bare-origin answers of the reciprocal
control. Two cells per phase are re-scored as a zero control and must match the
stored values within 1e-3; context strings are checked byte for byte. Use the
batch size of the original run (1 for Qwen3.5-9B in both phases and for
Ministral-3-8B in phase `b`, 16 otherwise):

```bash
python context_factorial.py --phase a --model_pairs llama3-8b --batch_size 16
python context_factorial.py --phase b --model_pairs qwen35-9b --batch_size 1
./run_context_factorial_summaries.sh
```

**Staging.** The summaries read `*_5model/` directories that contain one
symlink per model to its result directory, so the earlier result directories are
never rewritten. `run_naacl_summaries.sh` then writes every 20-setting table
as `results_csv/*_5model.csv`.

**Options added for the five-model grid** (defaults reproduce the earlier tables):

| Option | Scripts | Effect |
|---|---|---|
| `--models`, `--main_models`, `--summary_models` | most summary scripts | choose the models summarized |
| `--main_group` | `paired_context.py` | name of the pooled main group |
| `--specs`, `--suffix` | `additional_paired_analysis.py` | analysis subset and output-name suffix |
| `--run_pairs` | `provenance.py` | models to run; the others only supply distractors |
| `--n_settings` | `protocol_ambiguity.py` | denominator printed in the summary |
| `--group` | `fig_context_shift.py` | analysis group to plot; `main_5model` draws the twenty-setting figure |
| `--ci` | `fig_context_shift.py` | draw the 95% interval of each context-specific gap |
| `--shift_titles` | `fig_context_shift.py` | panel titles give the mean shift and the number of settings whose interval excludes zero |
| `--summarize --ece_only` | `context_factorial.py` | point estimates of the 10-bin ECE change for each decomposition contrast (`context_factorial_ece_*_5model.csv`); the bootstrap summaries are untouched |
| `--cell_seeds` | `paired_context.py`, `reciprocal_control.py`, `gold_string_scoring.py`, `mc_option_format_control.py`, `origin_slot_interaction.py`, `additional_paired_analysis.py` | seed each cell's bootstrap from its identity (`seeding.py`) instead of its position, so adding a model does not move existing intervals |

`alt_baseline_shift.py` measures the context shift from the answer-only
instruction (decomposition cell `S_A`) to the `Guess:` slot, with per-setting
paired bootstrap intervals, from the stored decomposition scores
(`alt_baseline_shift_{cells,macro}_5model.csv`; about 45 minutes on CPU).
The same script gives the boundary step (bare turn to `Answer:` slot) with
intervals: `--root results_paired_context_5model --file paired_context.jsonl
--src_field tspan_bare_same_answer --tgt_field
tspan_bare_assistant_slot_same_answer --tag boundary --out_cells
results_csv/boundary_shift_cells_5model.csv --out_macro
results_csv/boundary_shift_macro_5model.csv`.  `--workers` runs the twenty
settings in parallel.  The link from the `Answer:` slot to the answer-only
context (decomposition cells `Q_A` to `S_A`) uses `--src Q_A --tgt S_A --tag
chain_answer_to_answeronly --out_cells
results_csv/chain_answer_to_answeronly_cells_5model.csv --out_macro
results_csv/chain_answer_to_answeronly_macro_5model.csv`.
`canonical_gold_analysis.py` also writes the strict part of the
gold-not-higher fraction (`fraction_gold_lt_plausible_wrong_audited`), so the
rest are ties.

The per-setting context-shift figure is drawn with:

```bash
python fig_context_shift.py --cells results_csv/paired_context_cells_5model.csv \
  --group main_5model --ci --shift_titles --out figures/context_shift_5model.pdf
```

The main tables use `--cell_seeds` with 10,000 resamples. Without
`--cell_seeds`, a cell's seed is its position in the iteration order, which is
how the earlier tables were produced.

## Key Outputs

- `results_paired_context/<model>/<dataset>/paired_context.jsonl`: same-answer, slot-aligned per-example scores.
- `results_csv/paired_context_cells.csv`: paired per-setting ECE, AUROC, readout, estimator, and correlation results.
- `results_csv/paired_context_macro.csv`: bootstrap macro summaries for the main grid and larger Qwen2.5 checks.
- `results_csv/paired_scorer_sensitivity.csv`: correctness-scorer robustness for every main setting and the macro summary.
- `results_csv/provenance_summary.csv`: supplied-answer provenance summary.
- `results_csv/self_vs_gold_differing_summary.csv`: paired verbalized-confidence
  differences between accepted-correct generated and gold formulations, with
  a string-equal control and dataset breakdown.
- `results_csv/reciprocal_control_{cells,macro}.csv`: bare-origin reciprocal
  same-answer results.
- `results_csv/risk_coverage_{cells,macro}.csv`: tie-aware AURC for both answer
  origins, with paired bootstrap intervals.
- `results_csv/calibration_transfer_{cells,macro}.csv`: repeated five-fold
  cross-context calibration transfer with isotonic and Platt calibrators.
- `results_csv/format_subset_{cells,macro}.csv`: main paired results restricted
  to structurally compliant two-line verbalized outputs.
- `results_csv/plausible_wrong_validation.csv`: original, semantically audited,
  and benchmark-verified plausible-wrong contrasts.
- `results_csv/plausible_wrong_semantic_audit.csv`: the adjudicated
  near-reference candidate--gold pairs and their record-level coverage.

Historical logs, feedback files, and raw JSONL text may still contain older
terminology; those files are preserved as provenance records rather than edited
retroactively.

## Released Artifacts and Dataset Licences

The software supplement ships the inference and analysis code, the prompt
templates (`prompts.py`), and the confidence parser (`parse_verbalized.py`).
The per-example outputs (model generations, parsed answers and probabilities,
correctness labels, token scores, the supplied-answer records) and the
aggregate tables (`results_csv/*_5model.csv`) are in the separate data
supplement, together with the larger-model checks (Qwen2.5-14B, 32B, and 72B;
Ministral-3-14B) and their tables (`paired_context_*_72b.csv`,
`paired_context_*_ministral3_14b.csv`). The data supplement's `README.md`
maps each directory to the script that produced it. The `results*/` and `results_csv/` paths in the commands below refer to the
layout of that data supplement.

The supplied-answer records (`results_provenance_5model/`) are laid out as
`<model>-rlhf/<dataset>/<condition>.jsonl` over five models, four datasets, and
the conditions `forced_gold`, `forced_distractor`, and `self_resupplied`, plus
`forced_canonical_gold.jsonl` for TriviaQA. Each record carries `qid`,
`question`, `condition`, `forced_guess`, `forced_guess_correct`,
`distractor_source`, `raw_output`, and `parsed_confidence`.

These records embed the source question text, so the terms of the original
benchmarks carry over. The evaluation sets are used as published:

| Dataset | Source |
|---|---|
| TriviaQA | `mandarjoshi/trivia_qa` (`rc.nocontext`, validation) |
| SciQ | `allenai/sciq` (test) |
| TruthfulQA | `truthfulqa/truthful_qa` (`generation`, validation) |
| MMLU | `cais/mmlu` (test) |

SciQ is published under CC BY-NC 3.0, TruthfulQA under Apache-2.0, MMLU
under the MIT licence, and the TriviaQA repository under Apache-2.0. Anyone reusing the data supplement should note in
particular that the SciQ records inherit a **non-commercial** restriction and
require attribution to the original authors. Records for any dataset can be
reduced to `qid` and re-joined against the original release if only the model
outputs are needed.

The model outputs, including the prefilled wrong answers, are
model-generated and unfiltered, and may contain false or objectionable
statements. They exist to reproduce the reported measurements and should not
be treated as a factual resource.
