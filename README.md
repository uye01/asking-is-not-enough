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

The supplement ships the inference and analysis code, the prompt templates
(`prompts.py`), the confidence parser (`parse_verbalized.py`), and
`results_provenance/` — the prefilled-answer records behind the
supplied-answer analysis. It does **not** ship `results/` (raw generations) or
`results_csv/` (aggregate tables).

`results_provenance/` is laid out as `<model>-rlhf/<dataset>/<condition>.jsonl`
over four models (`llama3-8b`, `mistral-7b-v03`, `qwen25-7b`, `qwen25-14b`),
four datasets, and three conditions (`forced_gold`, `forced_distractor`,
`self_resupplied`) — 48 files — plus `forced_canonical_gold.jsonl` for the
three 7--8B models on TriviaQA, 51 files in total. Each record carries `qid`, `question`,
`condition`, `forced_guess`, `forced_guess_correct`, `distractor_source`,
`raw_output`, and `parsed_confidence`.

These records embed the source question text, so the terms of the original
benchmarks carry over. The evaluation sets are used as published:

| Dataset | Source |
|---|---|
| TriviaQA | `mandarjoshi/trivia_qa` (`rc.nocontext`, validation) |
| SciQ | `allenai/sciq` (test) |
| TruthfulQA | `truthfulqa/truthful_qa` (`generation`, validation) |
| MMLU | `cais/mmlu` (test) |

SciQ is published under CC BY-NC 3.0, TruthfulQA under Apache-2.0, and MMLU
under the MIT licence. Anyone reusing `results_provenance/` should note in
particular that the SciQ records inherit a **non-commercial** restriction and
require attribution to the original authors. Records for any dataset can be
reduced to `qid` and re-joined against the original release if only the model
outputs are needed.

The prefilled wrong answers are model-generated and may contain false
statements. They exist to reproduce the reported measurements and should not
be treated as a factual resource.
