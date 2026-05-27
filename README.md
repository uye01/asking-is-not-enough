# Code Reproducibility Notes

This directory contains the scripts and cached outputs used for the paper.
The paper-facing terminology is:

- **model-generated answer**: the answer produced by the evaluated model and scored for correctness.
- **gold reference**: the dataset reference answer, used for evaluation and for the teacher-forced scored-answer check.
- **T1**: geometric mean token probability over the target answer span.
- **T2**: token probability of the first target answer token.
- **`t3_first_step_neg_entropy`**: an auxiliary first-step entropy diagnostic retained in the JSONL schema; it is not a main token-probability confidence readout.

## Main Scripts

| File | Role |
|---|---|
| `reproduce.py` | Runs model inference and writes per-example JSONL files under `results*/`. |
| `analyze.py` | Converts JSONL files to ECE and histogram summaries in `results_csv/`. |
| `fig1_2x2.py` | Builds the main protocol-sensitivity table/figure inputs. |
| `generated_vs_gold.py` | Recomputes the teacher-forced gold-answer token-probability check. |
| `metric_robustness.py` | Recomputes the main gaps under additional calibration/error metrics. |
| `parseable_subset.py` | Runs the base-model parseable-subset matching check. |
| `provenance.py`, `provenance_analyze.py` | Runs and summarizes the supplied-answer provenance experiments. |
| `token_probs.py` | Implements T1/T2 readouts and the auxiliary entropy diagnostic. |

## Common Commands

```bash
python reproduce.py --model_pairs llama3-8b mistral-7b-v03 qwen25-7b --variants base rlhf --datasets triviaqa sciq truthfulqa mmlu --prompt_modes bare verbalized_primary
python analyze.py --results_root results --out_dir results_csv
python fig1_2x2.py --results_root results --out_csv results_csv/fig1_2x2_data.csv
python generated_vs_gold.py --results_root results --out_csv results_csv/generated_vs_gold_scoring.csv --out_fig figures/generated_vs_gold_heatmap.pdf
```

## Key Outputs

- `results_csv/fig1_2x2_data.csv`: main 7--8B protocol-sensitivity cells.
- `results_csv/generated_vs_gold_scoring.csv`: generated-answer vs gold-teacher-forced scored-answer check for the 7--8B runs.
- `results_csv/generated_vs_gold_{14b,32b,72b}.csv`: same check for larger Qwen2.5 runs.
- `results_csv/provenance_summary.csv`: supplied-answer provenance summary.

Historical logs, feedback files, and raw JSONL text may still contain older
terminology; those files are preserved as provenance records rather than edited
retroactively.

## Anonymous Submission Hygiene

Use the repository-level `.submissionignore` as the packaging checklist for an
anonymous EMNLP/ARR code supplement. In particular, exclude local virtual
environments, caches, logs, raw large JSONL outputs unless explicitly needed,
and internal progress notes such as `d3_progress.md` and `d5_sanity.md`.

This workspace is not currently a git repository, and no `.git/` metadata was
found during the cleanup scan.

