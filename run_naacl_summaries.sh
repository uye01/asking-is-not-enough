#!/usr/bin/env bash
# Offline summaries for the five-model grid: five instruction-tuned models
# x four datasets (20 settings).  Every bootstrap is seeded by the cell's
# identity (--cell_seeds), so a cell's interval does not change when models
# are added, and per-cell intervals use 10,000 resamples.
#
# Expects the *_5model staging directories, which hold symlinks to the
# per-model result directories (see the five-model section of README.md).
set -euo pipefail
cd "$(dirname "$0")"

M="llama3-8b mistral-7b-v03 qwen25-7b qwen35-9b ministral3-8b"
T="llama3-8b-rlhf mistral-7b-v03-rlhf qwen25-7b-rlhf qwen35-9b-rlhf ministral3-8b-rlhf"
O=results_csv
B=10000

python3 paired_context.py --summarize_only --cell_seeds --B $B \
  --out_root results_paired_context_5model --main_models $M --main_group main_5model \
  --out_cells $O/paired_context_cells_5model.csv --out_macro $O/paired_context_macro_5model.csv &
python3 reciprocal_control.py --summarize_only --cell_seeds --B $B \
  --out_root results_reciprocal_control_short_5model --summary_models $M \
  --out_cells $O/reciprocal_control_short_cells_5model.csv \
  --out_macro $O/reciprocal_control_short_macro_5model.csv &
python3 gold_string_scoring.py --summarize_only --cell_seeds --B $B \
  --out_root results_gold_string_5model --summary_models $M \
  --out_cells $O/gold_string_cells_5model.csv --out_macro $O/gold_string_macro_5model.csv &
python3 mc_option_format_control.py --summarize_only --cell_seeds --B $B \
  --out_root results_mc_option_control_5model --summary_models $M \
  --out_csv $O/mc_option_control_5model.csv --out_macro $O/mc_option_control_macro_5model.csv &
python3 origin_slot_interaction.py --cell_seeds --B $B --models $M \
  --main_root results_paired_context_5model --recip_root results_reciprocal_control_short_5model \
  --out_cells $O/origin_slot_cells_5model.csv --out_macro $O/origin_slot_macro_5model.csv &
python3 additional_paired_analysis.py --cell_seeds --bootstrap $B \
  --paired_root results_paired_context_5model --reciprocal_root results_reciprocal_control_short_5model \
  --raw_root results_5model --models $T --suffix _5model &
wait

python3 paired_scorer_sensitivity.py --root results_paired_context_5model --models $M \
  --out $O/paired_scorer_sensitivity_5model.csv
python3 bin_sweep_aligned.py --root results_paired_context_5model --models $M \
  --out_cells $O/bin_sweep_aligned_cells_5model.csv --out_macro $O/bin_sweep_aligned_macro_5model.csv
python3 protocol_ambiguity.py --cells $O/gold_string_cells_5model.csv \
  --out $O/protocol_ambiguity_5model.csv --n_settings 20

python3 plausible_wrong_validation.py --models $M --results_root results_5model \
  --prov_root results_provenance_5model --out_summary $O/plausible_wrong_validation_5model.csv \
  --out_audit $O/plausible_wrong_semantic_audit_5model.csv
python3 canonical_gold_analysis.py --models $M --results_root results_5model \
  --prov_root results_provenance_5model --out_cells $O/canonical_gold_cells_5model.csv \
  --out_summary $O/canonical_gold_summary_5model.csv \
  --out_comparison $O/canonical_gold_triviaqa_comparison_5model.csv
python3 same_answer_resupply.py --models $M --prov_root results_provenance_5model \
  --out_csv $O/same_answer_resupply_5model.csv
python3 self_vs_gold_differing_strings.py --models $M --self_root results_5model \
  --prov_root results_provenance_5model --out_csv $O/self_vs_gold_differing_strings_5model.csv \
  --out_summary $O/self_vs_gold_differing_summary_5model.csv
python3 provenance_analyze.py --models $M --self_root results_5model \
  --prov_root results_provenance_5model --out_csv $O/provenance_summary_5model.csv
python3 own_vs_other_wrong.py --models $M --results_root results_5model \
  --prov_root results_provenance_5model --out $O/own_vs_other_wrong_5model.csv
python3 gold_string_by_label.py --root results_gold_string_5model \
  --out $O/gold_string_by_label_5model.csv
python3 label_parse_sensitivity.py --results_root results_5model \
  --paired_root results_paired_context_5model --out $O/label_parse_sensitivity_5model.csv
echo "[done] 20-setting summaries"

# Checks outside the main grid (run after the GPU jobs that fill them).
if [ "${WITH_CHECKS:-0}" = "1" ]; then
  python3 paired_context.py --summarize_only --cell_seeds --B $B \
    --out_root results_paired_context_promptscale_5model --main_models $M --main_group main_5model \
    --out_cells $O/paired_context_cells_promptscale_5model.csv \
    --out_macro $O/paired_context_macro_promptscale_5model.csv
  python3 paired_context.py --summarize_only --cell_seeds --B $B \
    --out_root results_paired_context_base_5model --main_models $M --main_group main_5model \
    --out_cells $O/paired_context_cells_base_5model.csv \
    --out_macro $O/paired_context_macro_base_5model.csv
  echo "[done] scale and base checks"
fi

# Larger-model checks (re-summarize only; same bootstrap as the main grid).
if [ "${WITH_LARGER:-0}" = "1" ]; then
  python3 paired_context.py --summarize_only --cell_seeds --B $B \
    --out_root results_paired_context_72b --model_pairs qwen25-72b --main_models \
    --main_group main_5model \
    --out_cells $O/paired_context_cells_72b.csv --out_macro $O/paired_context_macro_72b.csv
  echo "[done] larger-model summaries"
fi
