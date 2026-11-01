#!/usr/bin/env bash
# Summaries for the instruction x marker decomposition (20 settings).
# Phase a: main answers; phase b: bare-origin answers (all and differing
# strings); ab: origin selection component on matched differing items.
set -euo pipefail
cd "$(dirname "$0")"
M="llama3-8b mistral-7b-v03 qwen25-7b qwen35-9b ministral3-8b"
O=results_csv
python3 context_factorial.py --summarize --phase a --model_pairs $M \
  --out_cells $O/context_factorial_cells_a_5model.csv --out_macro $O/context_factorial_macro_a_5model.csv &
python3 context_factorial.py --summarize --phase b --model_pairs $M \
  --out_cells $O/context_factorial_cells_b_5model.csv --out_macro $O/context_factorial_macro_b_5model.csv &
python3 context_factorial.py --summarize --phase b --diff_only --model_pairs $M \
  --out_cells $O/context_factorial_cells_b_diff_5model.csv --out_macro $O/context_factorial_macro_b_diff_5model.csv &
python3 context_factorial.py --summarize --phase ab --model_pairs $M \
  --out_cells $O/context_factorial_selection_cells_5model.csv --out_macro $O/context_factorial_selection_macro_5model.csv &
wait
echo "[done] context factorial summaries"
