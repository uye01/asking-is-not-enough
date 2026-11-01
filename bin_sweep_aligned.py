"""Bin-count sensitivity of the same-answer ECE comparison.

The default estimator is equal-width 10-bin ECE.  This script recomputes the
verbalized-minus-token gap at several bin counts on the aligned paired
records, so the estimator conclusion does not rest on one bin choice.  It uses
the stored per-item scores and needs no model.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ece import expected_calibration_error
from paired_context import DATASETS, _load_jsonl

MAIN_PAIRS = ["llama3-8b", "mistral-7b-v03", "qwen25-7b"]
BIN_COUNTS = [5, 10, 15, 20, 30, 50]
ARMS = {
    "bare": "tspan_bare_same_answer",
    "answer_slot": "tspan_bare_assistant_slot_same_answer",
    "prompt": "tspan_prefix_same_answer",
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("results_paired_context"))
    ap.add_argument("--out_cells", type=Path,
                    default=Path("results_csv/bin_sweep_aligned_cells.csv"))
    ap.add_argument("--out_macro", type=Path,
                    default=Path("results_csv/bin_sweep_aligned_macro.csv"))
    ap.add_argument("--models", nargs="*", default=MAIN_PAIRS)
    args = ap.parse_args()

    rows = []
    for pair in args.models:
        for dataset in DATASETS:
            path = args.root / f"{pair}-rlhf" / dataset / "paired_context.jsonl"
            df = pd.DataFrame(_load_jsonl(path))
            y = df.correct.to_numpy().astype(int)
            v = df.parsed_confidence.to_numpy(dtype=float)
            for nb in BIN_COUNTS:
                row = {"model_pair": pair, "dataset": dataset, "num_bins": nb,
                       "n": int(len(df)),
                       "ece_verb": float(expected_calibration_error(v, y, num_bins=nb))}
                for arm, col in ARMS.items():
                    t = df[col].to_numpy(dtype=float)
                    row[f"ece_{arm}"] = float(
                        expected_calibration_error(t, y, num_bins=nb))
                    row[f"g_{arm}"] = row["ece_verb"] - row[f"ece_{arm}"]
                rows.append(row)

    cells = pd.DataFrame(rows)
    args.out_cells.parent.mkdir(parents=True, exist_ok=True)
    cells.to_csv(args.out_cells, index=False)

    macro_rows = []
    eps = 1e-12
    for nb, group in cells.groupby("num_bins"):
        macro = {"num_bins": int(nb), "n_cells": int(len(group))}
        for arm in ARMS:
            macro[f"g_{arm}"] = float(group[f"g_{arm}"].mean())
        macro["context_sign_flips"] = int(np.sum(
            np.sign(group.g_bare.to_numpy() + eps)
            != np.sign(group.g_prompt.to_numpy() + eps)))
        macro["answer_slot_sign_flips"] = int(np.sum(
            np.sign(group.g_answer_slot.to_numpy() + eps)
            != np.sign(group.g_prompt.to_numpy() + eps)))
        macro_rows.append(macro)
    macro = pd.DataFrame(macro_rows)
    macro.to_csv(args.out_macro, index=False)
    print(macro.to_string(index=False))
    print(f"[done] {args.out_cells} | {args.out_macro}")


if __name__ == "__main__":
    main()
