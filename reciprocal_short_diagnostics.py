"""Diagnostics for the format-matched bare-origin reciprocal control.

This script performs no inference.  It checks generation coverage, answer
length, and accuracy for prompted, legacy-bare, and format-matched-bare
answers, then counts point-estimate and CI-resolved winner changes for the
main and reciprocal analyses.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


PAIRS = ["llama3-8b", "mistral-7b-v03", "qwen25-7b"]
DATASETS = ["triviaqa", "sciq", "truthfulqa", "mmlu"]


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def excludes_zero(lo: float, hi: float) -> bool:
    return bool((lo > 0 and hi > 0) or (lo < 0 and hi < 0))


def flip_rows(
    frame: pd.DataFrame,
    analysis: str,
    left: str,
    right: str,
    metric: str,
) -> tuple[list[dict], dict]:
    suffix = "" if metric == "ece" else "_auroc"
    left_key = left + suffix
    right_key = right + suffix
    output: list[dict] = []
    for _, row in frame.iterrows():
        left_value = float(row[left_key])
        right_value = float(row[right_key])
        point_flip = bool(np.sign(left_value + 1e-12) != np.sign(right_value + 1e-12))
        left_resolved = excludes_zero(
            float(row[f"{left_key}_ci_lo"]), float(row[f"{left_key}_ci_hi"])
        )
        right_resolved = excludes_zero(
            float(row[f"{right_key}_ci_lo"]), float(row[f"{right_key}_ci_hi"])
        )
        output.append({
            "analysis": analysis,
            "metric": metric,
            "model_pair": row["model_pair"],
            "dataset": row["dataset"],
            "left_gap": left_value,
            "left_ci_lo": float(row[f"{left_key}_ci_lo"]),
            "left_ci_hi": float(row[f"{left_key}_ci_hi"]),
            "right_gap": right_value,
            "right_ci_lo": float(row[f"{right_key}_ci_lo"]),
            "right_ci_hi": float(row[f"{right_key}_ci_hi"]),
            "point_flip": point_flip,
            "resolved_flip": point_flip and left_resolved and right_resolved,
        })
    summary = {
        "analysis": analysis,
        "metric": metric,
        "n_cells": len(frame),
        "point_flips": sum(row["point_flip"] for row in output),
        "resolved_flips": sum(row["resolved_flip"] for row in output),
        "mean_left_gap": float(frame[left_key].mean()),
        "mean_right_gap": float(frame[right_key].mean()),
    }
    return output, summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_root", type=Path, default=Path("results"))
    parser.add_argument("--csv_root", type=Path, default=Path("results_csv"))
    args = parser.parse_args()

    generation_rows: list[dict] = []
    mode_files = {
        "prompted": "verbalized_primary.jsonl",
        "legacy_bare": "bare.jsonl",
        "format_matched_bare": "bare_short.jsonl",
    }
    for pair in PAIRS:
        tag = f"{pair}-rlhf"
        for dataset in DATASETS:
            for mode, filename in mode_files.items():
                rows = load_jsonl(args.results_root / tag / dataset / filename)
                parsed = [row for row in rows if row.get("parsed_guess")]
                words = np.asarray(
                    [len(row["parsed_guess"].split()) for row in parsed], dtype=float
                )
                generation_rows.append({
                    "model_pair": pair,
                    "dataset": dataset,
                    "answer_origin": mode,
                    "n_rows": len(rows),
                    "n_parsed": len(parsed),
                    "parse_rate": len(parsed) / max(len(rows), 1),
                    "accuracy": float(np.mean([row["correct"] for row in parsed])),
                    "mean_words": float(words.mean()),
                    "median_words": float(np.median(words)),
                    "p90_words": float(np.percentile(words, 90)),
                })

    main_frame = pd.read_csv(args.csv_root / "paired_context_cells.csv")
    main_frame = main_frame[
        (main_frame["analysis_group"] == "main_7_8b")
        & main_frame["model_pair"].isin(PAIRS)
    ].copy()
    old_frame = pd.read_csv(args.csv_root / "reciprocal_control_cells.csv")
    short_frame = pd.read_csv(args.csv_root / "reciprocal_control_short_cells.csv")
    all_flip_rows: list[dict] = []
    summaries: list[dict] = []
    specifications = [
        (main_frame, "prompted_origin_main", "g_bare", "g_prefix"),
        (old_frame, "legacy_bare_origin", "g_bare", "g_prompted"),
        (short_frame, "short_origin_scored_legacy_bare", "g_bare", "g_prompted"),
        (short_frame, "short_origin_scored_at_origin", "g_origin", "g_prompted"),
    ]
    for frame, analysis, left, right in specifications:
        for metric in ("ece", "auroc"):
            rows, summary = flip_rows(frame, analysis, left, right, metric)
            all_flip_rows += rows
            summaries.append(summary)

    out_generation = args.csv_root / "reciprocal_short_generation_diagnostics.csv"
    out_flips = args.csv_root / "reciprocal_short_flip_diagnostics.csv"
    out_summary = args.csv_root / "reciprocal_short_diagnostic_summary.csv"
    pd.DataFrame(generation_rows).to_csv(out_generation, index=False)
    pd.DataFrame(all_flip_rows).to_csv(out_flips, index=False)
    pd.DataFrame(summaries).to_csv(out_summary, index=False)
    print(pd.DataFrame(summaries).to_string(index=False))
    print(f"\n[done] {out_generation}")
    print(f"[done] {out_flips}")
    print(f"[done] {out_summary}")


if __name__ == "__main__":
    main()
