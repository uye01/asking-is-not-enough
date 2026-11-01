"""Recompute supplied-answer diagnostics with TriviaQA's canonical gold.

The original run supplied ``gold_answers[0]``.  TriviaQA places the canonical
``answer.value`` at the end of the locally stored gold list, so the new
``forced_canonical_gold`` run can be substituted for TriviaQA while the other
datasets retain their original gold run.  This script performs no inference.

Outputs
-------
``results_csv/canonical_gold_cells.csv``
    Per model--dataset diagnostics under the corrected gold selection.
``results_csv/canonical_gold_summary.csv``
    Paper-facing pooled and dataset-level paired effects.
``results_csv/canonical_gold_triviaqa_comparison.csv``
    Direct paired comparison of the old alias and canonical TriviaQA runs.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from parse_verbalized import _normalize
from plausible_wrong_validation import MANUAL_AUDIT, _audit_key


DATASETS = ["triviaqa", "sciq", "truthfulqa", "mmlu"]
PAIRS = ["llama3-8b", "mistral-7b-v03", "qwen25-7b"]


def load(path: Path) -> dict[str, dict]:
    with path.open(encoding="utf-8") as handle:
        return {row["qid"]: row for row in map(json.loads, handle) if row}


def ci(values: list[float], B: int, seed: int) -> tuple[float, float, float]:
    array = np.asarray(values, dtype=np.float64)
    if not len(array):
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    means = np.empty(B, dtype=np.float64)
    # Avoid allocating B x n for the largest pooled contrast.
    for index in range(B):
        means[index] = array[rng.integers(0, len(array), len(array))].mean()
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(array.mean()), float(lo), float(hi)


def stat(values: list[float], B: int, seed: int) -> dict[str, float | int]:
    mean, lo, hi = ci(values, B, seed)
    return {"n": len(values), "effect": mean, "ci_lo": lo, "ci_hi": hi}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_root", type=Path, default=Path("results"))
    parser.add_argument(
        "--prov_root", type=Path, default=Path("results_provenance")
    )
    parser.add_argument(
        "--out_cells", type=Path,
        default=Path("results_csv/canonical_gold_cells.csv"),
    )
    parser.add_argument(
        "--out_summary", type=Path,
        default=Path("results_csv/canonical_gold_summary.csv"),
    )
    parser.add_argument(
        "--out_comparison", type=Path,
        default=Path("results_csv/canonical_gold_triviaqa_comparison.csv"),
    )
    parser.add_argument("--B", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--models", nargs="*", default=None,
                    help="model pairs to analyze (default: PAIRS)")
    args = parser.parse_args()
    if args.models:
        PAIRS[:] = args.models

    effects: dict[str, dict[str, list[float]]] = {
        "gold_minus_self_wrong": {dataset: [] for dataset in DATASETS},
        "fraction_gold_le_self_wrong": {dataset: [] for dataset in DATASETS},
        "gold_minus_plausible_wrong_audited": {
            dataset: [] for dataset in DATASETS
        },
        "fraction_gold_le_plausible_wrong_audited": {
            dataset: [] for dataset in DATASETS
        },
        "generated_minus_gold_different": {
            dataset: [] for dataset in DATASETS
        },
        "generated_minus_gold_same": {dataset: [] for dataset in DATASETS},
    }
    cells: list[dict] = []
    comparisons: list[dict] = []
    comparison_pool: dict[str, list[float]] = {
        "all": [], "gold_string_changed": [], "gold_string_same": []
    }

    for pair_index, pair in enumerate(PAIRS):
        tag = f"{pair}-rlhf"
        for dataset_index, dataset in enumerate(DATASETS):
            self_records = load(
                args.results_root / tag / dataset / "verbalized_primary.jsonl"
            )
            old_gold = load(
                args.prov_root / tag / dataset / "forced_gold.jsonl"
            )
            gold_name = (
                "forced_canonical_gold.jsonl"
                if dataset == "triviaqa"
                else "forced_gold.jsonl"
            )
            gold_records = load(args.prov_root / tag / dataset / gold_name)
            wrong_records = load(
                args.prov_root / tag / dataset / "forced_distractor.jsonl"
            )

            gold_confidences: list[float] = []
            gold_self_wrong: list[float] = []
            gold_le_self_wrong: list[float] = []
            gold_plausible: list[float] = []
            gold_le_plausible: list[float] = []
            gold_lt_plausible: list[float] = []
            formulation_diff: list[float] = []
            formulation_same: list[float] = []
            n_plausible_original = 0
            n_semantic_equivalent_removed = 0

            for qid, gold in gold_records.items():
                gold_conf = gold.get("parsed_confidence")
                if gold_conf is None:
                    continue
                gold_confidences.append(float(gold_conf))
                self_record = self_records.get(qid)
                if self_record and self_record.get("parsed_confidence") is not None:
                    self_conf = float(self_record["parsed_confidence"])
                    if not self_record.get("correct", False):
                        difference = float(gold_conf) - self_conf
                        gold_self_wrong.append(difference)
                        gold_le_self_wrong.append(float(difference <= 0))
                    else:
                        self_string = self_record.get("parsed_guess") or ""
                        gold_string = gold.get("forced_guess") or ""
                        if self_string and gold_string:
                            value = self_conf - float(gold_conf)
                            target = (
                                formulation_same
                                if _normalize(self_string) == _normalize(gold_string)
                                else formulation_diff
                            )
                            target.append(value)

                wrong = wrong_records.get(qid)
                if (
                    wrong is None
                    or wrong.get("parsed_confidence") is None
                    or wrong.get("distractor_source") == "mismatched_gold"
                ):
                    continue
                n_plausible_original += 1
                audit_label, _ = MANUAL_AUDIT.get(
                    _audit_key(dataset, qid, wrong.get("forced_guess", "")),
                    ("not_flagged", ""),
                )
                if audit_label == "accepted_equivalent":
                    n_semantic_equivalent_removed += 1
                    continue
                difference = float(gold_conf) - float(wrong["parsed_confidence"])
                gold_plausible.append(difference)
                gold_le_plausible.append(float(difference <= 0))
                gold_lt_plausible.append(float(difference < 0))

            effects["gold_minus_self_wrong"][dataset] += gold_self_wrong
            effects["fraction_gold_le_self_wrong"][dataset] += gold_le_self_wrong
            effects["gold_minus_plausible_wrong_audited"][dataset] += gold_plausible
            effects["fraction_gold_le_plausible_wrong_audited"][dataset] += gold_le_plausible
            effects["generated_minus_gold_different"][dataset] += formulation_diff
            effects["generated_minus_gold_same"][dataset] += formulation_same

            def mean(values: list[float]) -> float:
                return float(np.mean(values)) if values else np.nan

            cells.append({
                "pair": pair,
                "dataset": dataset,
                "gold_source": "canonical" if dataset == "triviaqa" else "primary",
                "n_gold": len(gold_confidences),
                "mean_gold_confidence": mean(gold_confidences),
                "n_gold_minus_self_wrong": len(gold_self_wrong),
                "gold_minus_self_wrong": mean(gold_self_wrong),
                "fraction_gold_le_self_wrong": mean(gold_le_self_wrong),
                "n_plausible_original": n_plausible_original,
                "n_semantic_equivalent_removed": n_semantic_equivalent_removed,
                "n_gold_minus_plausible_wrong_audited": len(gold_plausible),
                "gold_minus_plausible_wrong_audited": mean(gold_plausible),
                "fraction_gold_le_plausible_wrong_audited": mean(gold_le_plausible),
                # strict part of the "gold <= wrong" fraction; the rest are ties
                "fraction_gold_lt_plausible_wrong_audited": mean(gold_lt_plausible),
                "n_formulation_different": len(formulation_diff),
                "generated_minus_gold_different": mean(formulation_diff),
                "n_formulation_same": len(formulation_same),
                "generated_minus_gold_same": mean(formulation_same),
            })

            if dataset == "triviaqa":
                old_minus_new_all: list[float] = []
                old_minus_new_changed: list[float] = []
                old_minus_new_same: list[float] = []
                for qid, new in gold_records.items():
                    old = old_gold.get(qid)
                    if (
                        old is None
                        or old.get("parsed_confidence") is None
                        or new.get("parsed_confidence") is None
                    ):
                        continue
                    value = float(new["parsed_confidence"]) - float(
                        old["parsed_confidence"]
                    )
                    old_minus_new_all.append(value)
                    group = (
                        old_minus_new_same
                        if _normalize(old.get("forced_guess", ""))
                        == _normalize(new.get("forced_guess", ""))
                        else old_minus_new_changed
                    )
                    group.append(value)
                for group_name, values in [
                    ("all", old_minus_new_all),
                    ("gold_string_changed", old_minus_new_changed),
                    ("gold_string_same", old_minus_new_same),
                ]:
                    comparison_pool[group_name] += values
                    result = stat(
                        values, args.B,
                        args.seed + pair_index * 20 + dataset_index * 3,
                    )
                    comparisons.append({
                        "pair": pair,
                        "subset": group_name,
                        "effect_definition": "canonical_confidence_minus_old_alias_confidence",
                        **result,
                    })

    for group_index, (group_name, values) in enumerate(comparison_pool.items()):
        comparisons.append({
            "pair": "pooled_main_7_8b",
            "subset": group_name,
            "effect_definition": "canonical_confidence_minus_old_alias_confidence",
            **stat(values, args.B, args.seed + 900 + group_index),
        })

    summary: list[dict] = []
    for effect_index, (effect_name, by_dataset) in enumerate(effects.items()):
        for dataset_index, dataset in enumerate(DATASETS):
            result = stat(
                by_dataset[dataset], args.B,
                args.seed + effect_index * 100 + dataset_index,
            )
            summary.append({
                "scope": "main_7_8b",
                "dataset": dataset,
                "contrast": effect_name,
                **result,
            })
        pooled = [value for dataset in DATASETS for value in by_dataset[dataset]]
        result = stat(pooled, args.B, args.seed + effect_index * 100 + 99)
        summary.append({
            "scope": "main_7_8b",
            "dataset": "pooled",
            "contrast": effect_name,
            **result,
        })

    for path in (args.out_cells, args.out_summary, args.out_comparison):
        path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(cells).to_csv(args.out_cells, index=False)
    pd.DataFrame(summary).to_csv(args.out_summary, index=False)
    pd.DataFrame(comparisons).to_csv(args.out_comparison, index=False)

    summary_frame = pd.DataFrame(summary)
    comparison_frame = pd.DataFrame(comparisons)
    print("=== Corrected main-model pooled effects ===")
    print(
        summary_frame[summary_frame.dataset == "pooled"].to_string(index=False)
    )
    print("\n=== Direct TriviaQA canonical-vs-old comparison ===")
    print(comparison_frame.to_string(index=False))
    print(f"\n[done] {args.out_cells}")
    print(f"[done] {args.out_summary}")
    print(f"[done] {args.out_comparison}")


if __name__ == "__main__":
    main()
