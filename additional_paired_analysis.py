"""Offline analyses for the same-answer paired confidence comparison.

This script adds three checks that require no model inference:

1. tie-aware area under the risk--coverage curve (AURC),
2. cross-context calibration transfer with cross-fitted calibrators, and
3. the main ECE/AUROC comparison on structurally format-compliant outputs.

The main and reciprocal inputs already contain one fixed answer, one fixed
correctness label, and all three confidence scores.  The format check joins
the prompted-origin records to the cached raw verbalized generations by qid.

Run from ``code/``:

    python additional_paired_analysis.py
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from ece import expected_calibration_error
from seeding import cell_seed


MODEL_TAGS = [
    "llama3-8b-rlhf",
    "mistral-7b-v03-rlhf",
    "qwen25-7b-rlhf",
]
DATASETS = ["triviaqa", "sciq", "truthfulqa", "mmlu"]
TIE_EPS = 1e-12
SCORE_EPS = 1e-6

# Structural compliance with the requested two-line response.  Whitespace
# around values and the valid endpoint forms 0/1 are allowed, but labels,
# order, and the absence of extra commentary are enforced.
FORMAT_RE = re.compile(
    r"^Guess:[ \t]*[^\n]+[ \t]*\n"
    r"Probability:[ \t]*(?:0(?:\.\d+)?|1(?:\.0+)?)[ \t]*$"
)


@dataclass(frozen=True)
class AnalysisSpec:
    """One fixed-answer comparison with an explicit source-score field."""

    analysis_id: str
    answer_origin: str
    source_protocol: str
    root: Path
    filename: str
    source_field: str
    prompted_field: str


def load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def model_pair(tag: str) -> str:
    return tag.removesuffix("-rlhf")


def clean_arrays(
    records: list[dict], source_field: str, prompted_field: str
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    df = pd.DataFrame(records).dropna(
        subset=[
            "parsed_confidence",
            source_field,
            prompted_field,
            "correct",
        ]
    )
    return (
        df,
        df["correct"].astype(int).to_numpy(),
        df["parsed_confidence"].to_numpy(dtype=np.float64),
        df[source_field].to_numpy(dtype=np.float64),
        df[prompted_field].to_numpy(dtype=np.float64),
    )


def tie_aware_aurc(confidence: np.ndarray, labels: np.ndarray) -> float:
    """Expected AURC under a uniformly random ordering within confidence ties.

    At an intermediate prefix of size ``j`` inside a tie group with ``m``
    items and ``e`` errors, the expected added errors are ``j * e / m``.
    This makes the result invariant to input-file order while retaining the
    usual AURC definition when every confidence value is unique.
    """
    c = np.asarray(confidence, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    if len(c) == 0 or len(c) != len(y):
        return float("nan")

    order = np.argsort(-c, kind="mergesort")
    c_sorted = c[order]
    errors = (1 - y[order]).astype(np.float64)
    starts = np.flatnonzero(np.r_[True, c_sorted[1:] != c_sorted[:-1]])
    ends = np.r_[starts[1:], len(c_sorted)]

    sizes = ends - starts
    group_errors = np.add.reduceat(errors, starts)
    errors_before = np.r_[0.0, np.cumsum(group_errors)[:-1]]
    within_group = (
        np.arange(len(c), dtype=np.float64)
        - np.repeat(starts, sizes)
        + 1.0
    )
    expected_errors = (
        np.repeat(errors_before, sizes)
        + within_group * np.repeat(group_errors / sizes, sizes)
    )
    risks = expected_errors / np.arange(1, len(c) + 1, dtype=np.float64)
    return float(risks.mean())


def safe_auroc(confidence: np.ndarray, labels: np.ndarray) -> float:
    if len(np.unique(labels)) < 2:
        return float("nan")
    return float(roc_auc_score(labels, confidence))


def ece10(confidence: np.ndarray, labels: np.ndarray) -> float:
    return float(expected_calibration_error(confidence, labels, num_bins=10))


def metric_triplet(
    labels: np.ndarray,
    verbalized: np.ndarray,
    bare: np.ndarray,
    prompted: np.ndarray,
) -> dict[str, float]:
    out: dict[str, float] = {}
    for metric, fn in (
        ("ece", ece10),
        ("auroc", safe_auroc),
        ("aurc", tie_aware_aurc),
    ):
        out[f"{metric}_verb"] = fn(verbalized, labels)
        out[f"{metric}_bare"] = fn(bare, labels)
        out[f"{metric}_prompted"] = fn(prompted, labels)
        out[f"{metric}_g_bare"] = (
            out[f"{metric}_verb"] - out[f"{metric}_bare"]
        )
        out[f"{metric}_g_prompted"] = (
            out[f"{metric}_verb"] - out[f"{metric}_prompted"]
        )
        out[f"{metric}_context_shift"] = (
            out[f"{metric}_g_bare"] - out[f"{metric}_g_prompted"]
        )
    return out


def sign_flip(a: float, b: float) -> bool:
    def sign(x: float) -> float:
        return 0.0 if abs(x) <= TIE_EPS else float(np.sign(x))

    return sign(a) != sign(b)


def risk_coverage(
    specs: list[AnalysisSpec], out_cells: Path, out_macro: Path,
    bootstrap: int, seed: int, cell_seeds: bool = False,
) -> None:
    rows: list[dict] = []
    samples: dict[str, list[dict[str, np.ndarray]]] = {}
    for spec in specs:
        for tag in MODEL_TAGS:
            for dataset in DATASETS:
                path = spec.root / tag / dataset / spec.filename
                if not path.exists():
                    raise FileNotFoundError(f"missing expected analysis cell: {path}")
                _, y, v, b, p = clean_arrays(
                    load_jsonl(path), spec.source_field, spec.prompted_field
                )
                point = metric_triplet(y, v, b, p)
                row = {
                    "analysis_id": spec.analysis_id,
                    "answer_origin": spec.answer_origin,
                    "source_protocol": spec.source_protocol,
                    "source_field": spec.source_field,
                    "prompted_field": spec.prompted_field,
                    "model_pair": model_pair(tag),
                    "dataset": dataset,
                    "n": len(y),
                    **point,
                }

                rng = np.random.default_rng(
                    cell_seed(seed, spec.analysis_id, tag, dataset)
                    if cell_seeds else seed + len(rows) * 1009
                )
                keys = [
                    "aurc_verb",
                    "aurc_bare",
                    "aurc_prompted",
                    "aurc_g_bare",
                    "aurc_g_prompted",
                    "aurc_context_shift",
                ]
                boot = {key: np.empty(bootstrap) for key in keys}
                for draw in range(bootstrap):
                    idx = rng.integers(0, len(y), size=len(y))
                    av = tie_aware_aurc(v[idx], y[idx])
                    ab = tie_aware_aurc(b[idx], y[idx])
                    ap = tie_aware_aurc(p[idx], y[idx])
                    values = {
                        "aurc_verb": av,
                        "aurc_bare": ab,
                        "aurc_prompted": ap,
                        "aurc_g_bare": av - ab,
                        "aurc_g_prompted": av - ap,
                        "aurc_context_shift": ap - ab,
                    }
                    for key in keys:
                        boot[key][draw] = values[key]
                for key in keys:
                    lo, hi = np.percentile(boot[key], [2.5, 97.5])
                    row[f"{key}_ci_lo"] = float(lo)
                    row[f"{key}_ci_hi"] = float(hi)
                rows.append(row)
                samples.setdefault(spec.analysis_id, []).append(boot)

    cells = pd.DataFrame(rows).sort_values(
        ["analysis_id", "model_pair", "dataset"]
    )
    expected_cells = len(specs) * len(MODEL_TAGS) * len(DATASETS)
    if len(cells) != expected_cells:
        raise RuntimeError(
            f"risk--coverage expected {expected_cells} cells, found {len(cells)}"
        )
    out_cells.parent.mkdir(parents=True, exist_ok=True)
    cells.to_csv(out_cells, index=False)

    macro_rows: list[dict] = []
    for analysis_id, group in cells.groupby("analysis_id", sort=True):
        macro: dict[str, float | int | str] = {
            "analysis_id": analysis_id,
            "answer_origin": group["answer_origin"].iloc[0],
            "source_protocol": group["source_protocol"].iloc[0],
            "source_field": group["source_field"].iloc[0],
            "prompted_field": group["prompted_field"].iloc[0],
            "n_cells": len(group),
        }
        for key in (
            "aurc_verb",
            "aurc_bare",
            "aurc_prompted",
            "aurc_g_bare",
            "aurc_g_prompted",
            "aurc_context_shift",
        ):
            macro[key] = float(group[key].mean())
            arr = np.mean(
                np.stack(
                    [sample[key] for sample in samples[analysis_id]], axis=0
                ),
                axis=0,
            )
            lo, hi = np.percentile(arr, [2.5, 97.5])
            macro[f"{key}_ci_lo"] = float(lo)
            macro[f"{key}_ci_hi"] = float(hi)
        macro["winner_changes"] = int(
            sum(
                sign_flip(a, b)
                for a, b in zip(
                    group["aurc_g_bare"], group["aurc_g_prompted"]
                )
            )
        )
        macro["verbalized_wins_bare"] = int(
            (group["aurc_g_bare"] < 0).sum()
        )
        macro["verbalized_wins_prompted"] = int(
            (group["aurc_g_prompted"] < 0).sum()
        )
        macro_rows.append(macro)
    pd.DataFrame(macro_rows).to_csv(out_macro, index=False)


def logit_scores(values: np.ndarray) -> np.ndarray:
    clipped = np.clip(values, SCORE_EPS, 1.0 - SCORE_EPS)
    return np.log(clipped / (1.0 - clipped)).reshape(-1, 1)


def fit_calibrator(method: str, scores: np.ndarray, labels: np.ndarray):
    if method == "isotonic":
        model = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        model.fit(scores, labels)
        return lambda x: model.predict(x)
    if method == "platt":
        model = LogisticRegression(C=1e6, solver="lbfgs", max_iter=2000)
        model.fit(logit_scores(scores), labels)
        return lambda x: model.predict_proba(logit_scores(x))[:, 1]
    raise ValueError(f"unknown calibration method: {method}")


def one_transfer_split(
    labels: np.ndarray,
    bare: np.ndarray,
    prompted: np.ndarray,
    method: str,
    folds: int,
    seed: int,
) -> dict[str, float]:
    pred = {
        "bare_in": np.full(len(labels), np.nan),
        "prompted_to_bare": np.full(len(labels), np.nan),
        "prompted_in": np.full(len(labels), np.nan),
        "bare_to_prompted": np.full(len(labels), np.nan),
    }
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    for train, test in splitter.split(bare, labels):
        calibrate_bare = fit_calibrator(method, bare[train], labels[train])
        calibrate_prompted = fit_calibrator(
            method, prompted[train], labels[train]
        )
        pred["bare_in"][test] = calibrate_bare(bare[test])
        pred["prompted_to_bare"][test] = calibrate_prompted(bare[test])
        pred["prompted_in"][test] = calibrate_prompted(prompted[test])
        pred["bare_to_prompted"][test] = calibrate_bare(prompted[test])

    if any(np.isnan(values).any() for values in pred.values()):
        raise RuntimeError("cross-fitting left missing predictions")

    out: dict[str, float] = {}
    for metric, fn in (
        ("brier", lambda c, y: float(brier_score_loss(y, c))),
        ("ece", ece10),
    ):
        for name, values in pred.items():
            out[f"{metric}_{name}"] = fn(values, labels)
        out[f"{metric}_penalty_bare"] = (
            out[f"{metric}_prompted_to_bare"] - out[f"{metric}_bare_in"]
        )
        out[f"{metric}_penalty_prompted"] = (
            out[f"{metric}_bare_to_prompted"] - out[f"{metric}_prompted_in"]
        )
    return out


def calibration_transfer(
    specs: list[AnalysisSpec], out_cells: Path, out_macro: Path,
    folds: int, repeats: int, seed: int,
) -> None:
    rows: list[dict] = []
    metric_keys = [
        f"{metric}_{name}"
        for metric in ("brier", "ece")
        for name in (
            "bare_in",
            "prompted_to_bare",
            "prompted_in",
            "bare_to_prompted",
            "penalty_bare",
            "penalty_prompted",
        )
    ]
    for spec in specs:
        for tag in MODEL_TAGS:
            for dataset in DATASETS:
                path = spec.root / tag / dataset / spec.filename
                if not path.exists():
                    raise FileNotFoundError(f"missing expected analysis cell: {path}")
                _, y, _, b, p = clean_arrays(
                    load_jsonl(path), spec.source_field, spec.prompted_field
                )
                for method in ("isotonic", "platt"):
                    repeated = [
                        one_transfer_split(
                            y, b, p, method, folds, seed + 7919 * repeat
                        )
                        for repeat in range(repeats)
                    ]
                    row: dict[str, float | int | str] = {
                        "analysis_id": spec.analysis_id,
                        "answer_origin": spec.answer_origin,
                        "source_protocol": spec.source_protocol,
                        "source_field": spec.source_field,
                        "prompted_field": spec.prompted_field,
                        "model_pair": model_pair(tag),
                        "dataset": dataset,
                        "method": method,
                        "n": len(y),
                        "folds": folds,
                        "repeats": repeats,
                    }
                    for key in metric_keys:
                        values = np.asarray([result[key] for result in repeated])
                        row[key] = float(values.mean())
                        row[f"{key}_repeat_sd"] = float(values.std(ddof=1))
                        if "penalty" in key:
                            row[f"{key}_repeat_min"] = float(values.min())
                            row[f"{key}_repeat_max"] = float(values.max())
                    rows.append(row)

    cells = pd.DataFrame(rows).sort_values(
        ["analysis_id", "method", "model_pair", "dataset"]
    )
    expected_cells = len(specs) * len(MODEL_TAGS) * len(DATASETS) * 2
    if len(cells) != expected_cells:
        raise RuntimeError(
            f"calibration transfer expected {expected_cells} cells, "
            f"found {len(cells)}"
        )
    out_cells.parent.mkdir(parents=True, exist_ok=True)
    cells.to_csv(out_cells, index=False)

    macro_rows: list[dict] = []
    for (analysis_id, method), group in cells.groupby(
        ["analysis_id", "method"], sort=True
    ):
        macro: dict[str, float | int | str] = {
            "analysis_id": analysis_id,
            "answer_origin": group["answer_origin"].iloc[0],
            "source_protocol": group["source_protocol"].iloc[0],
            "source_field": group["source_field"].iloc[0],
            "prompted_field": group["prompted_field"].iloc[0],
            "method": method,
            "n_cells": len(group),
        }
        for key in metric_keys:
            macro[key] = float(group[key].mean())
        for metric in ("brier", "ece"):
            for target in ("bare", "prompted"):
                key = f"{metric}_penalty_{target}"
                macro[f"positive_{key}"] = int((group[key] > 0).sum())
                macro[f"positive_all_repeats_{key}"] = int(
                    (group[f"{key}_repeat_min"] > 0).sum()
                )
        macro_rows.append(macro)
    pd.DataFrame(macro_rows).to_csv(out_macro, index=False)


def is_format_compliant(text: str) -> bool:
    return bool(FORMAT_RE.fullmatch((text or "").strip()))


def format_subset(
    paired_root: Path, raw_root: Path, out_cells: Path, out_macro: Path
) -> None:
    rows: list[dict] = []
    for tag in MODEL_TAGS:
        for dataset in DATASETS:
            paired_path = paired_root / tag / dataset / "paired_context.jsonl"
            raw_path = raw_root / tag / dataset / "verbalized_primary.jsonl"
            if not (paired_path.exists() and raw_path.exists()):
                continue
            paired = load_jsonl(paired_path)
            compliant_qids = {
                rec["qid"]
                for rec in load_jsonl(raw_path)
                if is_format_compliant(rec.get("verbalized_text", ""))
            }
            kept = [rec for rec in paired if rec["qid"] in compliant_qids]
            _, y_all, v_all, b_all, p_all = clean_arrays(
                paired,
                "tspan_bare_same_answer",
                "tspan_prefix_same_answer",
            )
            _, y, v, b, p = clean_arrays(
                kept,
                "tspan_bare_same_answer",
                "tspan_prefix_same_answer",
            )
            full = metric_triplet(y_all, v_all, b_all, p_all)
            subset = metric_triplet(y, v, b, p)
            row: dict[str, float | int | str] = {
                "model_pair": model_pair(tag),
                "dataset": dataset,
                "n_full": len(y_all),
                "n_format": len(y),
                "format_rate": len(y) / max(len(y_all), 1),
            }
            for metric in ("ece", "auroc", "aurc"):
                for key in (
                    "verb", "bare", "prompted", "g_bare", "g_prompted",
                    "context_shift",
                ):
                    row[f"{metric}_{key}_full"] = full[f"{metric}_{key}"]
                    row[f"{metric}_{key}_format"] = subset[f"{metric}_{key}"]
            rows.append(row)

    cells = pd.DataFrame(rows).sort_values(["model_pair", "dataset"])
    expected_cells = len(MODEL_TAGS) * len(DATASETS)
    if len(cells) != expected_cells:
        raise RuntimeError(
            f"format subset expected {expected_cells} cells, found {len(cells)}"
        )
    out_cells.parent.mkdir(parents=True, exist_ok=True)
    cells.to_csv(out_cells, index=False)

    macro: dict[str, float | int | str] = {
        "analysis": "format_compliant_subset",
        "n_cells": len(cells),
        "n_full": int(cells["n_full"].sum()),
        "n_format": int(cells["n_format"].sum()),
        "micro_format_rate": float(cells["n_format"].sum() / cells["n_full"].sum()),
        "macro_format_rate": float(cells["format_rate"].mean()),
    }
    for metric in ("ece", "auroc", "aurc"):
        for key in (
            "verb", "bare", "prompted", "g_bare", "g_prompted",
            "context_shift",
        ):
            for suffix in ("full", "format"):
                name = f"{metric}_{key}_{suffix}"
                macro[name] = float(cells[name].mean())
        macro[f"winner_changes_{metric}_full"] = int(
            sum(
                sign_flip(a, b)
                for a, b in zip(
                    cells[f"{metric}_g_bare_full"],
                    cells[f"{metric}_g_prompted_full"],
                )
            )
        )
        macro[f"winner_changes_{metric}_format"] = int(
            sum(
                sign_flip(a, b)
                for a, b in zip(
                    cells[f"{metric}_g_bare_format"],
                    cells[f"{metric}_g_prompted_format"],
                )
            )
        )
    pd.DataFrame([macro]).to_csv(out_macro, index=False)


def validate_tie_aware_aurc() -> None:
    # With no ties, the implementation equals the ordinary sorted-prefix AURC.
    c = np.array([0.9, 0.7, 0.4, 0.1])
    y = np.array([1, 0, 1, 0])
    order = np.argsort(-c)
    ordinary = np.mean(
        np.cumsum(1 - y[order]) / np.arange(1, len(y) + 1)
    )
    assert abs(tie_aware_aurc(c, y) - ordinary) < 1e-12

    # When all scores tie, expected risk is the global error rate at every
    # coverage, and permuting the rows cannot change the result.
    c = np.ones(6)
    y = np.array([1, 0, 1, 0, 0, 1])
    expected = float((1 - y).mean())
    assert abs(tie_aware_aurc(c, y) - expected) < 1e-12
    assert abs(tie_aware_aurc(c[::-1], y[::-1]) - expected) < 1e-12


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--paired_root", type=Path, default=Path("results_paired_context"))
    parser.add_argument(
        "--reciprocal_root",
        type=Path,
        default=Path("results_reciprocal_control_short"),
    )
    parser.add_argument("--raw_root", type=Path, default=Path("results"))
    parser.add_argument("--out_root", type=Path, default=Path("results_csv"))
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--seed", type=int, default=20260803)
    parser.add_argument("--cell_seeds", action="store_true",
                        help="Seed each cell's bootstrap from its identity "
                             "(analysis, model, dataset) instead of its "
                             "iteration order.")
    parser.add_argument("--models", nargs="*", default=None,
                        help="Model tags to analyze (default: MODEL_TAGS).")
    parser.add_argument("--specs", nargs="*", default=None,
                        help="Analysis ids to run (default: all four).")
    parser.add_argument("--suffix", default="",
                        help="Appended to every output filename stem.")
    args = parser.parse_args()
    if args.models:
        MODEL_TAGS[:] = args.models

    validate_tie_aware_aurc()
    specs = [
        AnalysisSpec(
            "prompted_natural",
            "prompted",
            "natural_assistant_start",
            args.paired_root,
            "paired_context.jsonl",
            "tspan_bare_same_answer",
            "tspan_prefix_same_answer",
        ),
        AnalysisSpec(
            "prompted_symmetric",
            "prompted",
            "assistant_side_answer_slot",
            args.paired_root,
            "paired_context.jsonl",
            "tspan_bare_assistant_slot_same_answer",
            "tspan_prefix_same_answer",
        ),
        AnalysisSpec(
            "bare_short_natural",
            "bare_short",
            "natural_assistant_start",
            args.reciprocal_root,
            "reciprocal_control.jsonl",
            "tspan_origin_same_answer",
            "tspan_prompted_same_answer",
        ),
        AnalysisSpec(
            "bare_short_symmetric",
            "bare_short",
            "assistant_side_answer_slot",
            args.reciprocal_root,
            "reciprocal_control.jsonl",
            "tspan_origin_assistant_slot_same_answer",
            "tspan_prompted_same_answer",
        ),
    ]
    if args.specs:
        unknown = set(args.specs) - {s.analysis_id for s in specs}
        if unknown:
            raise ValueError(f"unknown analysis ids: {sorted(unknown)}")
        specs = [s for s in specs if s.analysis_id in args.specs]
    sfx = args.suffix
    risk_coverage(
        specs,
        args.out_root / f"risk_coverage_cells{sfx}.csv",
        args.out_root / f"risk_coverage_macro{sfx}.csv",
        args.bootstrap,
        args.seed,
        cell_seeds=args.cell_seeds,
    )
    calibration_transfer(
        specs,
        args.out_root / f"calibration_transfer_cells{sfx}.csv",
        args.out_root / f"calibration_transfer_macro{sfx}.csv",
        args.folds,
        args.repeats,
        args.seed,
    )
    format_subset(
        args.paired_root,
        args.raw_root,
        args.out_root / f"format_subset_cells{sfx}.csv",
        args.out_root / f"format_subset_macro{sfx}.csv",
    )
    print("[done] additional paired analyses written to", args.out_root)


if __name__ == "__main__":
    main()
