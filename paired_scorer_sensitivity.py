"""Correctness-scorer sensitivity for the paired-context analysis."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from ece import expected_calibration_error


MAIN_MODELS = {"llama3-8b", "mistral-7b-v03", "qwen25-7b"}


def normalize(text: str) -> str:
    text = re.sub(r"[^a-z0-9\s]", " ", text.lower().strip())
    return re.sub(r"\s+", " ", text).strip()


def strict_correct(guess: str, gold_answers: list[str]) -> bool:
    guess_n = normalize(guess)
    return bool(guess_n) and any(guess_n == normalize(g) for g in gold_answers)


def safe_auc(c: np.ndarray, y: np.ndarray) -> float:
    return float(roc_auc_score(y, c)) if len(np.unique(y)) == 2 else float("nan")


def metrics(records: list[dict], label: str) -> dict:
    df = pd.DataFrame(records).dropna(
        subset=["parsed_confidence", "tspan_bare_same_answer",
                "tspan_prefix_same_answer"]
    )
    if label == "main":
        y = df["correct"].astype(int).to_numpy()
    else:
        y = np.array([
            strict_correct(r["parsed_guess"], r["gold_answers"])
            for r in df.to_dict("records")
        ], dtype=int)
    v = df["parsed_confidence"].to_numpy(float)
    b = df["tspan_bare_same_answer"].to_numpy(float)
    p = df["tspan_prefix_same_answer"].to_numpy(float)
    ev = expected_calibration_error(v, y, num_bins=10)
    eb = expected_calibration_error(b, y, num_bins=10)
    ep = expected_calibration_error(p, y, num_bins=10)
    return {
        "n": len(df), "accuracy": float(y.mean()),
        "g_bare": ev - eb, "g_prefix": ev - ep,
        "g_bare_auroc": safe_auc(v, y) - safe_auc(b, y),
        "g_prefix_auroc": safe_auc(v, y) - safe_auc(p, y),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("results_paired_context"))
    ap.add_argument("--out", type=Path,
                    default=Path("results_csv/paired_scorer_sensitivity.csv"))
    ap.add_argument("--models", nargs="*", default=sorted(MAIN_MODELS))
    args = ap.parse_args()

    rows = []
    for path in sorted(args.root.glob("*/*/paired_context.jsonl")):
        tag = path.parents[1].name
        model_pair, variant = tag.rsplit("-", 1)
        if model_pair not in args.models or variant != "rlhf":
            continue
        records = [json.loads(line) for line in path.open() if line.strip()]
        for label in ("main", "strict_exact"):
            rows.append({
                "model_pair": model_pair,
                "dataset": path.parent.name,
                "scorer": label,
                **metrics(records, label),
            })
    df = pd.DataFrame(rows)
    macro = df.groupby("scorer", as_index=False).mean(numeric_only=True)
    macro.insert(0, "model_pair", "macro")
    macro.insert(1, "dataset", "macro")
    out = pd.concat([df, macro], ignore_index=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(out[out.model_pair.eq("macro")].to_string(index=False))


if __name__ == "__main__":
    main()
