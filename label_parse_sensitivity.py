"""Main context shift without rows whose confidence came from the parser fallback.

The verbalized parser first reads the number after a ``Probability:`` label
and, if none matches, falls back to the first standalone 0/1/decimal anywhere
in the response.  This check drops every main-grid row whose confidence was
not read from a label match and recomputes the point estimates of the main
context shift (bare context -> ``Guess:`` slot).  This script performs no
inference.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from ece import expected_calibration_error
from parse_verbalized import _PROB_CONTINUOUS_PATTERNS

DATASETS = ["triviaqa", "sciq", "truthfulqa", "mmlu"]
LABEL_PATTERNS = _PROB_CONTINUOUS_PATTERNS[:3]


def from_label(text: str) -> bool:
    return any(p.search(text or "") for p in LABEL_PATTERNS)


def gaps(df: pd.DataFrame) -> dict[str, float]:
    v, y = df.verb.to_numpy(float), df.correct.to_numpy(float)
    out = {}
    for ctx in ("bare", "guess"):
        t = df[ctx].to_numpy(float)
        out[f"g_{ctx}"] = (expected_calibration_error(v, y, num_bins=10)
                           - expected_calibration_error(t, y, num_bins=10))
        out[f"g_{ctx}_auroc"] = roc_auc_score(y, v) - roc_auc_score(y, t)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_root", type=Path, default=Path("results_5model"))
    ap.add_argument("--paired_root", type=Path,
                    default=Path("results_paired_context_5model"))
    ap.add_argument("--models", nargs="+",
                    default=["llama3-8b", "mistral-7b-v03", "qwen25-7b",
                             "qwen35-9b", "ministral3-8b"])
    ap.add_argument("--out", type=Path,
                    default=Path("results_csv/label_parse_sensitivity_5model.csv"))
    args = ap.parse_args()
    rows = []
    for m in args.models:
        for ds in DATASETS:
            raw = {}
            for line in open(args.results_root / f"{m}-rlhf" / ds /
                             "verbalized_primary.jsonl", encoding="utf-8"):
                if line.strip():
                    r = json.loads(line)
                    raw[r["qid"]] = r.get("verbalized_text", "")
            recs = []
            for line in open(args.paired_root / f"{m}-rlhf" / ds /
                             "paired_context.jsonl", encoding="utf-8"):
                if line.strip():
                    r = json.loads(line)
                    recs.append({"qid": r["qid"], "verb": r["parsed_confidence"],
                                 "correct": r["correct"],
                                 "bare": r["tspan_bare_same_answer"],
                                 "guess": r["tspan_prefix_same_answer"],
                                 "label": from_label(raw.get(r["qid"], ""))})
            df = pd.DataFrame(recs).dropna(subset=["verb", "bare", "guess"])
            for subset, part in (("all", df), ("label_only", df[df.label])):
                rows.append({"model_pair": m, "dataset": ds, "subset": subset,
                             "n": len(part), **gaps(part)})
    out = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    for subset, part in out.groupby("subset"):
        dE = part.g_guess - part.g_bare
        dA = part.g_guess_auroc - part.g_bare_auroc
        print(subset, "rows", int(part.n.sum()),
              "mean|dg| ECE", round(dE.abs().mean(), 4),
              "AUROC", round(dA.abs().mean(), 4),
              "point flips ECE", int((np.sign(part.g_bare) != np.sign(part.g_guess)).sum()),
              "AUROC", int((np.sign(part.g_bare_auroc) != np.sign(part.g_guess_auroc)).sum()))
    print(f"[done] {args.out}")


if __name__ == "__main__":
    main()
