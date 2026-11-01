"""Own wrong answer versus another model's wrong answer, on the same questions.

For each model and dataset, take the questions the model answered wrongly and
for which a cross-model wrong answer (``forced_distractor`` with a model as its
source, not ``mismatched_gold``) was supplied.  Candidates that the manual
semantic audit accepted as equivalent to the reference are dropped, as in
``canonical_gold_analysis.py``.  On these matched questions we compare three
stated confidences: the model's own wrong answer (generated together with its
confidence), the supplied canonical reference (TriviaQA: ``answer.value``),
and the supplied wrong answer of another model.

The model is never told who wrote a supplied answer, so a gap between its own
wrong answer and another model's wrong answer does not separate a preference
for its own output from agreement with its own belief.

Also reports, for the supplied-answer section, the tie split of the
gold-versus-plausible-wrong comparison and the accuracy of the model on the
questions that received off-type versus plausible wrong candidates.
This script performs no inference.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from canonical_gold_analysis import load, stat
from plausible_wrong_validation import MANUAL_AUDIT, _audit_key

DATASETS = ["triviaqa", "sciq", "truthfulqa", "mmlu"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_root", type=Path, default=Path("results_5model"))
    ap.add_argument("--prov_root", type=Path,
                    default=Path("results_provenance_5model"))
    ap.add_argument("--models", nargs="+",
                    default=["llama3-8b", "mistral-7b-v03", "qwen25-7b",
                             "qwen35-9b", "ministral3-8b"])
    ap.add_argument("--out", type=Path,
                    default=Path("results_csv/own_vs_other_wrong_5model.csv"))
    ap.add_argument("--B", type=int, default=10_000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    pools = {"own_wrong_minus_other_wrong": [], "gold_minus_own_wrong": [],
             "gold_minus_other_wrong": []}
    acc_offtype, acc_plausible = [], []
    rows = []
    for pair in args.models:
        tag = f"{pair}-rlhf"
        for dataset in DATASETS:
            own = load(args.results_root / tag / dataset / "verbalized_primary.jsonl")
            gold_name = ("forced_canonical_gold.jsonl" if dataset == "triviaqa"
                         else "forced_gold.jsonl")
            gold = load(args.prov_root / tag / dataset / gold_name)
            wrong = load(args.prov_root / tag / dataset / "forced_distractor.jsonl")
            cell = {k: [] for k in pools}
            for qid, w in wrong.items():
                o = own.get(qid)
                if o is None or w.get("parsed_confidence") is None:
                    continue
                if w.get("distractor_source") == "mismatched_gold":
                    acc_offtype.append(float(bool(o.get("correct"))))
                    continue
                acc_plausible.append(float(bool(o.get("correct"))))
                g = gold.get(qid)
                if (o.get("correct") or o.get("parsed_confidence") is None
                        or g is None or g.get("parsed_confidence") is None):
                    continue
                label, _ = MANUAL_AUDIT.get(
                    _audit_key(dataset, qid, w.get("forced_guess", "")),
                    ("not_flagged", ""))
                if label == "accepted_equivalent":
                    continue
                yo, yw, yg = (float(o["parsed_confidence"]),
                              float(w["parsed_confidence"]),
                              float(g["parsed_confidence"]))
                cell["own_wrong_minus_other_wrong"].append(yo - yw)
                cell["gold_minus_own_wrong"].append(yg - yo)
                cell["gold_minus_other_wrong"].append(yg - yw)
            for k, v in cell.items():
                pools[k] += v
                rows.append({"scope": pair, "dataset": dataset, "contrast": k,
                             "n": len(v),
                             "effect": float(np.mean(v)) if v else np.nan})
    for i, (k, v) in enumerate(pools.items()):
        r = stat(v, args.B, args.seed + 700 + i)
        rows.append({"scope": "pooled", "dataset": "all", "contrast": k, **r})
        arr = np.asarray(v)
        rows.append({"scope": "pooled", "dataset": "all",
                     "contrast": f"{k}_fraction_positive", "n": len(v),
                     "effect": float((arr > 0).mean())})
        rows.append({"scope": "pooled", "dataset": "all",
                     "contrast": f"{k}_fraction_tie", "n": len(v),
                     "effect": float((arr == 0).mean())})
    rows.append({"scope": "pooled", "dataset": "all",
                 "contrast": "model_accuracy_on_offtype_questions",
                 "n": len(acc_offtype), "effect": float(np.mean(acc_offtype))})
    rows.append({"scope": "pooled", "dataset": "all",
                 "contrast": "model_accuracy_on_plausible_wrong_questions",
                 "n": len(acc_plausible), "effect": float(np.mean(acc_plausible))})
    out = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(out[out.scope == "pooled"].to_string())
    print(f"[done] {args.out}")


if __name__ == "__main__":
    main()
