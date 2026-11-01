"""Mean token score of the model's answer and of the reference, split by label.

Reads the per-item records written by ``gold_string_scoring.py`` and reports,
for each context, the mean token score on items whose answer is correct and on
items whose answer is wrong (mean over settings of per-setting means).  This
script performs no inference.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

CONTEXTS = ["bare", "answer_slot", "prompt"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("results_gold_string_5model"))
    ap.add_argument("--out", type=Path,
                    default=Path("results_csv/gold_string_by_label_5model.csv"))
    args = ap.parse_args()
    rows = []
    for path in sorted(args.root.glob("*/*/gold_string.jsonl")):
        model, dataset = path.parts[-3], path.parts[-2]
        for line in path.open(encoding="utf-8"):
            if line.strip():
                rec = json.loads(line)
                rec["model_pair"], rec["dataset"] = model, dataset
                rows.append(rec)
    df = pd.DataFrame(rows)
    out = []
    for ctx in CONTEXTS:
        for string in ("generated", "gold"):
            per = df.groupby(["model_pair", "dataset", "correct"])[
                f"tspan_{string}_{ctx}"].mean().unstack()
            out.append({"context": ctx, "scored_string": string,
                        "n_settings": len(per),
                        "mean_if_correct": float(per[True].mean()),
                        "mean_if_wrong": float(per[False].mean())})
    res = pd.DataFrame(out)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(args.out, index=False)
    print(res.round(3).to_string())


if __name__ == "__main__":
    main()
