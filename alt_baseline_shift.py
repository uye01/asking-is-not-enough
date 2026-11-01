"""Context shift measured from the answer-only instruction instead of the bare turn.

Uses the stored decomposition scores (``factorial_a.jsonl``): the token score
of each main answer read after the answer-only instruction with an
assistant-side ``Answer:`` (cell S_A) and in the ``Guess:`` slot (cell C_G).
The verbalized score and labels are those of the main comparison, so the gap
change is Δg = g(C_G) - g(S_A).  Per-setting paired bootstrap intervals use
cell-fixed seeds, as in the main tables.

Writes ``results_csv/alt_baseline_shift_{cells,macro}_5model.csv``.

With ``--root results_paired_context_5model --file paired_context.jsonl
--src_field tspan_bare_same_answer --tgt_field
tspan_bare_assistant_slot_same_answer --tag boundary`` the same code gives the
boundary step (bare turn -> ``Answer:`` slot) with intervals.
"""

from __future__ import annotations

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from ece import expected_calibration_error
from seeding import cell_seed

DATASETS = ["triviaqa", "sciq", "truthfulqa", "mmlu"]
MODELS = ["llama3-8b", "mistral-7b-v03", "qwen25-7b", "qwen35-9b",
          "ministral3-8b"]


def _stats(v, s, t, y):
    ev = expected_calibration_error(v, y, num_bins=10)
    out = {"g_src": ev - expected_calibration_error(s, y, num_bins=10),
           "g_tgt": ev - expected_calibration_error(t, y, num_bins=10)}
    if 0 < y.sum() < len(y):
        av = roc_auc_score(y, v)
        out["g_src_auroc"] = av - roc_auc_score(y, s)
        out["g_tgt_auroc"] = av - roc_auc_score(y, t)
    else:
        out["g_src_auroc"] = out["g_tgt_auroc"] = np.nan
    out["dg"] = out["g_tgt"] - out["g_src"]
    out["dg_auroc"] = out["g_tgt_auroc"] - out["g_src_auroc"]
    return out


def _cell(job):
    args, pair, ds, src_field, tgt_field = job
    path = args.root / f"{pair}-rlhf" / ds / args.file
    df = pd.DataFrame([json.loads(l) for l in open(path)])
    df = df.dropna(subset=[src_field, tgt_field, "parsed_confidence"])
    v = df["parsed_confidence"].to_numpy(float)
    s = df[src_field].to_numpy(float)
    t = df[tgt_field].to_numpy(float)
    y = df["correct"].to_numpy(float)
    n = len(y)
    point = _stats(v, s, t, y)
    rng = np.random.default_rng(cell_seed(args.seed, args.tag, pair, ds))
    bt = {k: np.empty(args.B) for k in point}
    for b in range(args.B):
        i = rng.integers(0, n, n)
        st = _stats(v[i], s[i], t[i], y[i])
        for k in st:
            bt[k][b] = st[k]
    row = {"model_pair": pair, "dataset": ds, "n": n, **point}
    for k in point:
        row[f"{k}_ci_lo"] = float(np.nanpercentile(bt[k], 2.5))
        row[f"{k}_ci_hi"] = float(np.nanpercentile(bt[k], 97.5))
    print(f"[cell] {pair}/{ds} dg={point['dg']:+.3f} "
          f"dg_auroc={point['dg_auroc']:+.3f}", flush=True)
    return row, bt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("results_context_factorial"))
    ap.add_argument("--src", default="S_A")
    ap.add_argument("--tgt", default="C_G")
    ap.add_argument("--file", default="factorial_a.jsonl")
    ap.add_argument("--src_field", default=None,
                    help="item field of the source score (default tspan_<src>)")
    ap.add_argument("--tgt_field", default=None)
    ap.add_argument("--tag", default="alt_baseline",
                    help="seed key; keeps intervals independent across uses")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--B", type=int, default=10_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out_cells", type=Path,
                    default=Path("results_csv/alt_baseline_shift_cells_5model.csv"))
    ap.add_argument("--out_macro", type=Path,
                    default=Path("results_csv/alt_baseline_shift_macro_5model.csv"))
    args = ap.parse_args()

    src_field = args.src_field or f"tspan_{args.src}"
    tgt_field = args.tgt_field or f"tspan_{args.tgt}"
    jobs = [(args, pair, ds, src_field, tgt_field)
            for pair in MODELS for ds in DATASETS]
    with Pool(args.workers) as pool:
        results = pool.map(_cell, jobs)
    rows = [r for r, _ in results]
    boots = [b for _, b in results]
    cells = pd.DataFrame(rows)
    cells.to_csv(args.out_cells, index=False)
    macro = {"src": src_field, "tgt": tgt_field, "n_cells": len(cells)}
    for k in ["dg", "dg_auroc", "g_src", "g_tgt", "g_src_auroc", "g_tgt_auroc"]:
        macro[k] = float(cells[k].mean())
        macro[f"{k}_abs"] = float(cells[k].abs().mean())
        arr = np.nanmean(np.stack([b[k] for b in boots]), axis=0)
        macro[f"{k}_ci_lo"] = float(np.nanpercentile(arr, 2.5))
        macro[f"{k}_ci_hi"] = float(np.nanpercentile(arr, 97.5))
    for k, gs, gt in [("", "g_src", "g_tgt"), ("_auroc", "g_src_auroc", "g_tgt_auroc")]:
        lo, hi = cells[f"dg{k}_ci_lo"], cells[f"dg{k}_ci_hi"]
        macro[f"ci_excludes_zero{k}"] = int(((lo > 0) | (hi < 0)).sum())
        flip = np.sign(cells[gs]) != np.sign(cells[gt])
        full = flip & (((cells[f"{gs}_ci_lo"] > 0) & (cells[f"{gt}_ci_hi"] < 0))
                       | ((cells[f"{gs}_ci_hi"] < 0) & (cells[f"{gt}_ci_lo"] > 0)))
        macro[f"sign_flips{k}"] = int(flip.sum())
        macro[f"fully_resolved{k}"] = int(full.sum())
    pd.DataFrame([macro]).to_csv(args.out_macro, index=False)
    print(f"[done] {args.out_cells} | {args.out_macro}")


if __name__ == "__main__":
    main()
