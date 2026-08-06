"""Task A (paper_v4) — multi-metric robustness, fully offline.

LEGACY (pre-revision).  Retained for provenance only.  It reports a composite "bin-free" ECE that averages KDE-ECE, KS-calibration, and smoothed ECE into one scalar.  The revised paper does not use that composite: it reports the three estimators separately.  No reported number comes from this script.


Question addressed: is the protocol sensitivity ECE-specific?

For every (model_pair, variant, dataset) cell we recompute the
verbalized-vs-token *gap* under four additional scoring rules besides
10-bin ECE, on the SAME protocol cells as fig1_2x2.py:

  signal_verb = verbalized parsed_confidence            (verb_df)
  signal_tokA = bare   t1_answer_substring_prob          (Cell A, bare prefix)
  signal_tokB = verb   t1_answer_substring_prob          (Cell B, verbalized prefix)

  g^M_A = M(verb) - M(tokA)       g^M_B = M(verb) - M(tokB)
  prefix shift (per metric)  = g^M_A - g^M_B

Metrics M (lower = better calibrated/error, except AUROC where higher =
better ranking): Brier, clipped NLL, ECE-10bin, plus AUROC and AURC as
ranking/abstention utilities. The estimator axis (10-bin vs bin-free)
only exists for ECE; for proper scores it is N/A by construction.

All inputs are stored per-example in the jsonl files: NO GPU, NO model
reload. The generated-vs-gold scored-answer check is metric-agnostic
by construction (it changes which answer is scored for every metric)
and its ECE instance is reported in app:generated-gold; we do not recompute
the teacher-forced gold token probability here (that alone needs a GPU pass).

Usage: python metric_robustness.py [--results_root results]
       [--out_csv results_csv/metric_robustness.csv]
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from analyze import load_records, parse_cell_path
from ece import expected_calibration_error

EPS = 1e-6
DATASETS = ["triviaqa", "sciq", "truthfulqa", "mmlu"]


def _clean(df: pd.DataFrame, col: str):
    sub = df.dropna(subset=[col])
    if len(sub) == 0:
        return np.array([]), np.array([])
    c = sub[col].to_numpy(dtype=np.float64)
    y = sub["correct"].astype(int).to_numpy()
    return c, y


def brier(c, y):
    return float(np.mean((c - y) ** 2)) if len(c) else float("nan")


def nll(c, y):
    if not len(c):
        return float("nan")
    cc = np.clip(c, EPS, 1 - EPS)
    return float(-np.mean(y * np.log(cc) + (1 - y) * np.log(1 - cc)))


def auroc(c, y):
    if len(c) == 0 or len(set(y.tolist())) < 2:
        return float("nan")
    return float(roc_auc_score(y, c))


def aurc(c, y):
    """Area under the risk-coverage curve (selective risk).

    Sort by confidence descending; at coverage k/n the selective risk is
    the error rate among the k most-confident examples. AURC = mean risk
    over all coverage levels. Lower = the confidence signal is a better
    abstention rule.
    """
    if not len(c):
        return float("nan")
    order = np.argsort(-c)
    err = (1 - y[order]).astype(np.float64)
    risks = np.cumsum(err) / np.arange(1, len(err) + 1)
    return float(np.mean(risks))


METRICS = {"brier": brier, "nll": nll, "auroc": auroc, "aurc": aurc}


def cell_multimetric(bare_df: pd.DataFrame, verb_df: pd.DataFrame) -> dict:
    cv, yv = _clean(verb_df, "parsed_confidence")        # verbalized signal
    ca, ya = _clean(bare_df, "t1_answer_substring_prob")  # Cell A token
    cb, yb = _clean(verb_df, "t1_answer_substring_prob")  # Cell B token
    out = {"n_verb": len(cv), "n_tokA": len(ca), "n_tokB": len(cb)}
    # 10-bin ECE for reference (matches fig1_2x2 g_A / g_B exactly)
    e_v = expected_calibration_error(cv, yv, num_bins=10) if len(cv) else float("nan")
    e_a = expected_calibration_error(ca, ya, num_bins=10) if len(ca) else float("nan")
    e_b = expected_calibration_error(cb, yb, num_bins=10) if len(cb) else float("nan")
    out["ece_gA"] = e_v - e_a
    out["ece_gB"] = e_v - e_b
    out["ece_prefix_shift"] = out["ece_gA"] - out["ece_gB"]
    for name, fn in METRICS.items():
        mv, ma, mb = fn(cv, yv), fn(ca, ya), fn(cb, yb)
        out[f"{name}_verb"] = mv
        out[f"{name}_tokA"] = ma
        out[f"{name}_tokB"] = mb
        out[f"{name}_gA"] = mv - ma
        out[f"{name}_gB"] = mv - mb
        out[f"{name}_prefix_shift"] = (mv - ma) - (mv - mb)  # = mb - ma
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_root", default="results")
    ap.add_argument("--out_csv", default="results_csv/metric_robustness.csv")
    args = ap.parse_args()
    root = Path(args.results_root)

    rows = []
    for tag_dir in sorted(root.glob("*-*")):
        if not tag_dir.is_dir():
            continue
        for ds in DATASETS:
            bare_p = tag_dir / ds / "bare.jsonl"
            verb_p = tag_dir / ds / "verbalized_primary.jsonl"
            if not (bare_p.exists() and verb_p.exists()):
                continue
            meta = parse_cell_path(bare_p)
            bare_df = load_records(bare_p)
            verb_df = load_records(verb_p)
            r = {"model_pair": meta["model_pair"], "variant": meta["variant"],
                 "dataset": ds}
            r.update(cell_multimetric(bare_df, verb_df))
            rows.append(r)
            print(f"[done] {meta['model_pair']}-{meta['variant']}/{ds}: "
                  f"brier_pref={r['brier_prefix_shift']:+.3f} "
                  f"auroc_pref={r['auroc_prefix_shift']:+.3f} "
                  f"ece_pref={r['ece_prefix_shift']:+.3f}")

    df = pd.DataFrame(rows)
    out = Path(args.out_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"\n[done] {len(df)} cells -> {out}")

    # Instruct-focused macro summary: is the prefix shift visible in every
    # metric, and how does its magnitude compare to ECE?
    ins = df[df.variant == "rlhf"]
    print(f"\n=== Instruct (n={len(ins)}) macro |prefix shift| by metric ===")
    for name in ["ece", "brier", "nll", "auroc", "aurc"]:
        col = f"{name}_prefix_shift"
        v = ins[col].to_numpy(dtype=np.float64)
        v = v[~np.isnan(v)]
        flips = int(np.sum(np.sign(ins[f"{name}_gA"]) != np.sign(ins[f"{name}_gB"])))
        print(f"  {name:6s}: mean|shift|={np.mean(np.abs(v)):+.4f}  "
              f"macro={np.mean(v):+.4f}  signflip(gA vs gB)={flips}/{len(ins)}")


if __name__ == "__main__":
    main()
