"""ECE bin-sweep robustness check (paper Appendix, tab:binsweep).

LEGACY (pre-revision).  Retained for provenance only.  It builds its estimator axis on a composite "bin-free" ECE that averages KDE-ECE, KS-calibration, and smoothed ECE.  The revised paper does not use that composite: it reports the three estimators separately, and its bin sweep is `bin_sweep_aligned.py`, which runs on the paired same-answer records.  No reported number comes from this script.

Strengthens the §results-sens(iii) "estimator axis is null" claim by
showing it is not a 10-bin artifact: across B in {10,20,30,50},
  g_A^(B)  = ECE_B(c_verb) - ECE_B(c_tok; bare)        [B-bin estimator]
  g_C      = ECE_binfree(c_verb) - ECE_binfree(c_tok; bare)  [B-independent]
  est_axis = g_A^(B) - g_C                              [estimator axis @ B]
If est_axis stays ~0 for every B, the estimator axis is robustly null.

Reuses ece.py (expected_calibration_error / kde_ece / ks_calibration /
smoothed_ece) and the fig1_2x2.py loading pattern. No re-inference.

Usage: python bin_sweep.py  ->  results_csv/bin_sweep_ece_robustness.csv
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd

from ece import (
    expected_calibration_error,
    kde_ece,
    ks_calibration,
    smoothed_ece,
)

RESULTS = Path("results")
PAIRS = ["llama3-8b", "mistral-7b-v03", "qwen25-7b"]
VARIANTS = ["base", "rlhf"]
DATASETS = ["triviaqa", "sciq", "truthfulqa", "mmlu"]
BINS = [10, 20, 30, 50]


def _clean(rows, col):
    c, y = [], []
    for r in rows:
        v = r.get(col)
        if v is None:
            continue
        c.append(v)
        y.append(1 if r.get("correct") else 0)
    return np.asarray(c, float), np.asarray(y, float)


def _robust_mean(conf, corr):
    vals = [
        kde_ece(conf, corr, bandwidth=0.05),
        ks_calibration(conf, corr),
        smoothed_ece(conf, corr),
    ]
    vals = [v for v in vals if not np.isnan(v)]
    return float(np.mean(vals)) if vals else float("nan")


def main():
    rows = []
    for pair in PAIRS:
        for var in VARIANTS:
            for ds in DATASETS:
                bf = RESULTS / f"{pair}-{var}" / ds / "bare.jsonl"
                vf = RESULTS / f"{pair}-{var}" / ds / "verbalized_primary.jsonl"
                if not bf.exists() or not vf.exists():
                    continue
                bare = [json.loads(l) for l in bf.open()]
                verb = [json.loads(l) for l in vf.open()]
                vc, vy = _clean(verb, "parsed_confidence")
                tc, ty = _clean(bare, "t1_answer_substring_prob")
                if len(vc) == 0 or len(tc) == 0:
                    continue
                # bin-free gap (B-independent)
                gC = _robust_mean(vc, vy) - _robust_mean(tc, ty)
                for B in BINS:
                    e_verb = expected_calibration_error(vc, vy, num_bins=B)
                    e_tok = expected_calibration_error(tc, ty, num_bins=B)
                    gA = e_verb - e_tok
                    rows.append({
                        "model_pair": pair, "variant": var, "dataset": ds,
                        "num_bins": B,
                        "verb_ece_B": e_verb, "tok_ece_B": e_tok,
                        "g_A_B": gA, "g_C_binfree": gC,
                        "estimator_axis_B": gA - gC,
                        "n_verb": int(len(vc)), "n_tok": int(len(tc)),
                    })
    df = pd.DataFrame(rows)
    out = Path("results_csv/bin_sweep_ece_robustness.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"[done] {len(df)} rows -> {out}")

    # macro: variant x B
    df["vlabel"] = df["variant"].map({"rlhf": "Instruct", "base": "base"})
    print("\n=== macro mean across 12 cells per (variant, B) ===")
    print(f"{'variant':>9s} {'B':>3s} {'g_A':>9s} {'g_C':>9s} "
          f"{'g_A-g_C':>9s}")
    summary = {}
    for vl in ["Instruct", "base"]:
        for B in BINS:
            sub = df[(df.vlabel == vl) & (df.num_bins == B)]
            gA = sub["g_A_B"].mean()
            gC = sub["g_C_binfree"].mean()
            ea = sub["estimator_axis_B"].mean()
            summary[(vl, B)] = (gA, gC, ea)
            print(f"{vl:>9s} {B:>3d} {gA:>+9.4f} {gC:>+9.4f} {ea:>+9.4f}")

    # robustness verdict
    print("\n=== robustness check ===")
    for vl in ["Instruct", "base"]:
        gAs = [summary[(vl, B)][0] for B in BINS]
        eas = [summary[(vl, B)][2] for B in BINS]
        print(f"  {vl}: g_A range over B = "
              f"[{min(gAs):+.4f}, {max(gAs):+.4f}] "
              f"(spread {max(gAs)-min(gAs):.4f}); "
              f"|g_A-g_C| max = {max(abs(e) for e in eas):.4f}")


if __name__ == "__main__":
    main()
