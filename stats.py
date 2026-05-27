"""Bootstrap statistical tests for the v3 protocol sensitivity grid.

The v3 reframe removes v2 decomposition wording such as Delta_drift, Delta_bin,
Delta_int, and Delta_residual, and renames columns to technical observational
quantities in the sensitivity grid.

Bootstrap 1000 resamples per cell, with replacement, to get 95% CIs on:
  - Per-cell gap $g_X = ECE(c_verb) - ECE(c_tok; pi_X)$ for X in {A, B, C, D}.
  - Pairwise differences (descriptive, not causal shares):
      g_A_minus_g_B  =  g_A - g_B     (protocol axis: prefix matching)
      g_A_minus_g_C  =  g_A - g_C     (protocol axis: ECE estimator)
      g_A_minus_g_D  =  g_A - g_D     (both axes simultaneously)
      interaction_AB =  g_A - g_B - g_C + g_D   (second-order; descriptive)
  - g_D itself (both protocol axes applied).

Each (model_pair, variant, dataset) cell gets its own bootstrap. Optionally, the
script also reports a macro bootstrap over the mean of RLHF cells.

Output:
  results_csv/bootstrap_ci.csv     -- per-cell 95% CI (v3 schema)
  results_csv/bootstrap_decomp.csv -- pairwise diff 95% CI (per-cell + macro mean)

Usage:
  python stats.py                              # all cells, B=1000
  python stats.py --B 2000 --variants rlhf     # RLHF only, B=2000
  python stats.py --seed 42                    # reproducibility
"""

from __future__ import annotations

import argparse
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


# ---------------------------------------------------------------------------
# Per-resample ECE: compute gap = verb_ECE - token_ECE directly
# ---------------------------------------------------------------------------

def _robust_mean(c: np.ndarray, y: np.ndarray) -> float:
    kde = kde_ece(c, y, bandwidth=0.05)
    ks = ks_calibration(c, y)
    sm = smoothed_ece(c, y)
    vals = [v for v in (kde, ks, sm) if not np.isnan(v)]
    return float(np.mean(vals)) if vals else float("nan")


def _gap_10bin(c_tok: np.ndarray, c_vb: np.ndarray,
               y_tok: np.ndarray, y_vb: np.ndarray) -> float:
    if len(c_tok) == 0 or len(c_vb) == 0:
        return float("nan")
    e_tok = expected_calibration_error(c_tok, y_tok, num_bins=10)
    e_vb = expected_calibration_error(c_vb, y_vb, num_bins=10)
    return e_vb - e_tok


def _gap_robust(c_tok: np.ndarray, c_vb: np.ndarray,
                y_tok: np.ndarray, y_vb: np.ndarray) -> float:
    if len(c_tok) == 0 or len(c_vb) == 0:
        return float("nan")
    return _robust_mean(c_vb, y_vb) - _robust_mean(c_tok, y_tok)


# ---------------------------------------------------------------------------
# Loading + cleaning per-cell arrays
# ---------------------------------------------------------------------------

def load_records(path: Path) -> pd.DataFrame:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return pd.DataFrame(rows)


def _clean_arr(df: pd.DataFrame, col: str) -> tuple[np.ndarray, np.ndarray]:
    if col not in df.columns:
        return np.array([]), np.array([])
    sub = df.dropna(subset=[col])
    if len(sub) == 0:
        return np.array([]), np.array([])
    c = sub[col].to_numpy(dtype=np.float64)
    y = sub["correct"].astype(int).to_numpy()
    return c, y


def cell_arrays(bare_df: pd.DataFrame, verb_df: pd.DataFrame) -> dict:
    """Return dict of {role: (conf, correct)} for the 4 cells."""
    bare_tok = _clean_arr(bare_df, "t1_answer_substring_prob")
    verb_tok = _clean_arr(verb_df, "t1_answer_substring_prob")
    verb_vb = _clean_arr(verb_df, "parsed_confidence")
    return {"bare_tok": bare_tok, "verb_tok": verb_tok, "verb_vb": verb_vb}


# ---------------------------------------------------------------------------
# Bootstrap
# ---------------------------------------------------------------------------

def _resample_idx(n: int, rng: np.random.Generator) -> np.ndarray:
    return rng.integers(0, n, size=n)


def bootstrap_cell(arrs: dict, B: int = 1000,
                   seed: int = 0) -> dict:
    """Bootstrap one cell (single model_pair/variant/dataset).

    Each resample: independently resample bare_tok, verb_tok, verb_vb arrays
    with replacement (per-array size preserved). Compute A/B/C/D gaps and
    decomposition. Return mean + 95% CI for each.
    """
    rng = np.random.default_rng(seed)
    bc, by = arrs["bare_tok"]
    vc_tok, vy_tok = arrs["verb_tok"]
    vc_vb, vy_vb = arrs["verb_vb"]

    if len(bc) == 0 or len(vc_tok) == 0 or len(vc_vb) == 0:
        return {}

    keys = ["A_gap", "B_gap", "C_gap", "D_gap",
            "g_A_minus_g_B", "g_A_minus_g_C", "interaction_AB", "g_D_value"]
    samples = {k: np.empty(B, dtype=np.float64) for k in keys}

    for b in range(B):
        i_b = _resample_idx(len(bc), rng)
        i_t = _resample_idx(len(vc_tok), rng)
        i_v = _resample_idx(len(vc_vb), rng)

        bc_r, by_r = bc[i_b], by[i_b]
        vct_r, vyt_r = vc_tok[i_t], vy_tok[i_t]
        vcv_r, vyv_r = vc_vb[i_v], vy_vb[i_v]

        A = _gap_10bin(bc_r, vcv_r, by_r, vyv_r)
        B_ = _gap_10bin(vct_r, vcv_r, vyt_r, vyv_r)
        C = _gap_robust(bc_r, vcv_r, by_r, vyv_r)
        D = _gap_robust(vct_r, vcv_r, vyt_r, vyv_r)

        samples["A_gap"][b] = A
        samples["B_gap"][b] = B_
        samples["C_gap"][b] = C
        samples["D_gap"][b] = D
        samples["g_A_minus_g_B"][b] = A - B_
        samples["g_A_minus_g_C"][b] = A - C
        samples["interaction_AB"][b] = A - B_ - C + D
        samples["g_D_value"][b] = D

    out = {}
    for k, arr in samples.items():
        mean = float(np.mean(arr))
        ci_lo, ci_hi = (float(x) for x in np.percentile(arr, [2.5, 97.5]))
        out[f"{k}_mean"] = mean
        out[f"{k}_ci_lo"] = ci_lo
        out[f"{k}_ci_hi"] = ci_hi
        out[f"{k}_signif"] = bool((ci_lo > 0) or (ci_hi < 0))  # 95% CI sign consistency
    return out


# ---------------------------------------------------------------------------
# Macro bootstrap: CI for the mean across cells
# ---------------------------------------------------------------------------

def bootstrap_macro(per_cell_samples: list[dict[str, np.ndarray]],
                    B: int = 1000, seed: int = 0) -> dict:
    """Two-stage: resample cells with replacement, then average per-cell means.

    But here cells are *fixed* (not resampled across cells, since N_cells small).
    Instead use Monte Carlo over per-cell resamples: pick a random resample
    index in each cell, take mean across cells, repeat B times.

    Expects each cell's raw B resamples (length B per metric). Returns macro CI.
    """
    if not per_cell_samples:
        return {}
    rng = np.random.default_rng(seed)
    keys = list(per_cell_samples[0].keys())
    out = {}
    n_cells = len(per_cell_samples)
    B0 = len(per_cell_samples[0][keys[0]])
    macro = {k: np.empty(B0, dtype=np.float64) for k in keys}
    for b in range(B0):
        for k in keys:
            macro[k][b] = float(np.mean([cs[k][b] for cs in per_cell_samples]))
    for k, arr in macro.items():
        mean = float(np.mean(arr))
        ci_lo, ci_hi = (float(x) for x in np.percentile(arr, [2.5, 97.5]))
        out[f"{k}_mean"] = mean
        out[f"{k}_ci_lo"] = ci_lo
        out[f"{k}_ci_hi"] = ci_hi
        out[f"{k}_signif"] = bool((ci_lo > 0) or (ci_hi < 0))
    return out


def bootstrap_cell_with_raw(arrs: dict, B: int, seed: int) -> tuple[dict, dict]:
    """Variant of bootstrap_cell that also returns raw resample arrays
    (for macro bootstrap aggregation across cells)."""
    rng = np.random.default_rng(seed)
    bc, by = arrs["bare_tok"]
    vc_tok, vy_tok = arrs["verb_tok"]
    vc_vb, vy_vb = arrs["verb_vb"]
    if len(bc) == 0 or len(vc_tok) == 0 or len(vc_vb) == 0:
        return {}, {}
    keys = ["A_gap", "B_gap", "C_gap", "D_gap",
            "g_A_minus_g_B", "g_A_minus_g_C", "interaction_AB", "g_D_value"]
    samples = {k: np.empty(B, dtype=np.float64) for k in keys}
    for b in range(B):
        i_b = _resample_idx(len(bc), rng)
        i_t = _resample_idx(len(vc_tok), rng)
        i_v = _resample_idx(len(vc_vb), rng)
        bc_r, by_r = bc[i_b], by[i_b]
        vct_r, vyt_r = vc_tok[i_t], vy_tok[i_t]
        vcv_r, vyv_r = vc_vb[i_v], vy_vb[i_v]
        A = _gap_10bin(bc_r, vcv_r, by_r, vyv_r)
        Bv = _gap_10bin(vct_r, vcv_r, vyt_r, vyv_r)
        C = _gap_robust(bc_r, vcv_r, by_r, vyv_r)
        D = _gap_robust(vct_r, vcv_r, vyt_r, vyv_r)
        samples["A_gap"][b] = A
        samples["B_gap"][b] = Bv
        samples["C_gap"][b] = C
        samples["D_gap"][b] = D
        samples["g_A_minus_g_B"][b] = A - Bv
        samples["g_A_minus_g_C"][b] = A - C
        samples["interaction_AB"][b] = A - Bv - C + D
        samples["g_D_value"][b] = D
    summary = {}
    for k, arr in samples.items():
        mean = float(np.mean(arr))
        ci_lo, ci_hi = (float(x) for x in np.percentile(arr, [2.5, 97.5]))
        summary[f"{k}_mean"] = mean
        summary[f"{k}_ci_lo"] = ci_lo
        summary[f"{k}_ci_hi"] = ci_hi
        summary[f"{k}_signif"] = bool((ci_lo > 0) or (ci_hi < 0))
    return summary, samples


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_tag(tag: str) -> tuple[str, str]:
    pair, variant = tag.rsplit("-", 1)
    return pair, variant


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_root", type=str, default="results")
    ap.add_argument("--out_ci", type=str, default="results_csv/bootstrap_ci.csv")
    ap.add_argument("--out_decomp", type=str, default="results_csv/bootstrap_decomp.csv")
    ap.add_argument("--B", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model_pairs", nargs="*", default=None)
    ap.add_argument("--variants", nargs="*", default=None)
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--verb_mode", type=str, default="verbalized_primary")
    args = ap.parse_args()

    root = Path(args.results_root)
    rows = []
    macro_groups: dict[str, list[dict]] = {"all": [], "rlhf": [], "base": []}

    for tag_dir in sorted(root.iterdir()):
        if not tag_dir.is_dir() or tag_dir.name in {"drift_samples", "drift_samples_main"}:
            continue
        try:
            pair, variant = parse_tag(tag_dir.name)
        except ValueError:
            continue
        if args.model_pairs and pair not in args.model_pairs:
            continue
        if args.variants and variant not in args.variants:
            continue
        for ds_dir in sorted(tag_dir.iterdir()):
            if not ds_dir.is_dir():
                continue
            ds = ds_dir.name
            if args.datasets and ds not in args.datasets:
                continue
            bare_p = ds_dir / "bare.jsonl"
            verb_p = ds_dir / f"{args.verb_mode}.jsonl"
            if not bare_p.exists() or not verb_p.exists():
                continue
            bare_df = load_records(bare_p)
            verb_df = load_records(verb_p)
            if bare_df.empty or verb_df.empty:
                continue
            arrs = cell_arrays(bare_df, verb_df)
            summary, raw = bootstrap_cell_with_raw(arrs, B=args.B, seed=args.seed)
            if not summary:
                continue
            rows.append({"model_pair": pair, "variant": variant, "dataset": ds,
                         **summary})
            macro_groups["all"].append(raw)
            macro_groups[variant].append(raw)
            print(f"[done] {pair}-{variant}/{ds}  "
                  f"g_A-g_B={summary['g_A_minus_g_B_mean']:+.3f} "
                  f"[{summary['g_A_minus_g_B_ci_lo']:+.3f},{summary['g_A_minus_g_B_ci_hi']:+.3f}] "
                  f"sig={summary['g_A_minus_g_B_signif']}")

    if not rows:
        print("[warn] no cells processed")
        return

    df = pd.DataFrame(rows)
    out_ci = Path(args.out_ci)
    out_ci.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_ci, index=False)
    print(f"\n[done] {len(df)} cells → {out_ci}")

    # macro bootstrap (CI for the mean across cells)
    decomp_rows = []
    for grp_name, grp in macro_groups.items():
        if not grp:
            continue
        macro = bootstrap_macro(grp, B=args.B, seed=args.seed + 1)
        decomp_rows.append({"group": grp_name, "n_cells": len(grp), **macro})
        print(f"\n=== Macro bootstrap [{grp_name}, n_cells={len(grp)}] ===")
        for key in ["A_gap", "B_gap", "C_gap", "D_gap",
                    "g_A_minus_g_B", "g_A_minus_g_C", "interaction_AB", "g_D_value"]:
            sig = "*" if macro[f"{key}_signif"] else " "
            print(f"  {sig} {key:20s} {macro[f'{key}_mean']:+.4f} "
                  f"[{macro[f'{key}_ci_lo']:+.4f}, {macro[f'{key}_ci_hi']:+.4f}]")

    if decomp_rows:
        decomp_df = pd.DataFrame(decomp_rows)
        out_decomp = Path(args.out_decomp)
        decomp_df.to_csv(out_decomp, index=False)
        print(f"\n[done] {len(decomp_df)} macro rows → {out_decomp}")


if __name__ == "__main__":
    main()
