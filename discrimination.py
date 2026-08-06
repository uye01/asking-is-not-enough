"""Item-level discrimination (AUROC) analysis alongside calibration (ECE).

Motivation: a summary calibration statistic can be
favourable for a signal that ranks items poorly. We therefore report
*discrimination* -- AUROC for correctness prediction -- beside *reliability*
(ECE) on exactly the same protocol cells used by fig1_2x2.py and
metric_robustness.py:

  signal_verb = verbalized parsed_confidence               (verbalized_primary)
  signal_tokA = bare  t1_answer_substring_prob             (Cell A, bare query)
  signal_tokB = verb  t1_answer_substring_prob             (Cell B, verb. prefix)

  g^M_A = M(verb) - M(tokA)     g^M_B = M(verb) - M(tokB)
  prefix shift = g^M_A - g^M_B

Differences from metric_robustness.py (which this script does NOT modify,
because its output is already published as app:multimetric):

  1. Items are matched by `qid` across bare.jsonl and verbalized_primary.jsonl
     (inner join), so the comparison is genuinely item-level. Pass --no_match
     to reproduce the legacy independent-dropna behaviour for verification.
  2. A single paired resample index is shared by all three signals within a
     cell, so gaps get a paired bootstrap CI rather than one built from three
     independent resamples.
  3. Macro CIs across cells reuse stats.bootstrap_macro unchanged, so they are
     methodologically identical to the macro intervals already reported in
     tab:pair.

CAVEAT (also stated in the paper's method and limitations): qid matching
aligns *items*, not *labels*. `correct` is the correctness of the answer the
model generated under that prompt, so y_bare != y_verb whenever the answer
changes with the context. g^M_B is therefore fully paired (same items, same
labels, same answer string) while g^M_A is item-paired but label-crossed --
structurally the same situation as the existing ECE g_A. The columns
acc_bare / acc_verb / label_agree_rate are emitted so this is auditable.

All inputs are stored per-example in the jsonl files: NO GPU, NO model reload.

Usage:
  # main 7-8B grid -- the --model_pairs filter is REQUIRED, see note below
  python discrimination.py --results_root results \
      --model_pairs llama3-8b mistral-7b-v03 qwen25-7b

  # same-family larger robustness checks
  python discrimination.py --results_root results_14b \
      --out_cells results_csv/discrimination_cells_14b.csv \
      --out_macro results_csv/discrimination_macro_14b.csv

  # port-fidelity check against results_csv/metric_robustness.csv
  python discrimination.py --results_root results --no_match \
      --model_pairs llama3-8b mistral-7b-v03 qwen25-7b \
      --out_cells results_csv/discrimination_cells_nomatch.csv

NOTE: `results/` now also contains a qwen25-14b-rlhf tag directory. Without
--model_pairs the main grid silently becomes 28 cells / n=16 Instruct, which
would not match the published 24-cell tables. Always pass the filter.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from analyze import load_records, parse_cell_path
from ece import expected_calibration_error
from metric_robustness import aurc
from stats import _resample_idx, bootstrap_macro

DATASETS = ["triviaqa", "sciq", "truthfulqa", "mmlu"]

VERB_COL = "parsed_confidence"
TOK_COL = "t1_answer_substring_prob"

# Guard so that an exact tie is not counted as a sign flip by np.sign(0) == 0.
TIE_EPS = 1e-12

# Max redraws when a bootstrap resample happens to be single-class (AUROC
# undefined). Only ever triggered by the very low-accuracy base cells.
MAX_REDRAW = 50

# Quantities that get a bootstrap CI (per cell and macro).
BOOT_KEYS = [
    "auroc_verb", "auroc_tokA", "auroc_tokB",
    "auroc_gA", "auroc_gB", "auroc_prefix_shift",
    "ece_verb", "ece_tokA", "ece_tokB",
    "ece_gA", "ece_gB", "ece_prefix_shift",
    "aurc_verb", "aurc_tokA", "aurc_tokB",
    "aurc_gA", "aurc_gB", "aurc_prefix_shift",
]


# ---------------------------------------------------------------------------
# Rank helpers (vectorised; sklearn is far too slow inside a B=1000 loop)
# ---------------------------------------------------------------------------

def _avg_ranks(x: np.ndarray) -> np.ndarray:
    """Average ranks (1-based), ties resolved by their mean rank."""
    n = len(x)
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    starts = np.flatnonzero(np.r_[True, xs[1:] != xs[:-1]])
    ends = np.r_[starts[1:], n]
    avg = 0.5 * (starts + ends - 1) + 1.0
    ranks_sorted = np.repeat(avg, ends - starts)
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = ranks_sorted
    return ranks


def _fast_auroc(c: np.ndarray, y: np.ndarray) -> float:
    """Mann-Whitney form of AUROC. Equals sklearn.roc_auc_score exactly."""
    n = len(c)
    if n == 0:
        return float("nan")
    n_pos = int(y.sum())
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    r = _avg_ranks(c)
    return float((r[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3:
        return float("nan")
    ra, rb = _avg_ranks(a), _avg_ranks(b)
    sa, sb = ra.std(), rb.std()
    if sa == 0 or sb == 0:
        return float("nan")
    return float(np.mean((ra - ra.mean()) * (rb - rb.mean())) / (sa * sb))


def _ece(c: np.ndarray, y: np.ndarray) -> float:
    if len(c) == 0:
        return float("nan")
    return float(expected_calibration_error(c, y, num_bins=10))


# ---------------------------------------------------------------------------
# Per-cell array construction
# ---------------------------------------------------------------------------

def _paired_arrays(bare_df: pd.DataFrame, verb_df: pd.DataFrame) -> dict:
    """Inner-join bare and verbalized records on qid.

    Returns aligned arrays of equal length n, so a single resample index can
    be shared across all three signals.
    """
    b = bare_df[["qid", TOK_COL, "correct"]].dropna(subset=[TOK_COL])
    v = verb_df[["qid", VERB_COL, TOK_COL, "correct"]].dropna(
        subset=[VERB_COL, TOK_COL]
    )
    b = b.rename(columns={TOK_COL: "c_tokA", "correct": "y_bare"})
    v = v.rename(
        columns={VERB_COL: "c_verb", TOK_COL: "c_tokB", "correct": "y_verb"}
    )
    m = b.merge(v, on="qid", how="inner")
    out = {
        "c_verb": m["c_verb"].to_numpy(dtype=np.float64),
        "c_tokA": m["c_tokA"].to_numpy(dtype=np.float64),
        "c_tokB": m["c_tokB"].to_numpy(dtype=np.float64),
        "y_bare": m["y_bare"].astype(int).to_numpy(),
        "y_verb": m["y_verb"].astype(int).to_numpy(),
        "matched": True,
        "n_matched": len(m),
        "n_bare_raw": len(bare_df),
        "n_verb_raw": len(verb_df),
        "n_verb_parsed": int(verb_df[VERB_COL].notna().sum()),
    }
    out["parse_rate"] = (
        out["n_verb_parsed"] / out["n_verb_raw"] if out["n_verb_raw"] else float("nan")
    )
    return out


def _unmatched_arrays(bare_df: pd.DataFrame, verb_df: pd.DataFrame) -> dict:
    """Legacy behaviour of metric_robustness._clean: independent dropna.

    Arrays have different lengths, so no paired bootstrap is possible; this
    mode exists only to verify that the point estimates agree with the
    already-published metric_robustness.csv.
    """
    def clean(df, col):
        sub = df.dropna(subset=[col])
        return (
            sub[col].to_numpy(dtype=np.float64),
            sub["correct"].astype(int).to_numpy(),
        )

    cv, yv = clean(verb_df, VERB_COL)
    ca, ya = clean(bare_df, TOK_COL)
    cb, yb = clean(verb_df, TOK_COL)
    return {
        "c_verb": cv, "y_verb_for_verb": yv,
        "c_tokA": ca, "y_bare": ya,
        "c_tokB": cb, "y_tokB": yb,
        "matched": False,
        "n_verb": len(cv), "n_tokA": len(ca), "n_tokB": len(cb),
    }


# ---------------------------------------------------------------------------
# Point estimates
# ---------------------------------------------------------------------------

def _metrics_from(c_verb, y_verb, c_tokA, y_bare, c_tokB, y_tokB) -> dict:
    out = {}
    out["auroc_verb"] = _fast_auroc(c_verb, y_verb)
    out["auroc_tokA"] = _fast_auroc(c_tokA, y_bare)
    out["auroc_tokB"] = _fast_auroc(c_tokB, y_tokB)
    out["ece_verb"] = _ece(c_verb, y_verb)
    out["ece_tokA"] = _ece(c_tokA, y_bare)
    out["ece_tokB"] = _ece(c_tokB, y_tokB)
    out["aurc_verb"] = aurc(c_verb, y_verb)
    out["aurc_tokA"] = aurc(c_tokA, y_bare)
    out["aurc_tokB"] = aurc(c_tokB, y_tokB)
    for m in ("auroc", "ece", "aurc"):
        out[f"{m}_gA"] = out[f"{m}_verb"] - out[f"{m}_tokA"]
        out[f"{m}_gB"] = out[f"{m}_verb"] - out[f"{m}_tokB"]
        out[f"{m}_prefix_shift"] = out[f"{m}_gA"] - out[f"{m}_gB"]
    return out


def cell_point(arrs: dict) -> dict:
    if arrs["matched"]:
        out = _metrics_from(
            arrs["c_verb"], arrs["y_verb"],
            arrs["c_tokA"], arrs["y_bare"],
            arrs["c_tokB"], arrs["y_verb"],
        )
        n = arrs["n_matched"]
        out.update({
            "n_matched": n,
            "n_bare_raw": arrs["n_bare_raw"],
            "n_verb_raw": arrs["n_verb_raw"],
            "n_verb_parsed": arrs["n_verb_parsed"],
            "parse_rate": arrs["parse_rate"],
            "acc_bare": float(arrs["y_bare"].mean()) if n else float("nan"),
            "acc_verb": float(arrs["y_verb"].mean()) if n else float("nan"),
            "label_agree_rate": (
                float((arrs["y_bare"] == arrs["y_verb"]).mean()) if n else float("nan")
            ),
            "spearman_verb_tokA": _spearman(arrs["c_verb"], arrs["c_tokA"]),
            "spearman_verb_tokB": _spearman(arrs["c_verb"], arrs["c_tokB"]),
        })
        # One-off agreement check against the reference implementation.
        for c, y, key in (
            (arrs["c_verb"], arrs["y_verb"], "auroc_verb"),
            (arrs["c_tokA"], arrs["y_bare"], "auroc_tokA"),
            (arrs["c_tokB"], arrs["y_verb"], "auroc_tokB"),
        ):
            if len(c) and len(set(y.tolist())) == 2:
                assert abs(out[key] - float(roc_auc_score(y, c))) < 1e-9, key
        return out

    out = _metrics_from(
        arrs["c_verb"], arrs["y_verb_for_verb"],
        arrs["c_tokA"], arrs["y_bare"],
        arrs["c_tokB"], arrs["y_tokB"],
    )
    out.update({
        "n_verb": arrs["n_verb"],
        "n_tokA": arrs["n_tokA"],
        "n_tokB": arrs["n_tokB"],
    })
    return out


# ---------------------------------------------------------------------------
# Paired bootstrap
# ---------------------------------------------------------------------------

def bootstrap_cell(arrs: dict, B: int = 1000, seed: int = 0) -> tuple[dict, dict]:
    """One resample index per iteration, shared by all three signals.

    Returns (summary, raw_samples); raw_samples feeds stats.bootstrap_macro
    unchanged.
    """
    if not arrs["matched"]:
        return {}, {}
    n = arrs["n_matched"]
    if n == 0:
        return {}, {}
    rng = np.random.default_rng(seed)
    cv, ca, cb = arrs["c_verb"], arrs["c_tokA"], arrs["c_tokB"]
    yv, yb = arrs["y_verb"], arrs["y_bare"]

    samples = {k: np.empty(B, dtype=np.float64) for k in BOOT_KEYS}
    for i in range(B):
        # AUROC is undefined for a single-class resample, which does occur in
        # the low-accuracy base cells. Redraw rather than propagate NaN.
        idx = _resample_idx(n, rng)
        for _ in range(MAX_REDRAW):
            if 0 < yv[idx].sum() < n and 0 < yb[idx].sum() < n:
                break
            idx = _resample_idx(n, rng)
        m = _metrics_from(cv[idx], yv[idx], ca[idx], yb[idx], cb[idx], yv[idx])
        for k in BOOT_KEYS:
            samples[k][i] = m[k]

    summary = {}
    for k, arr in samples.items():
        good = arr[~np.isnan(arr)]
        if len(good) == 0:
            continue
        lo, hi = (float(x) for x in np.percentile(good, [2.5, 97.5]))
        summary[f"{k}_mean"] = float(np.mean(good))
        summary[f"{k}_ci_lo"] = lo
        summary[f"{k}_ci_hi"] = hi
        summary[f"{k}_signif"] = bool((lo > 0) or (hi < 0))
    return summary, samples


# ---------------------------------------------------------------------------
# Sign flips
# ---------------------------------------------------------------------------

def _sign(x: float) -> float:
    """np.sign with a tie guard, so an exact zero is not read as a flip."""
    if np.isnan(x):
        return np.nan
    return 0.0 if abs(x) < TIE_EPS else np.sign(x)


def _flip_counts(sub: pd.DataFrame) -> dict:
    """Verbalized-advantage sign flips between configurations A and B.

    Advantage is a^ECE_X = -g^ECE_X and a^AUROC_X = +g^AUROC_X (positive means
    verbalized wins under both metrics). Since sign(-u) != sign(-v) iff
    sign(u) != sign(v), this is numerically identical to comparing sign(g_A)
    against sign(g_B), i.e. the same expression used by metric_robustness.py,
    so the counts stay comparable with tab:multimetric.
    """
    out = {}
    for m in ("auroc", "ece", "aurc"):
        ga = sub[f"{m}_gA"].to_numpy(dtype=np.float64)
        gb = sub[f"{m}_gB"].to_numpy(dtype=np.float64)
        ok = ~(np.isnan(ga) | np.isnan(gb))
        flips = sum(
            1 for a, b in zip(ga[ok], gb[ok]) if _sign(a) != _sign(b)
        )
        out[f"signflip_{m}"] = int(flips)
    # "verbalized wins": lower ECE (g<0) or higher AUROC (g>0)
    out["n_verb_wins_auroc_A"] = int((sub["auroc_gA"] > 0).sum())
    out["n_verb_wins_auroc_B"] = int((sub["auroc_gB"] > 0).sum())
    out["n_verb_wins_ece_A"] = int((sub["ece_gA"] < 0).sum())
    # AURC is a selective-risk score: lower is better, so verbalized wins at g<0.
    out["n_verb_wins_aurc_A"] = int((sub["aurc_gA"] < 0).sum())
    out["n_verb_wins_aurc_B"] = int((sub["aurc_gB"] < 0).sum())
    out["n_tokB_below_chance"] = int((sub["auroc_tokB"] < 0.5).sum())
    out["n_ece_tokB_below_verb"] = int((sub["ece_tokB"] < sub["ece_verb"]).sum())
    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_root", default="results")
    ap.add_argument("--model_pairs", nargs="*", default=None,
                    help="restrict to these model_pair names (strongly "
                         "recommended for --results_root results)")
    ap.add_argument("--variants", nargs="*", default=None)
    ap.add_argument("--datasets", nargs="*", default=DATASETS)
    ap.add_argument("--verb_mode", default="verbalized_primary")
    ap.add_argument("--B", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no_match", action="store_true",
                    help="legacy independent-dropna mode; point estimates only")
    ap.add_argument("--out_cells", default="results_csv/discrimination_cells.csv")
    ap.add_argument("--out_macro", default="results_csv/discrimination_macro.csv")
    args = ap.parse_args()

    root = Path(args.results_root)
    rows, raw_by_group = [], {}

    for tag_dir in sorted(root.glob("*-*")):
        if not tag_dir.is_dir():
            continue
        for ds in args.datasets:
            bare_p = tag_dir / ds / "bare.jsonl"
            verb_p = tag_dir / ds / f"{args.verb_mode}.jsonl"
            if not (bare_p.exists() and verb_p.exists()):
                continue
            meta = parse_cell_path(bare_p)
            pair, variant = meta["model_pair"], meta["variant"]
            if args.model_pairs and pair not in args.model_pairs:
                continue
            if args.variants and variant not in args.variants:
                continue

            bare_df = load_records(bare_p)
            verb_df = load_records(verb_p)
            arrs = (
                _unmatched_arrays(bare_df, verb_df) if args.no_match
                else _paired_arrays(bare_df, verb_df)
            )
            r = {"model_pair": pair, "variant": variant, "dataset": ds,
                 "matched": not args.no_match}
            r.update(cell_point(arrs))

            if not args.no_match:
                summary, raw = bootstrap_cell(arrs, B=args.B, seed=args.seed)
                r.update(summary)
                if raw:
                    for g in ("all", variant):
                        raw_by_group.setdefault(g, []).append(raw)
            rows.append(r)
            print(f"[done] {pair}-{variant}/{ds}: "
                  f"auroc_verb={r['auroc_verb']:.3f} "
                  f"auroc_tokA={r['auroc_tokA']:.3f} "
                  f"auroc_tokB={r['auroc_tokB']:.3f} "
                  f"auroc_gA={r['auroc_gA']:+.3f} "
                  f"ece_gA={r['ece_gA']:+.3f}")

    df = pd.DataFrame(rows)
    out_cells = Path(args.out_cells)
    out_cells.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_cells, index=False)
    print(f"\n[done] {len(df)} cells -> {out_cells}")

    if args.no_match:
        print("[info] --no_match: point estimates only, no macro CSV written.")
        return

    macro_rows = []
    for group, raws in raw_by_group.items():
        sub = df if group == "all" else df[df.variant == group]
        row = {"group": group, "n_cells": len(sub)}
        row.update(bootstrap_macro(raws, B=args.B, seed=args.seed))
        row.update(_flip_counts(sub))
        for k in ("auroc_verb", "auroc_tokA", "auroc_tokB",
                  "ece_verb", "ece_tokA", "ece_tokB",
                  "aurc_verb", "aurc_tokA", "aurc_tokB",
                  "spearman_verb_tokA", "spearman_verb_tokB",
                  "label_agree_rate"):
            row[f"{k}_pointmean"] = float(np.nanmean(sub[k].to_numpy(dtype=float)))
        macro_rows.append(row)

    mdf = pd.DataFrame(macro_rows)
    out_macro = Path(args.out_macro)
    out_macro.parent.mkdir(parents=True, exist_ok=True)
    mdf.to_csv(out_macro, index=False)
    print(f"[done] {len(mdf)} macro groups -> {out_macro}")

    for _, r in mdf.iterrows():
        print(f"\n=== {r['group']} (n={int(r['n_cells'])}) ===")
        print(f"  AUROC  verb={r['auroc_verb_pointmean']:.3f} "
              f"tokA={r['auroc_tokA_pointmean']:.3f} "
              f"tokB={r['auroc_tokB_pointmean']:.3f}")
        print(f"  ECE    verb={r['ece_verb_pointmean']:.3f} "
              f"tokA={r['ece_tokA_pointmean']:.3f} "
              f"tokB={r['ece_tokB_pointmean']:.3f}")
        print(f"  AURC   verb={r['aurc_verb_pointmean']:.3f} "
              f"tokA={r['aurc_tokA_pointmean']:.3f} "
              f"tokB={r['aurc_tokB_pointmean']:.3f}  "
              f"(lower better; verb wins A = {int(r['n_verb_wins_aurc_A'])}/{int(r['n_cells'])})")
        for k in ("auroc_gA", "auroc_gB", "ece_gA", "ece_gB", "aurc_gA", "aurc_gB"):
            print(f"  {k:10s} = {r[f'{k}_mean']:+.4f} "
                  f"[{r[f'{k}_ci_lo']:+.4f}, {r[f'{k}_ci_hi']:+.4f}]")
        print(f"  verb wins (AUROC, A) = {int(r['n_verb_wins_auroc_A'])}/{int(r['n_cells'])}"
              f"   (ECE, A) = {int(r['n_verb_wins_ece_A'])}/{int(r['n_cells'])}")
        print(f"  sign flips A vs B: AUROC={int(r['signflip_auroc'])}/{int(r['n_cells'])}"
              f"  ECE={int(r['signflip_ece'])}/{int(r['n_cells'])}")
        print(f"  tokB AUROC<0.5 in {int(r['n_tokB_below_chance'])}/{int(r['n_cells'])};"
              f"  ECE(tokB)<ECE(verb) in {int(r['n_ece_tokB_below_verb'])}/{int(r['n_cells'])}")
        print(f"  item-level Spearman(verb,tok): bare={r['spearman_verb_tokA_pointmean']:+.3f}"
              f"  prefix={r['spearman_verb_tokB_pointmean']:+.3f}")
        print(f"  label agreement (y_bare vs y_verb) = {r['label_agree_rate_pointmean']:.3f}")


if __name__ == "__main__":
    main()
