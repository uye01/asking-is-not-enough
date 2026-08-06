"""Sensitivity grid hero figure (methodology Section 9, v3 reframe).

LEGACY (pre-revision).  Retained for provenance only.  It reports a composite "bin-free" ECE that averages KDE-ECE, KS-calibration, and smoothed ECE into one scalar.  The revised paper does not use that composite: it reports the three estimators separately.  No reported number comes from this script.


v3 reinterprets the v2 "2x2 ablation" as a protocol sensitivity grid. It keeps
the same A/B/C/D cell definitions and computations while removing causal
decomposition wording such as Delta_drift, Delta_bin, Delta_interaction,
Delta_residual, and "explained by". CSV columns also use v3 naming.

Cell definitions (methodology Section 9.1):
  (A) Tian-original    -- bare T1 (10-bin)         vs verbalized parsed_conf (10-bin)
  (B) Prefix-matched   -- verbalized T1 (10-bin)   vs verbalized parsed_conf (10-bin)
  (C) Bin-free         -- bare T1 (robust mean)    vs verbalized parsed_conf (robust mean)
  (D) Both             -- verbalized T1 (robust)   vs verbalized parsed_conf (robust)

Core metric: g_X = ECE(verbalized) - ECE(token_prob; pi_X), where pi_X is one
of {bare, verb}.
  - g_X < 0: verbalized is better calibrated, matching the Tian 2023 direction.
  - g_X > 0: verbalized is worse.

Robust ECE is the simple average of KDE-ECE, KS-Cal, and Smoothed ECE.

Pairwise differences (descriptive, not causal shares):
  g_A_minus_g_B  = g_A - g_B     (protocol axis: prefix matching)
  g_A_minus_g_C  = g_A - g_C     (protocol axis: ECE estimator)
  interaction_AB = g_A - g_B - g_C + g_D
  g_D_value      = g_D           (remaining gap value after both protocol axes)

Output:
  results_csv/fig1_2x2_data.csv      -- per-cell ECE + g_X + pairwise diffs (v3 schema)
  figures/fig1_sensitivity.{pdf,png} -- sensitivity line plot: 4 cells x CI bars per (model, dataset)

Usage:
  python fig1_2x2.py
  python fig1_2x2.py --variants rlhf      # RLHF only
  python fig1_2x2.py --no_figure          # CSV only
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
# Robust ECE: average three estimators into one scalar
# ---------------------------------------------------------------------------

def robust_ece_mean(confidences: np.ndarray, correctness: np.ndarray) -> dict:
    """Return {kde, ks, smoothed, mean}: three estimators plus simple mean."""
    kde = kde_ece(confidences, correctness, bandwidth=0.05)
    ks = ks_calibration(confidences, correctness)
    sm = smoothed_ece(confidences, correctness)
    values = [v for v in (kde, ks, sm) if not np.isnan(v)]
    mean = float(np.mean(values)) if values else float("nan")
    return {"kde": kde, "ks": ks, "smoothed": sm, "robust_mean": mean}


# ---------------------------------------------------------------------------
# Data loading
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


def _get_clean(df: pd.DataFrame, col: str) -> tuple[np.ndarray, np.ndarray]:
    sub = df.dropna(subset=[col])
    if len(sub) == 0:
        return np.array([]), np.array([])
    c = sub[col].to_numpy(dtype=np.float64)
    y = sub["correct"].astype(int).to_numpy()
    return c, y


def _ece_all(c: np.ndarray, y: np.ndarray) -> dict:
    """Return {ece_10bin, ece_kde, ece_ks, ece_smoothed, ece_robust_mean, n}."""
    if len(c) == 0:
        return {"ece_10bin": float("nan"), "ece_kde": float("nan"),
                "ece_ks": float("nan"), "ece_smoothed": float("nan"),
                "ece_robust_mean": float("nan"), "n": 0}
    r = robust_ece_mean(c, y)
    return {
        "ece_10bin": expected_calibration_error(c, y, num_bins=10),
        "ece_kde": r["kde"],
        "ece_ks": r["ks"],
        "ece_smoothed": r["smoothed"],
        "ece_robust_mean": r["robust_mean"],
        "n": int(len(c)),
    }


# ---------------------------------------------------------------------------
# Per-cell sensitivity grid computation
# ---------------------------------------------------------------------------

def cell_metrics(bare_df: pd.DataFrame, verb_df: pd.DataFrame) -> dict:
    """Compute g_X for X in {A, B, C, D} for a single (model_pair, variant, dataset).

    bare_df: bare prompt jsonl rows. T1 confidence column used.
    verb_df: verbalized prompt jsonl rows. T1 + parsed_confidence used.

    Returns a dict with per-cell ECE values, per-cell gap g_X, and pairwise
    differences (descriptive — no causal interpretation).
    """
    bare_t1 = _ece_all(*_get_clean(bare_df, "t1_answer_substring_prob"))
    verb_t1 = _ece_all(*_get_clean(verb_df, "t1_answer_substring_prob"))
    verb_vb = _ece_all(*_get_clean(verb_df, "parsed_confidence"))

    out = {}
    # (A) Tian-original — bare prefix + 10-bin
    out["A_token_ece"] = bare_t1["ece_10bin"]
    out["A_verb_ece"] = verb_vb["ece_10bin"]
    out["g_A"] = out["A_verb_ece"] - out["A_token_ece"]

    # (B) Prefix-matched — verbalized prefix + 10-bin
    out["B_token_ece"] = verb_t1["ece_10bin"]
    out["B_verb_ece"] = verb_vb["ece_10bin"]
    out["g_B"] = out["B_verb_ece"] - out["B_token_ece"]

    # (C) Bin-free — bare prefix + robust ECE mean
    out["C_token_ece"] = bare_t1["ece_robust_mean"]
    out["C_verb_ece"] = verb_vb["ece_robust_mean"]
    out["g_C"] = out["C_verb_ece"] - out["C_token_ece"]

    # (D) Both — verbalized prefix + robust ECE mean
    out["D_token_ece"] = verb_t1["ece_robust_mean"]
    out["D_verb_ece"] = verb_vb["ece_robust_mean"]
    out["g_D"] = out["D_verb_ece"] - out["D_token_ece"]

    # Pairwise differences (descriptive — methodology §9.3 v3).
    # Enforce wording as observed gap changes under protocol choice X->Y, not causal shares.
    out["g_A_minus_g_B"] = out["g_A"] - out["g_B"]
    out["g_A_minus_g_C"] = out["g_A"] - out["g_C"]
    out["g_A_minus_g_D"] = out["g_A"] - out["g_D"]
    out["interaction_AB"] = out["g_A"] - out["g_B"] - out["g_C"] + out["g_D"]
    out["g_D_value"] = out["g_D"]  # explicit alias used with the same meaning in the paper

    out["n_bare"] = bare_t1["n"]
    out["n_verb"] = verb_vb["n"]
    return out


# ---------------------------------------------------------------------------
# Scan
# ---------------------------------------------------------------------------

def parse_tag(tag: str) -> tuple[str, str]:
    pair, variant = tag.rsplit("-", 1)
    return pair, variant


def scan_cells(results_root: Path, model_pairs: list[str] | None,
               variants: list[str] | None,
               datasets: list[str] | None,
               verb_mode: str = "verbalized_primary") -> pd.DataFrame:
    rows = []
    for tag_dir in sorted(results_root.iterdir()):
        if not tag_dir.is_dir() or tag_dir.name in {"drift_samples", "drift_samples_main"}:
            continue
        try:
            pair, variant = parse_tag(tag_dir.name)
        except ValueError:
            continue
        if model_pairs and pair not in model_pairs:
            continue
        if variants and variant not in variants:
            continue
        for ds_dir in sorted(tag_dir.iterdir()):
            if not ds_dir.is_dir():
                continue
            ds = ds_dir.name
            if datasets and ds not in datasets:
                continue
            bare_p = ds_dir / "bare.jsonl"
            verb_p = ds_dir / f"{verb_mode}.jsonl"
            if not bare_p.exists() or not verb_p.exists():
                continue
            bare_df = load_records(bare_p)
            verb_df = load_records(verb_p)
            if bare_df.empty or verb_df.empty:
                continue
            try:
                m = cell_metrics(bare_df, verb_df)
            except Exception as e:
                print(f"[warn] {tag_dir.name}/{ds}: {e}")
                continue
            rows.append({
                "model_pair": pair, "variant": variant, "dataset": ds,
                **m,
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Figure — v3 sensitivity line plot
# ---------------------------------------------------------------------------

def make_figure(df: pd.DataFrame, out_path: Path) -> None:
    """v3 sensitivity figure: per (model_pair, variant, dataset) line connecting g_A→g_B→g_C→g_D.

    - x-axis: 4 cells (A, B, C, D)
    - y-axis: g_X
    - horizontal zero line emphasized to visualize sign changes between verbalized and token-prob
    - color = dataset, marker = model_pair × variant
    """
    import matplotlib.pyplot as plt

    df = df.copy().sort_values(["model_pair", "variant", "dataset"]).reset_index(drop=True)

    cell_labels = ["A\nTian-original", "B\nPrefix-matched", "C\nBin-free", "D\nBoth"]
    cell_cols = ["g_A", "g_B", "g_C", "g_D"]
    x = np.arange(4)

    datasets = sorted(df["dataset"].unique())
    dataset_color = {d: c for d, c in zip(datasets, plt.cm.tab10(np.linspace(0, 1, len(datasets))))}

    pairs = sorted({(r.model_pair, r.variant) for r in df.itertuples()})
    marker_set = ["o", "s", "^", "D", "v", "P"]
    pair_marker = {p: marker_set[i % len(marker_set)] for i, p in enumerate(pairs)}

    fig, axes = plt.subplots(1, len(pairs), figsize=(4 * len(pairs), 4), sharey=True, squeeze=False)
    axes_flat = axes[0]

    for ax, pair in zip(axes_flat, pairs):
        sub = df[(df["model_pair"] == pair[0]) & (df["variant"] == pair[1])]
        for _, row in sub.iterrows():
            y = [row[c] for c in cell_cols]
            ax.plot(x, y,
                    color=dataset_color[row["dataset"]],
                    marker=pair_marker[pair],
                    markersize=8,
                    linewidth=1.4,
                    label=row["dataset"])
        ax.axhline(0.0, color="black", linewidth=0.7, linestyle="--", alpha=0.7)
        ax.set_xticks(x)
        ax.set_xticklabels(cell_labels, fontsize=9)
        ax.set_title(f"{pair[0]} ({pair[1]})", fontsize=10)
        ax.grid(True, alpha=0.3)

    axes_flat[0].set_ylabel(r"$g_X = \mathrm{ECE}(c_{\mathrm{verb}}) - \mathrm{ECE}(c_{\mathrm{tok}}; \pi_X)$",
                            fontsize=10)

    # legend: one entry per dataset (color), placed outside last subplot
    handles = [plt.Line2D([0], [0], color=dataset_color[d], marker="o", linewidth=1.4, label=d)
               for d in datasets]
    axes_flat[-1].legend(handles=handles, loc="center left", bbox_to_anchor=(1.0, 0.5),
                         fontsize=9, title="dataset")

    fig.suptitle("Fig. 1 — Protocol sensitivity grid: $g_X$ across four measurement configurations\n"
                 "(zero line = equal calibration of $c_{\\mathrm{verb}}$ and $c_{\\mathrm{tok}}$ in cell X)",
                 fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    fig.savefig(out_path.with_suffix(".png"), bbox_inches="tight", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_root", type=str, default="results")
    ap.add_argument("--out_csv", type=str, default="results_csv/fig1_2x2_data.csv")
    ap.add_argument("--out_fig", type=str, default="figures/fig1_sensitivity.pdf")
    ap.add_argument("--model_pairs", nargs="*", default=None)
    ap.add_argument("--variants", nargs="*", default=None,
                    help="Default includes both base and rlhf. Use --variants rlhf for RLHF only.")
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--verb_mode", type=str, default="verbalized_primary")
    ap.add_argument("--no_figure", action="store_true")
    args = ap.parse_args()

    root = Path(args.results_root)
    df = scan_cells(
        root,
        model_pairs=args.model_pairs,
        variants=args.variants,
        datasets=args.datasets,
        verb_mode=args.verb_mode,
    )
    if df.empty:
        print("[warn] empty result; requires a bare.jsonl + verbalized_primary.jsonl pair")
        return

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    print(f"[done] {len(df)} cells → {out_csv}")

    print("\n=== g_X = ECE(verbalized) − ECE(token_prob; π_X), per cell ===")
    cols = ["g_A", "g_B", "g_C", "g_D"]
    print(df[["model_pair", "variant", "dataset"] + cols]
          .to_string(index=False, float_format=lambda x: f"{x:+.4f}"))

    print("\n=== Pairwise differences (descriptive — *not* causal shares) ===")
    pair_cols = ["g_A_minus_g_B", "g_A_minus_g_C", "g_A_minus_g_D", "interaction_AB"]
    grouped = df.groupby("variant")[pair_cols].mean()
    print(grouped.to_string(float_format=lambda x: f"{x:+.4f}"))

    print("\n=== Sign frequency: fraction of (model_pair × dataset) cells with g_X > 0 ===")
    for col in cols:
        for variant in sorted(df["variant"].unique()):
            sub = df[df["variant"] == variant]
            frac_pos = float((sub[col] > 0).mean())
            print(f"  {variant:>5s}  {col}: {frac_pos:.2f} (n={len(sub)})")

    if not args.no_figure:
        out_fig = Path(args.out_fig)
        make_figure(df, out_fig)
        print(f"\n[done] figure → {out_fig} (+ .png)")


if __name__ == "__main__":
    main()
