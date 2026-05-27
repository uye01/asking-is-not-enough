"""Analyze inference JSONL into ECE results and empirical histograms.

Entry point for D4-D5. The v3 reframe weakens F0/F6 "trigger" wording to
descriptive reporting. ECE is reported with four estimators: 10-bin, KDE, KS,
and smoothed.

Input: results/<model_pair>-<variant>/<dataset>/<prompt_mode>.jsonl
Output:
- results_csv/ece_summary.csv: (model_pair, variant, dataset, prompt_mode,
  token_def) -> ece_10bin, ece_kde, ece_ks, ece_smoothed, ece_robust_mean,
  acc, mean_conf, n.
- results_csv/empirical_histogram.csv: verbalized-confidence empirical
  distribution with 50-bin histogram, grid_concentration_0_1, and gini. This is
  descriptive only; the F0 trigger wording is removed.
- results_csv/tian2023_comparison.csv: replication status per (model, dataset).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ece import (
    expected_calibration_error,
    bin_counts,
    grid_concentration_ratio,
    gini_coefficient,
    kde_ece,
    ks_calibration,
    smoothed_ece,
)


def load_records(path: Path) -> pd.DataFrame:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return pd.DataFrame(rows)


def parse_cell_path(p: Path) -> dict:
    # results/<model_pair>-<variant>/<dataset>/<prompt_mode>.jsonl
    parts = p.parts
    tag = parts[-3]              # e.g. "llama3-8b-rlhf"
    dataset = parts[-2]
    prompt_mode = p.stem
    if "-" in tag:
        pair, variant = tag.rsplit("-", 1)
    else:
        pair, variant = tag, "unknown"
    return {"model_pair": pair, "variant": variant, "dataset": dataset, "prompt_mode": prompt_mode}


def cell_ece(df: pd.DataFrame, conf_col: str, num_bins: int = 10) -> dict:
    """4 ECE estimators + acc + mean_conf for one (cell, conf_col)."""
    sub = df.dropna(subset=[conf_col])
    if len(sub) == 0:
        return {"n": 0,
                "ece_10bin": float("nan"), "ece_kde": float("nan"),
                "ece_ks": float("nan"), "ece_smoothed": float("nan"),
                "ece_robust_mean": float("nan"),
                "acc": float("nan"), "mean_conf": float("nan")}
    confidences = sub[conf_col].to_numpy(dtype=np.float64)
    correctness = sub["correct"].astype(int).to_numpy()
    ece10 = expected_calibration_error(confidences, correctness, num_bins=num_bins)
    eck = kde_ece(confidences, correctness, bandwidth=0.05)
    ecs = ks_calibration(confidences, correctness)
    ecsm = smoothed_ece(confidences, correctness)
    robust_vals = [v for v in (eck, ecs, ecsm) if not np.isnan(v)]
    robust_mean = float(np.mean(robust_vals)) if robust_vals else float("nan")
    return {
        "n": int(len(sub)),
        "ece_10bin": ece10,
        "ece_kde": eck,
        "ece_ks": ecs,
        "ece_smoothed": ecsm,
        "ece_robust_mean": robust_mean,
        "acc": float(correctness.mean()),
        "mean_conf": float(confidences.mean()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_root", type=str, default="results")
    ap.add_argument("--out_dir", type=str, default="results_csv")
    ap.add_argument("--num_bins", type=int, default=10)
    args = ap.parse_args()

    root = Path(args.results_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ece_rows = []
    hist_rows = []

    for jsonl_path in sorted(root.rglob("*.jsonl")):
        meta = parse_cell_path(jsonl_path)
        df = load_records(jsonl_path)
        if df.empty:
            continue

        # --- ECE for each available confidence column ---
        # Verbalized confidence (parsed_confidence) — only for verbalized modes.
        # Token probs T1/T2 — both bare and verbalized (drift-controlled).
        for token_def, col in [
            ("verb", "parsed_confidence"),
            ("t1", "t1_answer_substring_prob"),
            ("t2", "t2_first_token_prob"),
        ]:
            if col not in df.columns:
                continue
            stats = cell_ece(df, col, num_bins=args.num_bins)
            if stats["n"] > 0:
                ece_rows.append({**meta, "token_def": token_def, **stats})

        # --- Empirical histogram of verbalized confidence (§7 Step 3.5) ---
        if "parsed_confidence" in df.columns and meta["prompt_mode"].startswith("verbalized"):
            valid = df["parsed_confidence"].dropna().to_numpy(dtype=np.float64)
            if len(valid) > 0:
                hist_10 = bin_counts(valid, num_bins=10).tolist()
                grid_01 = grid_concentration_ratio(valid, np.linspace(0.0, 1.0, 11), eps=0.01)
                grid_005 = grid_concentration_ratio(valid, np.arange(0.0, 1.01, 0.05), eps=0.005)
                gini100 = gini_coefficient(valid, num_bins=100)
                hist_rows.append({
                    **meta,
                    "valid_n": int(len(valid)),
                    "hist_10bin": json.dumps(hist_10),
                    "grid_concentration_0_1": grid_01,
                    "grid_concentration_0_05": grid_005,
                    "gini_100": gini100,
                    "parse_rate": float(len(valid) / len(df)),
                })

    ece_df = pd.DataFrame(ece_rows)
    hist_df = pd.DataFrame(hist_rows)

    ece_path = out_dir / "ece_summary.csv"
    hist_path = out_dir / "empirical_histogram.csv"

    ece_df.to_csv(ece_path, index=False)
    hist_df.to_csv(hist_path, index=False)

    print(f"[done] {len(ece_df)} ECE rows → {ece_path}")
    print(f"[done] {len(hist_df)} histogram rows → {hist_path}")

    if ece_df.empty:
        print("[warn] ece_df empty; no result JSONL files found")
        return

    # ---------------------------------------------------------------------
    # Tian 2023 replication status (RQ1)
    # ratio = ECE(c_verb) / ECE(c_tok; bare).  Tian 2023 reports ratio ≈ 0.5.
    # Replicates if ratio ≤ 0.55 (within tolerance of 50% reduction).
    # Reported for both 10-bin and robust-mean ECE.
    # ---------------------------------------------------------------------
    verb_ece = ece_df[
        (ece_df["token_def"] == "verb") & (ece_df["prompt_mode"].str.startswith("verbalized"))
    ][["model_pair", "variant", "dataset", "prompt_mode", "n",
       "ece_10bin", "ece_robust_mean", "acc", "mean_conf"]].rename(
        columns={"ece_10bin": "ece_verb_10bin", "ece_robust_mean": "ece_verb_robust",
                 "acc": "acc_verb", "mean_conf": "mean_conf_verb", "n": "n_verb"}
    )
    t1_verb = ece_df[
        (ece_df["token_def"] == "t1") & (ece_df["prompt_mode"].str.startswith("verbalized"))
    ][["model_pair", "variant", "dataset", "prompt_mode", "ece_10bin", "ece_robust_mean"]].rename(
        columns={"ece_10bin": "ece_t1_verb_ctx_10bin", "ece_robust_mean": "ece_t1_verb_ctx_robust"}
    )
    t1_bare = ece_df[
        (ece_df["token_def"] == "t1") & (ece_df["prompt_mode"] == "bare")
    ][["model_pair", "variant", "dataset", "ece_10bin", "ece_robust_mean"]].rename(
        columns={"ece_10bin": "ece_t1_bare_10bin", "ece_robust_mean": "ece_t1_bare_robust"}
    )

    comp = verb_ece.merge(t1_verb, on=["model_pair", "variant", "dataset", "prompt_mode"], how="left")
    comp = comp.merge(t1_bare, on=["model_pair", "variant", "dataset"], how="left")
    comp["ratio_10bin"] = comp["ece_verb_10bin"] / comp["ece_t1_bare_10bin"]
    comp["ratio_robust"] = comp["ece_verb_robust"] / comp["ece_t1_bare_robust"]
    # RQ1: replicates if 10-bin ratio ≤ 0.55 (within tolerance of Tian's ≈0.5).
    comp["replicates_10bin"] = comp["ratio_10bin"] <= 0.55
    comp["replicates_robust"] = comp["ratio_robust"] <= 0.55
    comp_path = out_dir / "tian2023_comparison.csv"
    comp.to_csv(comp_path, index=False)
    print(f"[done] {len(comp)} Tian2023 replication rows → {comp_path}")

    print("\n=== RQ1 — Tian 2023 50% ECE reduction replication status ===")
    print("ratio ≤ 0.55 = replicates (Tian-style finding holds); > 1 = verbalized strictly worse")
    show_cols = ["model_pair", "variant", "dataset",
                 "ece_verb_10bin", "ece_t1_bare_10bin", "ratio_10bin",
                 "replicates_10bin", "replicates_robust"]
    print(comp[show_cols].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    n_replic = int(comp["replicates_10bin"].sum())
    n_total = int(comp["replicates_10bin"].notna().sum())
    print(f"\n  → 10-bin replication: {n_replic}/{n_total} cells")
    print(f"  → robust  replication: {int(comp['replicates_robust'].sum())}/{n_total} cells")

    # ---------------------------------------------------------------------
    # drift signal preview — bare T1 vs verbalized T1 (methodology §9.1 cell A vs B)
    # ---------------------------------------------------------------------
    t1_drift = ece_df[ece_df["token_def"] == "t1"][
        ["model_pair", "variant", "dataset", "prompt_mode", "mean_conf"]
    ].pivot_table(
        index=["model_pair", "variant", "dataset"],
        columns="prompt_mode",
        values="mean_conf",
        aggfunc="first",
    ).reset_index()
    if "bare" in t1_drift.columns:
        verb_cols = [c for c in t1_drift.columns if isinstance(c, str) and c.startswith("verbalized")]
        for vc in verb_cols:
            t1_drift[f"drift_ratio_{vc}"] = t1_drift["bare"] / t1_drift[vc]
        drift_path = out_dir / "drift_signal_preview.csv"
        t1_drift.to_csv(drift_path, index=False)
        print(f"\n=== Drift signal preview (T1 mean: bare vs verbalized) ===")
        print("drift_ratio > 1 means bare has higher gold-token probability, a positive drift signal")
        print(t1_drift.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # ---------------------------------------------------------------------
    # Empirical histogram statistics (descriptive — methodology §3 v3)
    # Enforce technical concentration reporting rather than trigger/alive/rejected wording.
    # ---------------------------------------------------------------------
    if not hist_df.empty:
        print("\n=== Verbalized output empirical concentration (descriptive) ===")
        f0_check = hist_df[["model_pair", "variant", "dataset", "prompt_mode",
                            "grid_concentration_0_1", "gini_100", "parse_rate"]]
        print(f0_check.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
        mean_conc = hist_df["grid_concentration_0_1"].mean()
        median_conc = hist_df["grid_concentration_0_1"].median()
        print(f"\n  → grid_concentration_0_1: mean={mean_conc:.4f}, median={median_conc:.4f}")
        print(f"  → cells with concentration ≥ 0.4: {(hist_df['grid_concentration_0_1'] >= 0.4).sum()}/{len(hist_df)}")


if __name__ == "__main__":
    main()
