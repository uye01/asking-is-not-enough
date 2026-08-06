"""Exp1 — Protocol variance decomposition (no re-inference).

LEGACY (pre-revision).  Retained for provenance only.  It reports a composite "bin-free" ECE that averages KDE-ECE, KS-calibration, and smoothed ECE into one scalar.  The revised paper does not use that composite: it reports the three estimators separately.  No reported number comes from this script.

Question: does a protocol choice move the verbalized-vs-token ECE gap
(g) by as much as changing the model family or dataset?

Mean-absolute-shift (feedback Option C; statsmodels unavailable so we use
this robust nonparametric comparison + a numpy OLS drop-one DeltaR^2
supporting share):

  Prefix          : mean |g_A - g_B|        (fig1_2x2_data.csv)
  Token position  : mean |g_A^{T1} - g_A^{T2}|  (tokpos_axis.csv)
  Estimator       : mean |g_A - g_C|        (fig1_2x2_data.csv)
  Dataset identity: mean pairwise |Δ g_A| across the 4 datasets,
                    within each (model_pair, variant)
  Model family    : mean pairwise |Δ g_A| across the 3 pairs,
                    within each (variant, dataset)
  Variant         : mean |g_A^{base} - g_A^{Instruct}|,
                    within each (model_pair, dataset)

Outputs:
  results_csv/protocol_variance_decomposition.csv
  figures/protocol_variance.pdf
"""
from __future__ import annotations
from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd

CSV = Path("results_csv")


def mean_pairwise_abs(vals):
    vals = list(vals)
    if len(vals) < 2:
        return np.nan
    return float(np.mean([abs(a - b) for a, b in combinations(vals, 2)]))


def main():
    f = pd.read_csv(CSV / "fig1_2x2_data.csv")          # 24 cells
    tp = pd.read_csv(CSV / "tokpos_axis.csv")           # 24 cells, tokpos_axis_mean

    # ---- protocol axes (within-cell, one protocol step) ----
    prefix_shift = (f["g_A"] - f["g_B"]).abs()
    estim_shift = (f["g_A"] - f["g_C"]).abs()
    tokpos_shift = tp["tokpos_axis_mean"].abs()

    # ---- model/dataset/variant (re-grouping g_A) ----
    ds_shift = (f.groupby(["model_pair", "variant"])["g_A"]
                  .apply(mean_pairwise_abs).dropna())
    mf_shift = (f.groupby(["variant", "dataset"])["g_A"]
                  .apply(mean_pairwise_abs).dropna())
    var_shift = (f.groupby(["model_pair", "dataset"])["g_A"]
                   .apply(lambda s: abs(s.iloc[0] - s.iloc[1])
                          if len(s) == 2 else np.nan).dropna())

    rows = [
        ("Prefix (g_A vs g_B)", prefix_shift.mean(), prefix_shift.std()),
        ("Token position (T1 vs T2)", tokpos_shift.mean(), tokpos_shift.std()),
        ("ECE estimator (10-bin vs bin-free)", estim_shift.mean(), estim_shift.std()),
        ("Dataset identity", ds_shift.mean(), ds_shift.std()),
        ("Model family", mf_shift.mean(), mf_shift.std()),
        ("Variant (base vs Instruct)", var_shift.mean(), var_shift.std()),
    ]
    out = pd.DataFrame(rows, columns=["source", "mean_abs_shift_g", "std"])

    # ---- supporting: numpy OLS drop-one DeltaR^2 on g_A ----
    # design: one-hot(model_pair) + one-hot(variant) + one-hot(dataset)
    g = f["g_A"].to_numpy(float)

    def dummies(col):
        return pd.get_dummies(f[col], drop_first=True).to_numpy(float)

    blocks = {"model_family": dummies("model_pair"),
              "variant": dummies("variant"),
              "dataset": dummies("dataset")}

    def r2(X):
        X = np.c_[np.ones(len(g)), X]
        beta, *_ = np.linalg.lstsq(X, g, rcond=None)
        resid = g - X @ beta
        ss_tot = ((g - g.mean()) ** 2).sum()
        return 1.0 - (resid ** 2).sum() / ss_tot if ss_tot > 0 else np.nan

    full = np.hstack(list(blocks.values()))
    r2_full = r2(full)
    drop = {}
    for k in blocks:
        rest = np.hstack([v for kk, v in blocks.items() if kk != k])
        drop[k] = r2_full - (r2(rest) if rest.size else 0.0)
    # protocol axes are within-cell (not model/dataset/variant identity);
    # report their |shift| relative to identity |shift| as the headline.

    out.to_csv(CSV / "protocol_variance_decomposition.csv", index=False)
    print("=== Mean absolute shift in g (verb-vs-tok ECE gap) ===")
    print(out.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\n[OLS on g_A] R^2(full identity model) = {r2_full:.3f}; "
          f"drop-one ΔR^2: " +
          ", ".join(f"{k}={v:+.3f}" for k, v in drop.items()))

    prot = out[out.source.str.contains("Prefix|Token position|estimator")]
    iden = out[out.source.str.contains("Dataset|Model family|Variant")]
    print(f"\nProtocol axes mean|Δg|: prefix={prefix_shift.mean():.3f}, "
          f"token-pos={tokpos_shift.mean():.3f}, "
          f"estimator={estim_shift.mean():.3f}")
    print(f"Identity axes mean|Δg|: dataset={ds_shift.mean():.3f}, "
          f"model={mf_shift.mean():.3f}, variant={var_shift.mean():.3f}")
    print(f"  -> max protocol |Δg| ({prot.mean_abs_shift_g.max():.3f}) vs "
          f"max identity |Δg| ({iden.mean_abs_shift_g.max():.3f})")

    # ---- figure ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    o = out.dropna().sort_values("mean_abs_shift_g")
    # Readable axis names; protocol axes are highlighted against the
    # model/dataset/variant baselines they are being compared with.
    PRETTY = {
        "Prefix (g_A vs g_B)": "Conditioning context (bare vs. prefix)",
        "Token position (T1 vs T2)": "Token readout (span vs. first token)",
        "ECE estimator (10-bin vs bin-free)": "ECE estimator (10-bin vs. bin-free)",
        "Dataset identity": "Dataset identity",
        "Model family": "Model family",
        "Variant (base vs. Instruct)": "Variant (base vs. Instruct)",
        "Variant (base vs Instruct)": "Variant (base vs. Instruct)",
    }
    is_proto = [any(t in s for t in ("Prefix", "Token", "estimator"))
                for s in o.source]
    colors = ["#4C72B0" if p else "#B8B8B8" for p in is_proto]
    labels = [PRETTY.get(s, s) for s in o.source]
    fig, ax = plt.subplots(figsize=(6.2, 3.0))
    ax.barh(labels, o.mean_abs_shift_g, xerr=o["std"], color=colors,
            capsize=3, error_kw={"elinewidth": 0.9, "capthick": 0.9})
    for y, (v, p) in enumerate(zip(o.mean_abs_shift_g, is_proto)):
        ax.text(v + 0.012, y, f"{v:.2f}", va="center", fontsize=8,
                fontweight="bold" if p else "normal")
    ax.set_xlabel(r"mean $|\Delta g|$ when one factor is changed")
    ax.set_xlim(0, max(o.mean_abs_shift_g + o["std"]) * 1.08)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(labelsize=9)
    ax.set_axisbelow(True)
    ax.xaxis.grid(True, color="#DDDDDD", linewidth=0.6)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color="#4C72B0", label="protocol choice"),
                       Patch(color="#B8B8B8", label="model / dataset / variant")],
              loc="lower right", fontsize=8, frameon=False)
    fig.tight_layout()
    Path("figures").mkdir(exist_ok=True)
    fig.savefig("figures/protocol_variance.pdf", bbox_inches="tight")
    fig.savefig("figures/protocol_variance.png", bbox_inches="tight", dpi=150)
    plt.close(fig)
    print("\n[done] results_csv/protocol_variance_decomposition.csv + "
          "figures/protocol_variance.pdf")


if __name__ == "__main__":
    main()
