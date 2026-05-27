"""Verbalized-output histogram figure (paper Fig. 2 / fig:hist).

6 panels (model_pair x variant), each overlaying the 4 datasets'
verbalized-confidence distributions on [0,1] with 50 bins. Annotates
the per-panel mean grid-concentration ratio (fraction within +/-0.01
of {0.0,0.1,...,1.0}). Supports the §results-hist / Dai (2026)
round-number-concentration discussion.

Usage: python fig_hist.py   ->  figures/fig_hist.{pdf,png}
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS = Path("results")
PAIRS = ["llama3-8b", "mistral-7b-v03", "qwen25-7b"]
VARIANTS = ["base", "rlhf"]
DATASETS = ["triviaqa", "sciq", "truthfulqa", "mmlu"]
GRID = np.round(np.arange(0.0, 1.0001, 0.1), 2)


def grid_conc(v: np.ndarray, eps: float = 0.01) -> float:
    if len(v) == 0:
        return float("nan")
    return float(np.mean([np.any(np.abs(x - GRID) <= eps) for x in v]))


def load_conf(pair: str, var: str, ds: str) -> np.ndarray:
    f = RESULTS / f"{pair}-{var}" / ds / "verbalized_primary.jsonl"
    if not f.exists():
        return np.array([])
    vals = []
    for line in f.open():
        d = json.loads(line)
        c = d.get("parsed_confidence")
        if c is not None and 0.0 <= c <= 1.0:
            vals.append(c)
    return np.asarray(vals, dtype=float)


def main():
    fig, axes = plt.subplots(2, 3, figsize=(12, 6), sharex=True, sharey=True)
    colors = plt.cm.tab10(np.linspace(0, 1, len(DATASETS)))
    for col, pair in enumerate(PAIRS):
        for row, var in enumerate(VARIANTS):
            ax = axes[row, col]
            concs = []
            for di, ds in enumerate(DATASETS):
                v = load_conf(pair, var, ds)
                if len(v) == 0:
                    continue
                ax.hist(v, bins=50, range=(0, 1), histtype="step",
                        density=True, color=colors[di], linewidth=1.3,
                        label=ds)
                concs.append(grid_conc(v))
            mc = float(np.mean(concs)) if concs else float("nan")
            vlabel = "Instruct" if var == "rlhf" else "base"
            ax.set_title(f"{pair} ({vlabel})\ngrid-conc={mc:.2f}", fontsize=9)
            for g in GRID:
                ax.axvline(g, color="grey", lw=0.3, alpha=0.4)
            ax.grid(True, alpha=0.2)
    axes[1, 0].set_xlabel("verbalized confidence")
    axes[1, 1].set_xlabel("verbalized confidence")
    axes[1, 2].set_xlabel("verbalized confidence")
    axes[0, 0].set_ylabel("density")
    axes[1, 0].set_ylabel("density")
    handles = [plt.Line2D([0], [0], color=colors[i], lw=1.3, label=d)
               for i, d in enumerate(DATASETS)]
    axes[0, 2].legend(handles=handles, loc="upper left", fontsize=8,
                      title="dataset", framealpha=0.9)
    fig.suptitle("Fig. 2 — Verbalized-confidence distributions "
                 "(50-bin; grey lines = 0.1 grid points)", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out = Path("figures/fig_hist.pdf")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"[done] -> {out} (+ .png)")


if __name__ == "__main__":
    main()
