"""Per-setting view of the same-answer context shift.

Each row is one model-dataset setting.  A segment runs from the gap measured
with the token score read at the bare assistant turn to the gap measured in the
``Guess:`` slot; the answer and its correctness label are identical at both
ends.  A segment that crosses the zero line is a setting whose preferred signal
changes.  Left panel: ECE gap.  Right panel: AUROC gap.

Writes ``paper/figures/context_shift.pdf``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

ACCENT = "#2a78d6"   # setting whose preferred signal changes
NEUTRAL = "#8a8985"  # setting whose preferred signal does not change
INK = "#0b0b0b"
MUTED = "#52514e"

MODEL_LABEL = {"llama3-8b": "Llama-3-8B",
               "mistral-7b-v03": "Mistral-7B",
               "qwen25-7b": "Qwen2.5-7B"}
DATASET_LABEL = {"triviaqa": "TriviaQA", "sciq": "SciQ",
                 "truthfulqa": "TruthfulQA", "mmlu": "MMLU"}
ORDER = ["llama3-8b", "mistral-7b-v03", "qwen25-7b"]
DATASETS = ["TriviaQA", "SciQ", "TruthfulQA", "MMLU"]

PANELS = [("ECE", "g_bare", "g_prefix"),
          ("AUROC", "g_bare_auroc", "g_prefix_auroc")]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", type=Path,
                    default=Path("results_csv/paired_context_cells.csv"))
    ap.add_argument("--out", type=Path,
                    default=Path("../paper/figures/context_shift.pdf"))
    args = ap.parse_args()

    df = pd.read_csv(args.cells)
    df = df[df.analysis_group == "main_7_8b"].copy()
    df["model"] = pd.Categorical(df.model_pair, ORDER, ordered=True)
    df["ds"] = df.dataset.map(DATASET_LABEL)
    df["ds"] = pd.Categorical(df.ds, DATASETS, ordered=True)
    df = df.sort_values(["model", "ds"]).reset_index(drop=True)
    if len(df) != 12:
        raise RuntimeError(f"expected 12 settings, found {len(df)}")

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 6.4, "axes.labelsize": 6.4, "xtick.labelsize": 6.0,
        "axes.edgecolor": MUTED, "axes.linewidth": 0.6,
        "xtick.color": MUTED, "ytick.color": MUTED,
        "pdf.fonttype": 42,
    })
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 1.86), sharey=True)
    ys = list(range(len(df)))[::-1]

    for ax, (title, col_a, col_b) in zip(axes, PANELS):
        crossed = resolved = 0
        for y, (_, row) in zip(ys, df.iterrows()):
            a, b = float(row[col_a]), float(row[col_b])
            cross = (a > 0) != (b > 0)
            # fully resolved: both context-specific intervals exclude zero
            both = all(row[f"{c}_ci_lo"] > 0 or row[f"{c}_ci_hi"] < 0
                       for c in (col_a, col_b))
            crossed += cross
            resolved += cross and both
            colour = ACCENT if cross else NEUTRAL
            ax.plot([a, b], [y, y], color=colour,
                    lw=2.0 if cross else 1.0, solid_capstyle="round",
                    zorder=3 if cross else 2)
            ax.plot([a], [y], marker="o", ms=4.5, mfc="white", mec=colour,
                    mew=1.2, zorder=4)
            ax.plot([b], [y], marker="o", ms=4.5, color=colour, zorder=4)
            if cross and both:
                ax.annotate("$*$", xy=(1.012, y), xycoords=("axes fraction",
                            "data"), va="center", ha="left", fontsize=7,
                            color=ACCENT, annotation_clip=False)
        ax.axvline(0, color=MUTED, lw=0.8, ls=(0, (3, 2)), zorder=1)
        ax.set_ylim(-0.8, len(df) - 0.2)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.set_title(f"{title}: winner changes in {crossed}/12, "
                     f"{resolved} fully resolved", fontsize=7.0, color=INK,
                     pad=3)

    axes[0].set_yticks(ys)
    axes[0].set_yticklabels(
        [f"{MODEL_LABEL[m]}  {d}" for m, d in zip(df.model_pair, df.ds)],
        fontsize=6.0, color=MUTED)

    handles = [
        Line2D([], [], color=ACCENT, lw=2.0, marker="o", ms=4.5,
               label="preferred signal changes"),
        Line2D([], [], color=NEUTRAL, lw=1.0, marker="o", ms=4.5,
               label="preferred signal unchanged"),
        Line2D([], [], color=MUTED, lw=0, marker="o", ms=4.5, mfc="white",
               mec=MUTED, mew=1.2, label="bare turn"),
        Line2D([], [], color=MUTED, lw=0, marker="o", ms=4.5,
               label="Guess: slot"),
        Line2D([], [], color=ACCENT, lw=0, marker="$*$", ms=5,
               label="fully resolved"),
    ]
    fig.subplots_adjust(left=0.175, right=0.982, top=0.90, bottom=0.185,
                        wspace=0.13)
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False,
               fontsize=6.0, bbox_to_anchor=(0.5, 0.0),
               handletextpad=0.35, columnspacing=1.1, labelcolor=MUTED,
               borderpad=0.0, handlelength=1.6)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, bbox_inches="tight", pad_inches=0.02)
    print(f"[done] {args.out}")


if __name__ == "__main__":
    main()
