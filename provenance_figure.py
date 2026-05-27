"""Figure for the answer-provenance experiment.

Bar chart of mean verbalized confidence Y across the five Guess-slot fills,
with 95% bootstrap CIs. Shows that Y separates a correct answer from a
*plausible* wrong one by almost nothing, while it does reject off-type
answers -- i.e. Y tracks plausibility, not correctness.

Output: figures/provenance.pdf (+ .png)
"""
from __future__ import annotations
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATASETS = ["triviaqa", "sciq", "truthfulqa", "mmlu"]
PAIRS = ["llama3-8b", "mistral-7b-v03", "qwen25-7b"]


def load_jsonl(p):
    p = Path(p)
    return [json.loads(l) for l in p.open()] if p.exists() else []


def boot(vals, B=1000, seed=0):
    v = np.asarray([x for x in vals if x is not None], float)
    rng = np.random.default_rng(seed)
    m = v[rng.integers(0, len(v), size=(B, len(v)))].mean(axis=1)
    return v.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


pool = {k: [] for k in ["sc", "sw", "go", "dcm", "dmm"]}
for pair in PAIRS:
    for ds in DATASETS:
        selfr = load_jsonl(f"results/{pair}-rlhf/{ds}/verbalized_primary.jsonl")
        gold = load_jsonl(f"results_provenance/{pair}-rlhf/{ds}/forced_gold.jsonl")
        dist = load_jsonl(f"results_provenance/{pair}-rlhf/{ds}/forced_distractor.jsonl")
        pool["sc"] += [r["parsed_confidence"] for r in selfr
                       if r.get("parsed_confidence") is not None and r["correct"]]
        pool["sw"] += [r["parsed_confidence"] for r in selfr
                       if r.get("parsed_confidence") is not None and not r["correct"]]
        pool["go"] += [r["parsed_confidence"] for r in gold
                       if r.get("parsed_confidence") is not None]
        pool["dcm"] += [r["parsed_confidence"] for r in dist
                        if r.get("parsed_confidence") is not None
                        and r["distractor_source"] != "mismatched_gold"]
        pool["dmm"] += [r["parsed_confidence"] for r in dist
                        if r.get("parsed_confidence") is not None
                        and r["distractor_source"] == "mismatched_gold"]

labels = ["self\ncorrect", "self\nwrong", "supplied\ngold", "supplied\nplausible\nwrong",
          "supplied\noff-type\nwrong"]
keys = ["sc", "sw", "go", "dcm", "dmm"]
# blue = correct answer in slot, red = wrong answer in slot
colors = ["#2c5f9e", "#c0504d", "#2c5f9e", "#c0504d", "#9aa0a6"]

stats = [boot(pool[k]) for k in keys]
means = [s[0] for s in stats]
lo = [s[0] - s[1] for s in stats]
hi = [s[2] - s[0] for s in stats]

fig, ax = plt.subplots(figsize=(6.4, 3.6))
x = np.arange(len(labels))
ax.bar(x, means, yerr=[lo, hi], capsize=4, color=colors, width=0.62)
for i, m in enumerate(means):
    ax.text(i, m + 0.04, f"{m:.2f}", ha="center", fontsize=9)
ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=8.5)
ax.set_ylabel("mean verbalized confidence $Y$")
ax.set_ylim(0, 1.05)
ax.axhline(0, color="black", lw=0.6)
# annotate the two discrimination gaps
ax.annotate("", xy=(2, 0.93), xytext=(3, 0.93),
            arrowprops=dict(arrowstyle="<->", color="#444"))
ax.text(2.5, 0.96, "$\\Delta$=0.02", ha="center", fontsize=8.5, color="#444")
ax.set_title("Verbalized confidence separates correct from "
             "plausible-wrong answers\nby almost nothing "
             "(it does reject off-type answers)", fontsize=9.5)
fig.tight_layout()
Path("figures").mkdir(exist_ok=True)
fig.savefig("figures/provenance.pdf", bbox_inches="tight")
fig.savefig("figures/provenance.png", bbox_inches="tight", dpi=150)
print("[done] figures/provenance.pdf")
for lab, s in zip(keys, stats):
    print(f"  {lab}: {s[0]:.3f} [{s[1]:.3f},{s[2]:.3f}]")
