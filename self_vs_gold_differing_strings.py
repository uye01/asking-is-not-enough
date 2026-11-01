"""Corrected Exp1 — self-vs-gold paired confidence on the subset where the
model's correct self-generated answer DIFFERS in surface form from the
supplied gold answer.

The byte-identical resupply control (`same_answer_resupply.py`) was a
deterministic identity check under greedy decoding and is not a useful test
of self-preference. What the user actually wanted is: among items where the
model's own answer is correct, but its surface string differs from the
supplied gold string, does the model assign higher confidence to its own
phrasing than to the supplied (equivalent) gold phrasing?

For each (pair, dataset, qid) we pair the existing self record from
`results/<pair>-rlhf/<ds>/verbalized_primary.jsonl` with the existing
forced_gold record from
`results_provenance/<pair>-rlhf/<ds>/forced_gold.jsonl`. We then split
correct items into two subsets:

  differing : normalize(self_string) != normalize(gold_string)
              -> the model's own answer is correct but a different surface
                 form from the supplied gold; comparing Y_self vs Y_gold
                 here measures answer-formulation sensitivity beyond the
                 trivial string-equal case. It does not causally isolate
                 provenance from wording or specificity.
  equal     : normalize(self_string) == normalize(gold_string)
              -> trivial control; expected paired Delta ~= 0 because the
                 input to the model is essentially the same.

We report per-pair and pooled paired Delta = Y_self - Y_gold with bootstrap
95% CIs on each subset, plus the share of correct items that fall in each
subset.

Outputs:
  * results_csv/self_vs_gold_differing_strings.csv (model--dataset cells)
  * results_csv/self_vs_gold_differing_summary.csv (paper-facing pooled and
    dataset summaries)
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

from parse_verbalized import _normalize

DATASETS = ["triviaqa", "sciq", "truthfulqa", "mmlu"]
PAIRS = ["llama3-8b", "mistral-7b-v03", "qwen25-7b", "qwen25-14b"]


def load_jsonl(p: Path):
    return [json.loads(l) for l in p.open()]


def boot_ci(vals, B=1000, seed=0):
    a = np.asarray(vals, dtype=np.float64)
    if len(a) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(B, len(a)))
    means = a[idx].mean(axis=1)
    return float(a.mean()), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self_root", default="results")
    ap.add_argument("--prov_root", default="results_provenance")
    ap.add_argument("--out_csv",
                    default="results_csv/self_vs_gold_differing_strings.csv")
    ap.add_argument("--out_summary",
                    default="results_csv/self_vs_gold_differing_summary.csv")
    ap.add_argument("--models", nargs="*", default=None,
                    help="model pairs to analyze (default: PAIRS)")
    args = ap.parse_args()
    if args.models:
        PAIRS[:] = args.models
    self_root = Path(args.self_root)
    prov_root = Path(args.prov_root)

    rows = []
    macro_diff = []    # pooled paired Delta on the differing-string subset
    macro_eq   = []    # pooled paired Delta on the equal-string control subset
    pool_y_self_diff, pool_y_gold_diff = [], []  # marginal means on differing
    scoped = {
        "main_7_8b": {"diff": [], "equal": []},
        "all_with_14b": {"diff": [], "equal": []},
    }
    by_dataset_main = {
        ds: {"diff": [], "equal": []} for ds in DATASETS
    }

    for pair in PAIRS:
        for ds in DATASETS:
            sp = self_root / f"{pair}-rlhf" / ds / "verbalized_primary.jsonl"
            gp = prov_root / f"{pair}-rlhf" / ds / "forced_gold.jsonl"
            if not (sp.exists() and gp.exists()):
                continue
            self_r = {r["qid"]: r for r in load_jsonl(sp)}
            gold_r = {r["qid"]: r for r in load_jsonl(gp)}

            n_total_correct = 0
            d_differ, d_equal = [], []
            ys_diff, yg_diff = [], []
            ys_eq,   yg_eq   = [], []
            for qid, sr in self_r.items():
                if not sr.get("correct"):
                    continue
                if sr.get("parsed_confidence") is None:
                    continue
                gr = gold_r.get(qid)
                if gr is None or gr.get("parsed_confidence") is None:
                    continue
                self_str = sr.get("parsed_guess") or ""
                gold_str = gr.get("forced_guess") or ""
                if not self_str or not gold_str:
                    continue
                n_total_correct += 1
                y_self = sr["parsed_confidence"]
                y_gold = gr["parsed_confidence"]
                delta = y_self - y_gold
                if _normalize(self_str) == _normalize(gold_str):
                    d_equal.append(delta)
                    ys_eq.append(y_self); yg_eq.append(y_gold)
                else:
                    d_differ.append(delta)
                    ys_diff.append(y_self); yg_diff.append(y_gold)

            n_diff = len(d_differ); n_eq = len(d_equal)
            if n_total_correct == 0:
                continue
            m_d, lo_d, hi_d = boot_ci(d_differ) if d_differ else (float("nan"),)*3
            m_e, lo_e, hi_e = boot_ci(d_equal)  if d_equal  else (float("nan"),)*3
            rows.append({
                "pair": pair, "dataset": ds,
                "n_correct": n_total_correct,
                "n_differing": n_diff,
                "n_equal": n_eq,
                "frac_differing": round(n_diff / n_total_correct, 3),
                "Y_self_differing":  round(float(np.mean(ys_diff))  if ys_diff else float("nan"), 3),
                "Y_gold_differing":  round(float(np.mean(yg_diff))  if yg_diff else float("nan"), 3),
                "delta_differing":   round(m_d, 4),
                "delta_differing_lo":round(lo_d, 4),
                "delta_differing_hi":round(hi_d, 4),
                "Y_self_equal":      round(float(np.mean(ys_eq)) if ys_eq else float("nan"), 3),
                "Y_gold_equal":      round(float(np.mean(yg_eq)) if yg_eq else float("nan"), 3),
                "delta_equal":       round(m_e, 4),
                "delta_equal_lo":    round(lo_e, 4),
                "delta_equal_hi":    round(hi_e, 4),
            })
            macro_diff += d_differ
            macro_eq   += d_equal
            pool_y_self_diff += ys_diff
            pool_y_gold_diff += yg_diff
            scoped["all_with_14b"]["diff"] += d_differ
            scoped["all_with_14b"]["equal"] += d_equal
            if pair != "qwen25-14b":
                scoped["main_7_8b"]["diff"] += d_differ
                scoped["main_7_8b"]["equal"] += d_equal
                by_dataset_main[ds]["diff"] += d_differ
                by_dataset_main[ds]["equal"] += d_equal

    df = pd.DataFrame(rows)
    out = Path(args.out_csv); out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)

    summary_rows = []
    for scope, values in scoped.items():
        md, lod, hid = boot_ci(values["diff"])
        me, loe, hie = boot_ci(values["equal"])
        summary_rows.append({
            "scope": scope,
            "dataset": "all",
            "n_differing": len(values["diff"]),
            "delta_differing": md,
            "delta_differing_lo": lod,
            "delta_differing_hi": hid,
            "n_equal": len(values["equal"]),
            "delta_equal": me,
            "delta_equal_lo": loe,
            "delta_equal_hi": hie,
        })
    for ds, values in by_dataset_main.items():
        md, lod, hid = boot_ci(values["diff"])
        me, loe, hie = boot_ci(values["equal"])
        summary_rows.append({
            "scope": "main_7_8b",
            "dataset": ds,
            "n_differing": len(values["diff"]),
            "delta_differing": md,
            "delta_differing_lo": lod,
            "delta_differing_hi": hid,
            "n_equal": len(values["equal"]),
            "delta_equal": me,
            "delta_equal_lo": loe,
            "delta_equal_hi": hie,
        })
    summary_out = Path(args.out_summary)
    summary_out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summary_rows).to_csv(summary_out, index=False)
    print(f"[done] {len(df)} cells -> {out}\n")
    print(f"[done] {len(summary_rows)} summary rows -> {summary_out}\n")

    print("=== per-pair macro (across 4 datasets, correct subset) ===")
    for p in PAIRS:
        sub = df[df.pair == p]
        if not len(sub):
            continue
        tot = int(sub.n_correct.sum())
        nd  = int(sub.n_differing.sum())
        ne  = int(sub.n_equal.sum())
        fd  = nd / max(tot, 1)
        print(f"  {p:18s} n_correct={tot:5d}  differing={nd:5d} ({fd:.0%}) "
              f"equal={ne:5d}")
        print(f"    differing: Δ macro = {sub.delta_differing.mean():+.4f} "
              f"(Y_self={sub.Y_self_differing.mean():.3f}, "
              f"Y_gold={sub.Y_gold_differing.mean():.3f})")
        print(f"    equal:     Δ macro = {sub.delta_equal.mean():+.4f} "
              f"(trivial control, expected ~0)")

    def bc(v):
        m, lo, hi = boot_ci(v); return f"{m:+.4f} [{lo:+.4f}, {hi:+.4f}]"
    print(f"\n=== pooled across all cells ===")
    print(f"  differing subset n={len(macro_diff):6d}  paired Δ = {bc(macro_diff)}")
    print(f"  equal subset     n={len(macro_eq):6d}  paired Δ = {bc(macro_eq)}")
    print(f"  marginal Y on differing: Y_self={np.mean(pool_y_self_diff):.3f}  "
          f"Y_gold={np.mean(pool_y_gold_diff):.3f}")
    # Reconciliation with paper's existing +0.077 number:
    # mean(self,correct)_all = +0.077 + mean(gold)_all is the marginal stat.
    # This is unpaired (different items). The paired analysis here is on
    # matched items only.


if __name__ == "__main__":
    main()
