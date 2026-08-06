"""P1.3 (paper_v5) — scorer-sensitivity check.

LEGACY (pre-revision).  Retained for provenance only.  It reports a composite "bin-free" ECE that averages KDE-ECE, KS-calibration, and smoothed ECE into one scalar.  The revised paper does not use that composite: it reports the three estimators separately.  No reported number comes from this script.

The main results score correctness with a lenient rule: normalized exact
match OR two-way substring containment (parse_verbalized.answer_correct).
A reviewer may worry the two-way substring rule over-credits answers.

This script re-derives the `correct` label under the STRICTER
normalized-exact-match-only rule (drop the substring branch) and
recomputes, per cell, the verbalized-vs-token gaps g_A (bare prefix) and
g_B (verbalized prefix), so we can report whether the Instruct macro
g_A and the prefix shift g_A-g_B survive a stricter scorer.

Offline: uses the stored `parsed_guess` + `gold_answers`; no GPU, no
model reload.

Usage: python scorer_sensitivity.py [--results_root results]
       [--out_csv results_csv/scorer_sensitivity.csv]
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from analyze import load_records, parse_cell_path
from ece import expected_calibration_error as ece10
from ece import kde_ece, ks_calibration, smoothed_ece
from parse_verbalized import _normalize

DATASETS = ["triviaqa", "sciq", "truthfulqa", "mmlu"]


def strict_correct(guess, gold_answers) -> bool:
    """Normalized EXACT match only — no substring containment."""
    if not isinstance(guess, str) or not guess:
        return False
    if gold_answers is None or not hasattr(gold_answers, "__iter__"):
        return False
    g = _normalize(guess)
    if not g:
        return False
    for gold in gold_answers:
        if not isinstance(gold, str):
            continue
        a = _normalize(gold)
        if a and g == a:
            return True
    return False


def _strict_labels(df: pd.DataFrame) -> np.ndarray:
    return df.apply(
        lambda r: int(strict_correct(r.get("parsed_guess"),
                                     r.get("gold_answers"))),
        axis=1).to_numpy()


def _ece(df: pd.DataFrame, conf_col: str, label_col: str) -> float:
    sub = df.dropna(subset=[conf_col])
    if len(sub) == 0:
        return float("nan")
    return ece10(sub[conf_col].to_numpy(dtype=np.float64),
                 sub[label_col].to_numpy(dtype=int), num_bins=10)


def _ece_robust(df: pd.DataFrame, conf_col: str, label_col: str) -> float:
    """Bin-free estimator: mean of KDE-ECE, KS-calibration, smoothed ECE."""
    sub = df.dropna(subset=[conf_col])
    if len(sub) == 0:
        return float("nan")
    c = sub[conf_col].to_numpy(dtype=np.float64)
    y = sub[label_col].to_numpy(dtype=int)
    vals = [v for v in (kde_ece(c, y, bandwidth=0.05),
                        ks_calibration(c, y), smoothed_ece(c, y))
            if not np.isnan(v)]
    return float(np.mean(vals)) if vals else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_root", default="results")
    ap.add_argument("--out_csv", default="results_csv/scorer_sensitivity.csv")
    args = ap.parse_args()
    root = Path(args.results_root)

    rows = []
    for tag_dir in sorted(root.glob("*-*")):
        if not tag_dir.is_dir():
            continue
        for ds in DATASETS:
            bare_p = tag_dir / ds / "bare.jsonl"
            verb_p = tag_dir / ds / "verbalized_primary.jsonl"
            if not (bare_p.exists() and verb_p.exists()):
                continue
            meta = parse_cell_path(bare_p)
            bare = load_records(bare_p)
            verb = load_records(verb_p)
            # strict re-score
            bare["correct_strict"] = _strict_labels(bare)
            verb["correct_strict"] = _strict_labels(verb)
            bare["correct_len"] = bare["correct"].astype(int)
            verb["correct_len"] = verb["correct"].astype(int)
            r = {"model_pair": meta["model_pair"], "variant": meta["variant"],
                 "dataset": ds}
            for tag, lab in [("len", "correct_len"), ("strict", "correct_strict")]:
                e_verb = _ece(verb, "parsed_confidence", lab)
                e_bareT1 = _ece(bare, "t1_answer_substring_prob", lab)
                e_verbT1 = _ece(verb, "t1_answer_substring_prob", lab)
                e_verb_rob = _ece_robust(verb, "parsed_confidence", lab)
                e_bareT1_rob = _ece_robust(bare, "t1_answer_substring_prob", lab)
                r[f"gA_{tag}"] = e_verb - e_bareT1
                r[f"gB_{tag}"] = e_verb - e_verbT1
                r[f"gC_{tag}"] = e_verb_rob - e_bareT1_rob
                r[f"prefix_shift_{tag}"] = (e_verb - e_bareT1) - (e_verb - e_verbT1)
                r[f"estimator_shift_{tag}"] = (e_verb - e_bareT1) - (e_verb_rob - e_bareT1_rob)
            r["acc_len"] = float(verb["correct_len"].mean())
            r["acc_strict"] = float(verb["correct_strict"].mean())
            rows.append(r)
            print(f"[done] {meta['model_pair']}-{meta['variant']}/{ds}: "
                  f"gA {r['gA_len']:+.3f}->{r['gA_strict']:+.3f}  "
                  f"prefix {r['prefix_shift_len']:+.3f}->{r['prefix_shift_strict']:+.3f}")

    df = pd.DataFrame(rows)
    out = Path(args.out_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"\n[done] {len(df)} cells -> {out}")

    ins = df[df.variant == "rlhf"]
    print(f"\n=== Instruct (n={len(ins)}) macro — lenient vs strict-exact scorer ===")
    print(f"  macro g_A          : {ins.gA_len.mean():+.4f}  ->  {ins.gA_strict.mean():+.4f}")
    print(f"  macro prefix shift : {ins.prefix_shift_len.mean():+.4f}  ->  "
          f"{ins.prefix_shift_strict.mean():+.4f}")
    print(f"  macro estimator shift: {ins.estimator_shift_len.mean():+.4f}  ->  "
          f"{ins.estimator_shift_strict.mean():+.4f}")
    print(f"  mean |g_A change|  : {(ins.gA_strict-ins.gA_len).abs().mean():.4f}")
    print(f"  |prefix shift| >> |estimator shift| under strict: "
          f"{ins.prefix_shift_strict.abs().mean():.4f} vs "
          f"{ins.estimator_shift_strict.abs().mean():.4f}")


if __name__ == "__main__":
    main()
