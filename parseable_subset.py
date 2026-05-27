"""Exp5 — Parseable-subset matched analysis (base models, no re-inference).

On base models the verbalized parser succeeds on only a subset of
samples, so the paper's verbalized metric uses that parseable subset
while the bare-token metric uses the full sample. This script makes the
comparison like-for-like by also restricting the bare-token metric to
the verbalized-parseable qids.

Per base (model_pair, dataset) cell:
  ece_tok_full   = ECE(P(model-generated answer), correct) on all bare rows
  ece_tok_subset = ECE(P(model-generated answer), correct) on bare rows whose qid is
                   verbalized-parseable
  ece_verb       = ECE(parsed_confidence, correct) on parseable rows
  g_full   = ece_verb - ece_tok_full     (paper's reported base gap)
  g_subset = ece_verb - ece_tok_subset   (like-for-like)
Reports parse_rate and whether the sign/size of the gap survives
subset matching.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from ece import expected_calibration_error as ece10

RESULTS = Path("results")
PAIRS = ["llama3-8b", "mistral-7b-v03", "qwen25-7b"]
DATASETS = ["triviaqa", "sciq", "truthfulqa", "mmlu"]


def load(p):
    return [json.loads(l) for l in p.open()]


def main():
    rows = []
    for pair in PAIRS:
        for ds in DATASETS:
            bp = RESULTS / f"{pair}-base" / ds / "bare.jsonl"
            vp = RESULTS / f"{pair}-base" / ds / "verbalized_primary.jsonl"
            if not bp.exists() or not vp.exists():
                continue
            bare = load(bp)
            verb = load(vp)
            parse_qids = {r["qid"] for r in verb
                          if r.get("parsed_confidence") is not None}
            n_verb_total = len(verb)
            parse_rate = len(parse_qids) / n_verb_total if n_verb_total else np.nan

            full = np.array([[r["t1_answer_substring_prob"], 1 if r["correct"] else 0]
                             for r in bare
                             if r.get("t1_answer_substring_prob") is not None], float)
            sub = np.array([[r["t1_answer_substring_prob"], 1 if r["correct"] else 0]
                            for r in bare
                            if r.get("t1_answer_substring_prob") is not None
                            and r["qid"] in parse_qids], float)
            vv = np.array([[r["parsed_confidence"], 1 if r["correct"] else 0]
                           for r in verb
                           if r.get("parsed_confidence") is not None], float)
            if len(full) == 0 or len(sub) == 0 or len(vv) == 0:
                continue
            e_full = ece10(full[:, 0], full[:, 1], num_bins=10)
            e_sub = ece10(sub[:, 0], sub[:, 1], num_bins=10)
            e_verb = ece10(vv[:, 0], vv[:, 1], num_bins=10)
            rows.append({
                "model_pair": pair, "dataset": ds,
                "parse_rate": round(parse_rate, 3),
                "n_full": int(len(full)), "n_subset": int(len(sub)),
                "ece_tok_full": e_full, "ece_tok_subset": e_sub,
                "ece_verb": e_verb,
                "g_full": e_verb - e_full,
                "g_subset": e_verb - e_sub,
                "sign_flips": bool(np.sign(e_verb - e_full)
                                   != np.sign(e_verb - e_sub)),
            })
            print(f"[done] {pair}-base/{ds}: parse={parse_rate:.2f} "
                  f"tok_full={e_full:.3f} tok_sub={e_sub:.3f} "
                  f"g_full={rows[-1]['g_full']:+.3f} "
                  f"g_sub={rows[-1]['g_subset']:+.3f} "
                  f"flip={rows[-1]['sign_flips']}")

    df = pd.DataFrame(rows)
    out = Path("results_csv/parseable_subset_matched.csv")
    df.to_csv(out, index=False)
    if len(df):
        nf = int(df["sign_flips"].sum())
        d_tok = (df["ece_tok_subset"] - df["ece_tok_full"]).abs().mean()
        print(f"\n[done] {len(df)} base cells -> {out}")
        print(f"  mean |ece_tok_subset - ece_tok_full| = {d_tok:.4f}")
        print(f"  sign of gap flips after subset matching in {nf}/{len(df)} cells")
        low = df[df.parse_rate < 0.6]
        if len(low):
            print(f"  low-parse (<0.6) cells: {len(low)}; "
                  f"mean g_full={low.g_full.mean():+.3f} "
                  f"g_subset={low.g_subset.mean():+.3f}")


if __name__ == "__main__":
    main()
