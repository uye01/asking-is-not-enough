"""Exp1 — same-answer resupply control (provenance/formulation vs content).

Compares the model's verbalized confidence on its OWN previously-authored
answer when:
  (1) self-original  : the answer and probability were generated together
                       (existing verbalized_primary.jsonl, parsed_confidence).
  (2) self-resupplied: the SAME answer string is re-inserted as the Guess:
                       prefill and the model generates only the Probability:
                       value (results_provenance/.../self_resupplied.jsonl,
                       parsed_confidence; self_original_confidence is stored
                       alongside for sanity).

Because the supplied guess string is byte-identical to the self-generated one,
any difference between (1) and (2) is attributable to *provenance / generation
mode* rather than answer content. A consistent drop in (2) would strengthen
the paper's claim that verbalized confidence is affected by who/how the
answer was produced, not just by what the answer is.

Per (pair, dataset) we report:
  - mean Y_self-original, Y_self-resupplied (overall, correct, wrong)
  - paired Delta = Y_self - Y_resupplied with bootstrap 95% CI
    (overall, correct subset, wrong subset)
  - fraction of items where resupplied confidence is lower / equal / higher
    than original

Output: results_csv/same_answer_resupply.csv (per-cell rows) and a printed
summary table with macro aggregates.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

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
    ap.add_argument("--prov_root", default="results_provenance")
    ap.add_argument("--out_csv", default="results_csv/same_answer_resupply.csv")
    ap.add_argument("--models", nargs="*", default=None,
                    help="model pairs to analyze (default: PAIRS)")
    args = ap.parse_args()
    if args.models:
        PAIRS[:] = args.models
    prov_root = Path(args.prov_root)

    rows = []
    macro_pool = {k: [] for k in
                  ["y_orig", "y_res", "delta_overall", "delta_correct", "delta_wrong"]}

    for pair in PAIRS:
        for ds in DATASETS:
            p = prov_root / f"{pair}-rlhf" / ds / "self_resupplied.jsonl"
            if not p.exists():
                continue
            recs = load_jsonl(p)
            # keep rows where BOTH original and resupplied confidence are present
            triples = [(r["self_original_confidence"], r["parsed_confidence"],
                        bool(r["forced_guess_correct"]))
                       for r in recs
                       if r.get("self_original_confidence") is not None
                       and r.get("parsed_confidence") is not None]
            if not triples:
                continue
            orig = np.array([t[0] for t in triples], dtype=np.float64)
            resup = np.array([t[1] for t in triples], dtype=np.float64)
            corr = np.array([t[2] for t in triples], dtype=bool)
            delta = orig - resup     # positive = original was higher (drop on resupply)

            def stat(vals):
                m, lo, hi = boot_ci(vals)
                return m, lo, hi

            n = len(triples)
            n_c = int(corr.sum())
            n_w = n - n_c
            row = {
                "pair": pair, "dataset": ds, "n": n,
                "n_correct": n_c, "n_wrong": n_w,
                "Y_self_orig":         round(float(orig.mean()), 3),
                "Y_self_resup":        round(float(resup.mean()), 3),
                "Y_self_orig_correct": round(float(orig[corr].mean())  if n_c else float("nan"), 3),
                "Y_self_resup_correct":round(float(resup[corr].mean()) if n_c else float("nan"), 3),
                "Y_self_orig_wrong":   round(float(orig[~corr].mean()) if n_w else float("nan"), 3),
                "Y_self_resup_wrong":  round(float(resup[~corr].mean())if n_w else float("nan"), 3),
            }
            d_all = stat(delta)
            d_c   = stat(delta[corr]) if n_c else (float("nan"),)*3
            d_w   = stat(delta[~corr]) if n_w else (float("nan"),)*3
            row.update({
                "delta_overall": round(d_all[0], 4),
                "delta_overall_lo": round(d_all[1], 4),
                "delta_overall_hi": round(d_all[2], 4),
                "delta_correct": round(d_c[0], 4),
                "delta_correct_lo": round(d_c[1], 4),
                "delta_correct_hi": round(d_c[2], 4),
                "delta_wrong":   round(d_w[0], 4),
                "delta_wrong_lo":round(d_w[1], 4),
                "delta_wrong_hi":round(d_w[2], 4),
                "frac_resup_lower":  round(float((resup < orig).mean()),  3),
                "frac_resup_equal":  round(float((resup == orig).mean()), 3),
                "frac_resup_higher": round(float((resup > orig).mean()),  3),
            })
            rows.append(row)
            macro_pool["y_orig"]        += orig.tolist()
            macro_pool["y_res"]         += resup.tolist()
            macro_pool["delta_overall"] += delta.tolist()
            macro_pool["delta_correct"] += delta[corr].tolist()
            macro_pool["delta_wrong"]   += delta[~corr].tolist()

    df = pd.DataFrame(rows)
    out = Path(args.out_csv); out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"[done] {len(df)} cells -> {out}\n")

    # per-pair macro
    print("=== per-pair macro (across 4 datasets) ===")
    for p in PAIRS:
        sub = df[df.pair == p]
        if not len(sub):
            continue
        m_orig = sub.Y_self_orig.mean()
        m_res  = sub.Y_self_resup.mean()
        m_d    = sub.delta_overall.mean()
        m_low  = sub.frac_resup_lower.mean()
        m_eq   = sub.frac_resup_equal.mean()
        m_hi   = sub.frac_resup_higher.mean()
        print(f"  {p:18s} Y_orig={m_orig:+.3f} Y_resup={m_res:+.3f} "
              f"Δ={m_d:+.4f} | resup vs orig: lower {m_low:.0%} / eq {m_eq:.0%} / higher {m_hi:.0%}")

    # global macro pooled across cells
    def bc(v): m, lo, hi = boot_ci(v); return f"{m:+.4f} [{lo:+.4f},{hi:+.4f}]"
    print(f"\n=== pooled macro (all cells, n={len(macro_pool['delta_overall'])}) ===")
    print(f"  Y_self_orig  mean={np.mean(macro_pool['y_orig']):+.3f}")
    print(f"  Y_self_resup mean={np.mean(macro_pool['y_res']):+.3f}")
    print(f"  Δ overall        = {bc(macro_pool['delta_overall'])}")
    print(f"  Δ (correct only) = {bc(macro_pool['delta_correct'])}")
    print(f"  Δ (wrong only)   = {bc(macro_pool['delta_wrong'])}")


if __name__ == "__main__":
    main()
