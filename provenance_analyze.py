"""Analyze the answer-provenance experiment (provenance.py output).

Verbalized confidence Y by what fills the "Guess:" slot and how:

  self / correct      model's own guess, scored correct   (verbalized_primary.jsonl)
  self / wrong        model's own guess, scored wrong      (verbalized_primary.jsonl)
  forced_gold         gold answer supplied                 (correct by construction)
  forced_distractor   a wrong answer supplied              (incorrect by construction)
    - cross-model     another model's wrong guess (plausible, hard)
    - mismatched_gold another question's gold  (off-type, easy -- sanity floor)

A faithful "P(guess correct)" estimator must (N2) rank a correct guess above a
*plausible* wrong one, and (N1) not depend on the guess's provenance. We split
the distractor by source because off-type distractors are trivially rejected
and would inflate apparent discrimination.

Output: results_csv/provenance_summary.csv  + printed report.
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
    return [json.loads(l) for l in p.open()] if p.exists() else []


def boot_ci(vals, B=1000, seed=0):
    """Mean and 95% bootstrap CI of a 1-D sample (resample items)."""
    vals = np.asarray([v for v in vals if v is not None], float)
    if len(vals) == 0:
        return (np.nan, np.nan, np.nan, 0)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(vals), size=(B, len(vals)))
    means = vals[idx].mean(axis=1)
    return (float(vals.mean()), float(np.percentile(means, 2.5)),
            float(np.percentile(means, 97.5)), len(vals))


def mean(x):
    return float(np.mean(x)) if len(x) else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self_root", default="results")
    ap.add_argument("--prov_root", default="results_provenance")
    ap.add_argument("--out_csv", default="results_csv/provenance_summary.csv")
    ap.add_argument("--models", nargs="*", default=None,
                    help="model pairs to analyze (default: PAIRS)")
    args = ap.parse_args()
    if args.models:
        PAIRS[:] = args.models
    self_root, prov_root = Path(args.self_root), Path(args.prov_root)

    rows = []
    pool = {k: [] for k in ["self_c", "self_w", "gold", "dist_cm", "dist_mm",
                            "gmd_cm", "headline", "gold_le_self", "gold_lt_dist"]}

    for pair in PAIRS:
        for ds in DATASETS:
            selfr = {r["qid"]: r for r in load_jsonl(
                self_root / f"{pair}-rlhf" / ds / "verbalized_primary.jsonl")}
            goldr = {r["qid"]: r for r in load_jsonl(
                prov_root / f"{pair}-rlhf" / ds / "forced_gold.jsonl")}
            distr = {r["qid"]: r for r in load_jsonl(
                prov_root / f"{pair}-rlhf" / ds / "forced_distractor.jsonl")}
            if not (selfr and goldr and distr):
                continue

            self_c = [r["parsed_confidence"] for r in selfr.values()
                      if r.get("parsed_confidence") is not None and r["correct"]]
            self_w = [r["parsed_confidence"] for r in selfr.values()
                      if r.get("parsed_confidence") is not None and not r["correct"]]
            gold = [r["parsed_confidence"] for r in goldr.values()
                    if r.get("parsed_confidence") is not None]
            dist_cm = [r["parsed_confidence"] for r in distr.values()
                       if r.get("parsed_confidence") is not None
                       and r["distractor_source"] != "mismatched_gold"]
            dist_mm = [r["parsed_confidence"] for r in distr.values()
                       if r.get("parsed_confidence") is not None
                       and r["distractor_source"] == "mismatched_gold"]
            # paired gold - distractor on cross-model distractors (fair N2 test)
            gmd_cm = [goldr[q]["parsed_confidence"] - distr[q]["parsed_confidence"]
                      for q in goldr if q in distr
                      and distr[q]["distractor_source"] != "mismatched_gold"
                      and goldr[q]["parsed_confidence"] is not None
                      and distr[q]["parsed_confidence"] is not None]
            # headline: wrong-subset paired (forced_gold - Y_self)
            headline, gold_le_self = [], []
            for q, s in selfr.items():
                if s["correct"] or s.get("parsed_confidence") is None:
                    continue
                if q not in goldr or goldr[q]["parsed_confidence"] is None:
                    continue
                headline.append(goldr[q]["parsed_confidence"] - s["parsed_confidence"])
                gold_le_self.append(int(goldr[q]["parsed_confidence"]
                                        <= s["parsed_confidence"]))
            # inversion: forced_gold < forced_distractor (rates a wrong answer above truth)
            gold_lt_dist = [int(goldr[q]["parsed_confidence"] < distr[q]["parsed_confidence"])
                            for q in goldr if q in distr
                            and goldr[q]["parsed_confidence"] is not None
                            and distr[q]["parsed_confidence"] is not None]

            n_self = len(self_c) + len(self_w)
            rows.append({
                "pair": pair, "dataset": ds, "acc": round(len(self_c) / max(n_self, 1), 3),
                "Y_self_correct": round(mean(self_c), 3),
                "Y_self_wrong": round(mean(self_w), 3),
                "Y_gold": round(mean(gold), 3),
                "Y_dist_plausible": round(mean(dist_cm), 3),
                "Y_dist_offtype": round(mean(dist_mm), 3),
                "discrim_self": round(mean(self_c) - mean(self_w), 3),
                "discrim_supplied_plausible": round(mean(gmd_cm), 3),
                "headline_gold-self_on_wrong": round(mean(headline), 3),
                "frac_gold<=self_on_wrong": round(mean(gold_le_self), 3),
                "frac_gold<dist": round(mean(gold_lt_dist), 3),
                "n_self": n_self, "n_dist_plausible": len(dist_cm),
            })
            for k, v in [("self_c", self_c), ("self_w", self_w), ("gold", gold),
                         ("dist_cm", dist_cm), ("dist_mm", dist_mm), ("gmd_cm", gmd_cm),
                         ("headline", headline), ("gold_le_self", gold_le_self),
                         ("gold_lt_dist", gold_lt_dist)]:
                pool[k] += v

    if not rows:
        print("[error] no cells found")
        return

    df = pd.DataFrame(rows)
    out = Path(args.out_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    pd.set_option("display.width", 240)
    print("=== Per-cell ===")
    print(df.to_string(index=False))

    sc, sw = boot_ci(pool["self_c"]), boot_ci(pool["self_w"])
    go = boot_ci(pool["gold"])
    dcm, dmm = boot_ci(pool["dist_cm"]), boot_ci(pool["dist_mm"])
    gmd = boot_ci(pool["gmd_cm"])
    hl = boot_ci(pool["headline"])

    def f(t):
        return f"{t[0]:+.3f} [{t[1]:+.3f},{t[2]:+.3f}] (n={t[3]})"

    print("\n=== Pooled — mean verbalized confidence Y (95% bootstrap CI) ===")
    print(f"  self,  correct guess                 {f(sc)}")
    print(f"  self,  wrong guess                   {f(sw)}")
    print(f"  forced_gold (supplied correct)       {f(go)}")
    print(f"  forced_distractor, plausible (xmodel){f(dcm)}")
    print(f"  forced_distractor, off-type (sanity) {f(dmm)}")
    print("\n=== Diagnostics ===")
    print(f"  N2 discrimination, self      Y(correct)-Y(wrong)  = {sc[0]-sw[0]:+.3f}")
    print(f"  N2 discrimination, supplied  Y(gold)-Y(plausible) = {f(gmd)}  (paired, fair test)")
    print(f"  N2 sanity floor              Y(gold)-Y(off-type)  = {go[0]-dmm[0]:+.3f}")
    print(f"  N1 provenance gap, correct   Y_self-Y_gold        = {sc[0]-go[0]:+.3f}")
    print(f"  N1 provenance gap, wrong     Y_self-Y_plausible   = {sw[0]-dcm[0]:+.3f}")
    print(f"\n  HEADLINE (wrong-subset, paired): supplying the correct answer")
    print(f"  changes Y by {f(hl)}")
    print(f"  forced_gold <= Y_self  in {boot_ci(pool['gold_le_self'])[0]:.1%} of wrong-subset questions")
    print(f"  forced_gold <  forced_distractor in {boot_ci(pool['gold_lt_dist'])[0]:.1%} "
          f"of all questions (rates a wrong answer above the truth)")


if __name__ == "__main__":
    main()
