"""Answer origin x scoring slot interaction on matched items.

The main analysis scores the prompted-origin answer in a bare context, so a
reader can object that the bare score is deflated simply because that answer
was produced under a different prompt.  This script measures that objection
directly.

For every item present in both the main paired run and the format-matched
reciprocal run we have two answers for the same question:

* ``a_i`` generated with the confidence prompt (prompted origin), and
* ``b_i`` generated with the probability-free short-answer prompt (bare
  origin),

each scored in the same two positions (bare assistant turn, assistant-side
``Guess:``).  The 2x2 identifies whether a slot rewards answers that were
generated in it:

    origin advantage in slot S = mean T_span(a | S) - mean T_span(b | S)
    interaction                = advantage(Guess) - advantage(bare)

Items whose two answers are the same string are a mechanical zero control:
identical target text in an identical context must give the same score.

Outputs per-cell and macro CSV summaries with paired bootstrap intervals.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from seeding import cell_seed

DATASETS = ["triviaqa", "sciq", "truthfulqa", "mmlu"]
MODEL_PAIRS = ["llama3-8b", "mistral-7b-v03", "qwen25-7b"]
ZERO_CONTROL_TOL = 0.02


def _load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _matched_frame(main_path: Path, recip_path: Path) -> pd.DataFrame:
    main = {r["qid"]: r for r in _load_jsonl(main_path)}
    recip = {r["qid"]: r for r in _load_jsonl(recip_path)}
    rows = []
    for qid in main.keys() & recip.keys():
        a, b = main[qid], recip[qid]
        rows.append({
            "qid": qid,
            "a_bare": a["tspan_bare_same_answer"],
            "a_guess": a["tspan_prefix_same_answer"],
            "b_bare": b["tspan_bare_same_answer"],
            "b_guess": b["tspan_prompted_same_answer"],
            "same_string": a["parsed_guess"].strip() == b["parsed_guess"].strip(),
        })
    return pd.DataFrame(rows).sort_values("qid").reset_index(drop=True)


def _stats(df: pd.DataFrame) -> dict:
    """Origin advantages and their interaction, on all rows and on the
    subset whose two answers differ."""
    out = {}
    for tag, sub in (("all", df), ("diff", df[~df.same_string])):
        if len(sub) == 0:
            out.update({f"{tag}_{k}": np.nan for k in
                        ("bare_adv", "guess_adv", "interaction")})
            continue
        bare = sub.a_bare.mean() - sub.b_bare.mean()
        guess = sub.a_guess.mean() - sub.b_guess.mean()
        out[f"{tag}_bare_adv"] = float(bare)
        out[f"{tag}_guess_adv"] = float(guess)
        out[f"{tag}_interaction"] = float(guess - bare)
    return out


def _bootstrap(df: pd.DataFrame, B: int, seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    keys = ("all_bare_adv", "all_guess_adv", "all_interaction",
            "diff_bare_adv", "diff_guess_adv", "diff_interaction")
    out = {k: np.empty(B) for k in keys}
    n = len(df)
    for b in range(B):
        idx = rng.integers(0, n, n)
        s = _stats(df.iloc[idx])
        for k in keys:
            out[k][b] = s[k]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--main_root", type=Path,
                    default=Path("results_paired_context"))
    ap.add_argument("--recip_root", type=Path,
                    default=Path("results_reciprocal_control_short"))
    ap.add_argument("--out_cells", type=Path,
                    default=Path("results_csv/origin_slot_cells.csv"))
    ap.add_argument("--out_macro", type=Path,
                    default=Path("results_csv/origin_slot_macro.csv"))
    ap.add_argument("--B", type=int, default=10_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cell_seeds", action="store_true",
                    help="Seed each cell's bootstrap from its identity "
                         "(model, dataset) instead of its iteration order.")
    ap.add_argument("--models", nargs="*", default=None,
                    help="model pairs to analyze (default: MODEL_PAIRS)")
    args = ap.parse_args()
    if args.models:
        MODEL_PAIRS[:] = args.models

    rows, boots = [], []
    for i, pair in enumerate(MODEL_PAIRS):
        for j, dataset in enumerate(DATASETS):
            tag = f"{pair}-rlhf"
            main_path = args.main_root / tag / dataset / "paired_context.jsonl"
            recip_path = args.recip_root / tag / dataset / "reciprocal_control.jsonl"
            df = _matched_frame(main_path, recip_path)

            control = df[df.same_string]
            residual = float((control.a_guess - control.b_guess).abs().max())
            if residual > ZERO_CONTROL_TOL:
                raise RuntimeError(
                    f"identical-string zero control failed for {tag}/{dataset}: "
                    f"max |difference| = {residual:.4f}"
                )

            point = _stats(df)
            boot = _bootstrap(df, B=args.B, seed=(
                cell_seed(args.seed, pair, dataset) if args.cell_seeds
                else args.seed + 100 * i + j
            ))
            rows.append({
                "model_pair": pair,
                "dataset": dataset,
                "n_matched": int(len(df)),
                "n_same_string": int(len(control)),
                "n_diff_string": int((~df.same_string).sum()),
                "zero_control_max_abs": residual,
                "mean_a_bare": float(df.a_bare.mean()),
                "mean_b_bare": float(df.b_bare.mean()),
                "mean_a_guess": float(df.a_guess.mean()),
                "mean_b_guess": float(df.b_guess.mean()),
                **point,
                **{f"{k}_ci_lo": float(np.percentile(v, 2.5))
                   for k, v in boot.items()},
                **{f"{k}_ci_hi": float(np.percentile(v, 97.5))
                   for k, v in boot.items()},
            })
            boots.append(boot)
            print(f"[cell] {pair}/{dataset}: n={len(df)} "
                  f"bare_adv={point['all_bare_adv']:+.3f} "
                  f"guess_adv={point['all_guess_adv']:+.3f} "
                  f"interaction={point['all_interaction']:+.3f}")

    cells = pd.DataFrame(rows)
    args.out_cells.parent.mkdir(parents=True, exist_ok=True)
    cells.to_csv(args.out_cells, index=False)

    macro = {"n_cells": int(len(cells))}
    for col in cells.select_dtypes(include=[np.number]).columns:
        if col.endswith("_ci_lo") or col.endswith("_ci_hi"):
            continue
        macro[col] = float(cells[col].mean())
    for key in boots[0]:
        arr = np.mean(np.stack([b[key] for b in boots], axis=0), axis=0)
        macro[f"{key}_ci_lo"] = float(np.percentile(arr, 2.5))
        macro[f"{key}_ci_hi"] = float(np.percentile(arr, 97.5))
    pd.DataFrame([macro]).to_csv(args.out_macro, index=False)
    print(f"[done] {args.out_cells} | {args.out_macro}")


if __name__ == "__main__":
    main()
