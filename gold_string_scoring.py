"""Score the canonical reference string in the same contexts as the answer.

A reimplementation that reads the token likelihood of the *reference* answer
instead of the model's own answer is measuring something else: the score then
refers to one string while the correctness label refers to another.  This
script measures that substitution directly, on the same items and retained
rows as the main paired analysis.

For each item we take the canonical reference (TriviaQA stores ``answer.value``
last in the local gold list; other datasets use the primary correct answer)
and teacher-force it in the bare assistant turn, after assistant-side
``Answer:``, and after ``Guess:``.  The verbalized score, the generated-answer
token score, and the label are carried over unchanged from the paired run.

Two readings are reported, and they are not the same claim:

* ECE against the generated answer's label.  This is what a reimplementation
  computes if it substitutes the scored string, and it is *not* a calibration
  result for either answer, because the score and the label refer to different
  strings.
* AUROC against the same label.  This one is interpretable without treating
  the score as a probability: it asks whether the likelihood the model assigns
  to the reference answer ranks its own correct answers above its incorrect
  ones.

Outputs per-item records plus per-cell and macro summaries with paired
bootstrap intervals.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

from ece import expected_calibration_error
from paired_context import (DATASETS, _assistant_side_answer_context,
                            _has_chat_template, _labeled_slot_target,
                            _load_jsonl, _natural_assistant_target,
                            _score_continuations)
from prompts import BARE_PROMPT, TIAN2023_VERBALIZED, format_prompt
from reproduce import MODEL_PAIRS, _load_model, _wrap_with_chat_template
from seeding import cell_seed

MAIN_PAIRS = ["llama3-8b", "mistral-7b-v03", "qwen25-7b"]
SCORING_PROTOCOL_VERSION = "canonical-gold-substitution-v1"


def canonical_reference(gold_answers: list[str], dataset: str) -> str:
    """TriviaQA keeps answer.value last; other datasets use the first entry."""
    golds = [g for g in gold_answers if g and g.strip()]
    if not golds:
        return ""
    return golds[-1].strip() if dataset == "triviaqa" else golds[0].strip()


def run_cell(model, tokenizer, source_path: Path, out_path: Path,
             dataset: str, batch_size: int) -> list[dict]:
    source = _load_jsonl(source_path)
    valid = [r for r in source if canonical_reference(r["gold_answers"], dataset)]
    chat = _has_chat_template(tokenizer)

    bare_ctx, answer_ctx, guess_ctx = [], [], []
    bare_tgt, labeled_tgt = [], []
    for rec in valid:
        gold = canonical_reference(rec["gold_answers"], dataset)
        bare_raw = format_prompt(BARE_PROMPT, rec["question"])
        verb_raw = format_prompt(TIAN2023_VERBALIZED, rec["question"])
        if chat:
            bare_ctx.append(_wrap_with_chat_template(tokenizer, bare_raw))
            answer_ctx.append(_assistant_side_answer_context(tokenizer, bare_raw))
            guess_ctx.append(_wrap_with_chat_template(tokenizer, verb_raw) + "Guess:")
            bare_tgt.append(_natural_assistant_target(gold))
        else:
            bare_ctx.append(bare_raw)
            answer_ctx.append(bare_raw)
            guess_ctx.append(verb_raw + "\nGuess:")
            bare_tgt.append(_labeled_slot_target(gold))
        labeled_tgt.append(_labeled_slot_target(gold))

    gb, fb, _ = _score_continuations(model, tokenizer, bare_ctx, bare_tgt,
                                     batch_size=batch_size,
                                     context_special_tokens=not chat)
    ga, fa, _ = _score_continuations(model, tokenizer, answer_ctx, labeled_tgt,
                                     batch_size=batch_size,
                                     context_special_tokens=not chat)
    gg, fg, _ = _score_continuations(model, tokenizer, guess_ctx, labeled_tgt,
                                     batch_size=batch_size,
                                     context_special_tokens=not chat)

    out = []
    for rec, b, a, g, b1, a1, g1 in zip(valid, gb, ga, gg, fb, fa, fg):
        out.append({
            "qid": rec["qid"],
            "scoring_protocol_version": SCORING_PROTOCOL_VERSION,
            "parsed_guess": rec["parsed_guess"],
            "gold_text": canonical_reference(rec["gold_answers"], dataset),
            "gold_equals_answer": (
                canonical_reference(rec["gold_answers"], dataset).lower()
                == rec["parsed_guess"].strip().lower()
            ),
            "correct": bool(rec["correct"]),
            "verb": rec["parsed_confidence"],
            "tspan_generated_bare": rec["tspan_bare_same_answer"],
            "tspan_generated_answer_slot": rec["tspan_bare_assistant_slot_same_answer"],
            "tspan_generated_prompt": rec["tspan_prefix_same_answer"],
            "tspan_gold_bare": b,
            "tspan_gold_answer_slot": a,
            "tspan_gold_prompt": g,
            "tfirst_generated_bare": rec["tfirst_bare_same_answer"],
            "tfirst_generated_answer_slot": rec["tfirst_bare_assistant_slot_same_answer"],
            "tfirst_generated_prompt": rec["tfirst_prefix_same_answer"],
            "tfirst_gold_bare": b1,
            "tfirst_gold_answer_slot": a1,
            "tfirst_gold_prompt": g1,
        })
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for rec in out:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return out


SCORES = {
    "verb": "verb",
    "gen_bare": "tspan_generated_bare",
    "gen_answer_slot": "tspan_generated_answer_slot",
    "gen_prompt": "tspan_generated_prompt",
    "gold_bare": "tspan_gold_bare",
    "gold_answer_slot": "tspan_gold_answer_slot",
    "gold_prompt": "tspan_gold_prompt",
    "gen_first_bare": "tfirst_generated_bare",
    "gen_first_answer_slot": "tfirst_generated_answer_slot",
    "gen_first_prompt": "tfirst_generated_prompt",
    "gold_first_bare": "tfirst_gold_bare",
    "gold_first_answer_slot": "tfirst_gold_answer_slot",
    "gold_first_prompt": "tfirst_gold_prompt",
}


def _point(df: pd.DataFrame) -> dict:
    y = df.correct.to_numpy().astype(int)
    out = {"n": int(len(df)), "accuracy": float(y.mean()),
           "gold_equals_answer_rate": float(df.gold_equals_answer.mean())}
    for name, col in SCORES.items():
        s = df[col].to_numpy(dtype=float)
        out[f"mean_{name}"] = float(s.mean())
        out[f"ece_{name}"] = float(expected_calibration_error(s, y, num_bins=10))
        out[f"auroc_{name}"] = (float(roc_auc_score(y, s))
                                if len(np.unique(y)) > 1 else float("nan"))
    for name in [k for k in SCORES if k != "verb"]:
        out[f"g_{name}"] = out["ece_verb"] - out[f"ece_{name}"]
        out[f"g_{name}_auroc"] = out["auroc_verb"] - out[f"auroc_{name}"]
    return out


def _bootstrap(df: pd.DataFrame, B: int, seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    keys = [f"g_{n}" for n in ("gen_bare", "gold_bare", "gold_answer_slot",
                               "gold_prompt")]
    keys += [f"{k}_auroc" for k in keys]
    keys += ["auroc_gold_bare", "auroc_gen_bare", "auroc_verb"]
    out = {k: np.empty(B) for k in keys}
    n = len(df)
    for b in range(B):
        s = _point(df.iloc[rng.integers(0, n, n)])
        for k in keys:
            out[k][b] = s[k]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--paired_root", type=Path,
                    default=Path("results_paired_context"))
    ap.add_argument("--out_root", type=Path, default=Path("results_gold_string"))
    ap.add_argument("--out_cells", type=Path,
                    default=Path("results_csv/gold_string_cells.csv"))
    ap.add_argument("--out_macro", type=Path,
                    default=Path("results_csv/gold_string_macro.csv"))
    ap.add_argument("--model_pairs", nargs="*", default=MAIN_PAIRS)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--B", type=int, default=1000)
    ap.add_argument("--cell_seeds", action="store_true",
                    help="Seed each cell's bootstrap from its identity "
                         "(model, dataset) instead of its iteration order.")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--summarize_only", action="store_true")
    ap.add_argument("--skip_summary", action="store_true")
    ap.add_argument("--summary_models", nargs="*", default=None,
                    help="model pairs pooled in the summary (default: MAIN_PAIRS)")
    args = ap.parse_args()
    summary_models = list(args.summary_models or MAIN_PAIRS)

    if not args.summarize_only:
        for pair in args.model_pairs:
            tag = f"{pair}-rlhf"
            pending = [(d, args.paired_root / tag / d / "paired_context.jsonl",
                        args.out_root / tag / d / "gold_string.jsonl")
                       for d in DATASETS]
            pending = [(d, s, t) for d, s, t in pending if s.exists()]
            if not pending:
                continue
            print(f"[load] {MODEL_PAIRS[pair]['rlhf']}")
            tokenizer, model = _load_model(MODEL_PAIRS[pair]["rlhf"])
            for dataset, src, dst in pending:
                print(f"[score] {tag}/{dataset}")
                run_cell(model, tokenizer, src, dst, dataset,
                         batch_size=args.batch_size)
            del model
            torch.cuda.empty_cache()

    if args.skip_summary:
        print("[done] scoring only")
        return

    rows, boots = [], []
    for i, pair in enumerate(summary_models):
        for j, dataset in enumerate(DATASETS):
            path = args.out_root / f"{pair}-rlhf" / dataset / "gold_string.jsonl"
            if not path.exists():
                continue
            df = pd.DataFrame(_load_jsonl(path))
            point = _point(df)
            boot = _bootstrap(df, B=args.B, seed=(
                cell_seed(args.seed, pair, dataset) if args.cell_seeds
                else args.seed + 100 * i + j
            ))
            rows.append({"model_pair": pair, "dataset": dataset, **point,
                         **{f"{k}_ci_lo": float(np.percentile(v, 2.5))
                            for k, v in boot.items()},
                         **{f"{k}_ci_hi": float(np.percentile(v, 97.5))
                            for k, v in boot.items()}})
            boots.append(boot)

    cells = pd.DataFrame(rows)
    if len(cells) != 4 * len(summary_models):
        raise RuntimeError(
            f"expected {4 * len(summary_models)} cells, found {len(cells)}")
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
    eps = 1e-12
    macro["ece_substitution_sign_flips"] = int(np.sum(
        np.sign(cells.g_gen_bare.to_numpy() + eps)
        != np.sign(cells.g_gold_bare.to_numpy() + eps)))
    macro["auroc_substitution_sign_flips"] = int(np.sum(
        np.sign(cells.g_gen_bare_auroc.to_numpy() + eps)
        != np.sign(cells.g_gold_bare_auroc.to_numpy() + eps)))
    pd.DataFrame([macro]).to_csv(args.out_macro, index=False)
    print(f"[done] {args.out_cells} | {args.out_macro}")


if __name__ == "__main__":
    main()
