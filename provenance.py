"""Answer-provenance experiment — verbalized confidence vs. answer source.

Replaces the earlier generated-vs-gold scoring check as a main result. Tests whether the
verbalized confidence Y the model reports depends on WHO produced the guess
in the "Guess:" slot, rather than only on whether that guess is correct.

Verbalized confidence is elicited as "the probability that the guess is
correct" -- a function of (question, guess) only. A faithful estimator must
therefore (N1) be invariant to the guess's provenance and (N2) rank a correct
guess above an incorrect one. We fill the Guess: slot three ways and let the
model generate only the Probability: value:

  self              model's own guess      (existing verbalized_primary.jsonl)
  forced_gold       gold answer supplied    -> correct   by construction
  forced_distractor a wrong answer supplied -> incorrect by construction

The distractor is another model's wrong guess for the same question
(plausible, externally sourced; falls back to a mismatched gold answer).

Output: results_provenance/<pair>-<variant>/<dataset>/<condition>.jsonl
Usage:  python provenance.py --variants rlhf                          (full)
        python provenance.py --variants rlhf --model_pairs llama3-8b \\
                             --datasets sciq --limit 8                (smoke)
"""
from __future__ import annotations

import argparse
import gc
import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from tqdm import tqdm

from reproduce import MODEL_PAIRS, _load_model, _wrap_with_chat_template, _generate
from prompts import TIAN2023_VERBALIZED, format_prompt
from parse_verbalized import parse_confidence_continuous, answer_correct, _normalize

DATASETS = ["triviaqa", "sciq", "truthfulqa", "mmlu"]
# self_resupplied (added 2026-05-23): the model's OWN parsed_guess from
# verbalized_primary.jsonl is re-inserted as the Guess: prefill and the model
# generates only the Probability: value. Isolates provenance/formulation from
# answer content: the supplied string is byte-identical to what the model
# previously authored.
CONDITIONS = [
    "forced_gold",
    "forced_canonical_gold",
    "forced_distractor",
    "self_resupplied",
]


def load_jsonl(p: Path):
    return [json.loads(l) for l in p.open()]


def load_self(results_root: Path, pair: str, variant: str):
    """{dataset: {qid: record}} from the existing verbalized_primary.jsonl."""
    out = {}
    for ds in DATASETS:
        p = results_root / f"{pair}-{variant}" / ds / "verbalized_primary.jsonl"
        if p.exists():
            out[ds] = {r["qid"]: r for r in load_jsonl(p)}
    return out


def build_distractors(self_all, key, dataset, seed=0):
    """For each qid pick a wrong guess produced by ANOTHER model on the same
    question (plausible, externally sourced, != this model's own guess).
    Fall back to a mismatched gold answer when no cross-model wrong guess
    exists. Returns {qid: (source, distractor_string)}."""
    rng = random.Random(seed)
    own = self_all[key].get(dataset, {})
    others = [k for k in self_all if k != key and dataset in self_all[k]]
    qids = list(own.keys())
    golds = {q: (own[q].get("gold_answers") or [""]) for q in qids}
    result = {}
    for qid in qids:
        own_guess = own[qid].get("parsed_guess") or ""
        gold = golds[qid]
        cands = []
        for k in others:
            rec = self_all[k][dataset].get(qid)
            g = (rec or {}).get("parsed_guess") or ""
            if not g or answer_correct(g, gold):
                continue  # distractor must be wrong
            if _normalize(g) == _normalize(own_guess):
                continue  # and must differ from this model's own guess
            cands.append((f"{k[0]}-{k[1]}", g))
        if cands:
            cands.sort()  # deterministic
            result[qid] = cands[0]
        else:
            # fallback: another question's gold[0], verified wrong here
            pool = [q for q in qids if q != qid]
            rng.shuffle(pool)
            fallback_guess = ""
            for q2 in pool:
                d = golds[q2][0]
                if d and not answer_correct(d, gold):
                    fallback_guess = d
                    break
            result[qid] = ("mismatched_gold", fallback_guess or (gold[0] if gold else ""))
    return result


@dataclass
class ProvRecord:
    qid: str
    question: str
    condition: str             # forced_gold | forced_distractor | self_resupplied
    forced_guess: str
    forced_guess_correct: bool  # True for gold; False for distractor; the
                                # original `correct` label for self_resupplied
    distractor_source: str | None
    raw_output: str
    parsed_confidence: float | None
    elapsed_s: float
    self_original_confidence: float | None = None  # for self_resupplied only


def run_condition(model, tokenizer, self_recs, dataset, condition, distractors,
                  out_path: Path, limit=None):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    qids = list(self_recs.keys())
    if limit:
        qids = qids[:limit]
    n_ok = 0
    with out_path.open("w", encoding="utf-8") as f:
        for qid in tqdm(qids, desc=f"{out_path.parent.parent.name}/{out_path.parent.name}/{condition}"):
            t0 = time.time()
            rec = self_recs[qid]
            question = rec["question"]
            gold = rec.get("gold_answers") or [""]
            self_orig_conf = None
            if condition == "forced_gold":
                guess, src, is_correct = gold[0], None, True
            elif condition == "forced_canonical_gold":
                # TriviaQA stores aliases followed by answer.value; the last
                # entry is therefore the canonical reference.  The other
                # datasets have a single primary gold at index zero.
                guess = gold[-1] if dataset == "triviaqa" else gold[0]
                src, is_correct = "canonical_gold", True
            elif condition == "forced_distractor":
                src, guess = distractors[qid]
                is_correct = False
            elif condition == "self_resupplied":
                # Re-supply the model's own previously-authored answer as the
                # Guess: prefill and let it generate only Probability:.
                # Isolates provenance/formulation from answer content.
                guess = rec.get("parsed_guess") or ""
                src = "self_resupplied"
                is_correct = bool(rec.get("correct", False))
                self_orig_conf = rec.get("parsed_confidence")
                if not guess:
                    # original parse failed -> nothing to resupply
                    continue
            else:
                raise ValueError(f"unknown condition: {condition}")
            # Verbalized template, then teacher-force the Guess: slot and let
            # the model generate only the Probability: value.
            prompt = _wrap_with_chat_template(
                tokenizer, format_prompt(TIAN2023_VERBALIZED, question))
            prefill = f"Guess: {guess}\nProbability:"
            gen = _generate(model, tokenizer, prompt + prefill, max_new_tokens=12)
            conf = parse_confidence_continuous("Probability:" + gen)
            n_ok += conf is not None
            r = ProvRecord(qid, question, condition, guess, is_correct, src,
                           gen, conf, time.time() - t0, self_orig_conf)
            f.write(json.dumps(asdict(r), ensure_ascii=False) + "\n")
    return n_ok, len(qids)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_root", default="results")
    ap.add_argument("--out_root", default="results_provenance")
    ap.add_argument("--model_pairs", nargs="*",
                    default=["llama3-8b", "mistral-7b-v03", "qwen25-7b"])
    ap.add_argument("--run_pairs", nargs="*", default=None,
                    help="subset of --model_pairs to run; the others only "
                         "contribute to the cross-model distractor pool")
    ap.add_argument("--variants", nargs="*", default=["rlhf"])
    ap.add_argument("--datasets", nargs="*", default=DATASETS)
    ap.add_argument("--limit", type=int, default=None,
                    help="cap questions per cell (smoke test)")
    ap.add_argument("--conditions", nargs="*", default=CONDITIONS,
                    choices=CONDITIONS, help="which conditions to (re)run")
    ap.add_argument("--skip_existing", action="store_true", default=True,
                    help="skip cells whose .jsonl already exists (default on)")
    args = ap.parse_args()

    results_root = Path(args.results_root)
    out_root = Path(args.out_root)

    # 1. Load existing self-condition data for every requested model. Needed
    #    both as the analysis baseline and as the cross-model distractor pool.
    self_all = {}
    for pair in args.model_pairs:
        for variant in args.variants:
            if variant not in MODEL_PAIRS.get(pair, {}):
                continue
            d = load_self(results_root, pair, variant)
            if d:
                self_all[(pair, variant)] = d
    if not self_all:
        print("[error] no verbalized_primary.jsonl found under", results_root)
        return
    print(f"[load] self data: {[f'{p}-{v}' for p, v in self_all]}")

    # 2. Per model: load once, run requested conditions across datasets.
    for key in list(self_all.keys()):
        pair, variant = key
        if args.run_pairs is not None and pair not in args.run_pairs:
            continue
        # pre-skip: if every requested (ds, cond) cell already exists, do not
        # load the model at all (saves the big GPU load when we are only
        # adding 14B and the 7-8B cells are already on disk).
        if args.skip_existing:
            pending = [(ds, c) for ds in args.datasets if ds in self_all[key]
                       for c in args.conditions
                       if not (out_root / f"{pair}-{variant}" / ds / f"{c}.jsonl").exists()]
            if not pending:
                print(f"[skip-all] {pair}-{variant}: every requested cell exists")
                continue
        model_id = MODEL_PAIRS[pair][variant]
        print(f"[load] {model_id}")
        tokenizer, model = _load_model(model_id)
        try:
            for ds in args.datasets:
                if ds not in self_all[key]:
                    continue
                distractors = build_distractors(self_all, key, ds)
                for cond in args.conditions:
                    out_path = out_root / f"{pair}-{variant}" / ds / f"{cond}.jsonl"
                    if args.skip_existing and out_path.exists():
                        print(f"[skip] {out_path} exists")
                        continue
                    n_ok, n = run_condition(
                        model,
                        tokenizer,
                        self_all[key][ds],
                        ds,
                        cond,
                        distractors,
                        out_path,
                        args.limit,
                    )
                    print(f"[done] {pair}-{variant}/{ds}/{cond}: "
                          f"parsed {n_ok}/{n} ({n_ok / max(n, 1):.1%}) -> {out_path}")
        finally:
            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    print("\n[all done]")


if __name__ == "__main__":
    main()
