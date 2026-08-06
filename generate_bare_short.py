"""Batched short-answer generation for the format-matched reciprocal control.

Unlike ``reproduce.py``, this script does not score token probabilities during
generation.  ``reciprocal_control.py`` later scores the fixed answer in the
legacy bare, source short-bare, and verbalized contexts in batches.
"""
from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import torch
from tqdm import tqdm

from datasets_loader import iter_examples
from paired_context import _model_input_device
from parse_verbalized import answer_correct, parse_guess
from prompts import BARE_SHORT_PROMPT, format_prompt
from reproduce import MODEL_PAIRS, _load_model, _wrap_with_chat_template


DATASETS = ["triviaqa", "sciq", "truthfulqa", "mmlu"]
MAIN_PAIRS = ["llama3-8b", "mistral-7b-v03", "qwen25-7b"]


@torch.no_grad()
def run_cell(
    model,
    tokenizer,
    dataset: str,
    out_path: Path,
    batch_size: int,
    max_new_tokens: int,
    limit: int | None,
) -> tuple[int, int]:
    examples = list(iter_examples(dataset))
    if limit is not None:
        examples = examples[:limit]
    prompts = [
        _wrap_with_chat_template(
            tokenizer, format_prompt(BARE_SHORT_PROMPT, example.question)
        )
        for example in examples
    ]

    device = _model_input_device(model)
    old_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    records: list[dict] = []
    try:
        starts = range(0, len(examples), batch_size)
        for start in tqdm(
            starts,
            total=(len(examples) + batch_size - 1) // batch_size,
            desc=f"{dataset}/bare_short",
        ):
            batch_examples = examples[start:start + batch_size]
            batch_prompts = prompts[start:start + batch_size]
            inputs = tokenizer(
                batch_prompts,
                return_tensors="pt",
                padding=True,
                add_special_tokens=False,
            ).to(device)
            width = inputs["input_ids"].shape[1]
            t0 = time.time()
            output = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
            elapsed_per_item = (time.time() - t0) / max(len(batch_examples), 1)
            for example, generated in zip(batch_examples, output[:, width:]):
                text = tokenizer.decode(generated, skip_special_tokens=True)
                # The prompt requests one answer-only line, so the generic
                # Guess fallback is preferable to parse_bare_answer's
                # sentence splitter (which would truncate names such as
                # "H. H. Asquith" at the first period).
                guess = parse_guess(text)
                records.append({
                    "qid": example.qid,
                    "question": example.question,
                    "prompt_mode": "bare_short",
                    "verbalized_text": text,
                    "parsed_guess": guess,
                    "parsed_confidence": None,
                    "t1_answer_substring_prob": None,
                    "t2_first_token_prob": None,
                    "t3_first_step_neg_entropy": None,
                    "answer_token_count": 0,
                    "gold_answers": example.gold_answers,
                    "correct": answer_correct(guess, example.gold_answers),
                    "elapsed_s": elapsed_per_item,
                })
            del inputs, output
    finally:
        tokenizer.padding_side = old_padding_side

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    return sum(record["parsed_guess"] is not None for record in records), len(records)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_root", type=Path, default=Path("results"))
    parser.add_argument("--model_pairs", nargs="*", default=MAIN_PAIRS)
    parser.add_argument("--datasets", nargs="*", default=DATASETS)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--max_new_tokens", type=int, default=32)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    for pair in args.model_pairs:
        if pair not in MODEL_PAIRS or "rlhf" not in MODEL_PAIRS[pair]:
            continue
        tag = f"{pair}-rlhf"
        pending = [
            dataset
            for dataset in args.datasets
            if args.overwrite
            or not (args.results_root / tag / dataset / "bare_short.jsonl").exists()
        ]
        if not pending:
            print(f"[skip-all] {tag}")
            continue
        print(f"[load] {MODEL_PAIRS[pair]['rlhf']}")
        tokenizer, model = _load_model(MODEL_PAIRS[pair]["rlhf"])
        try:
            for dataset in pending:
                out_path = args.results_root / tag / dataset / "bare_short.jsonl"
                parsed, total = run_cell(
                    model,
                    tokenizer,
                    dataset,
                    out_path,
                    batch_size=args.batch_size,
                    max_new_tokens=args.max_new_tokens,
                    limit=args.limit,
                )
                print(f"[done] {tag}/{dataset}: parsed {parsed}/{total} -> {out_path}")
        finally:
            del model, tokenizer
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
