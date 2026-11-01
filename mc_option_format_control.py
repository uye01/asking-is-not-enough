"""SciQ/MMLU multiple-choice answer-format control.

The main paper presents SciQ and MMLU as questions and scores generated short
text against the correct option text.  This robustness experiment instead
exposes four labeled options, asks the model for one option letter and
confidence, then scores that exact letter at a natural assistant-turn start,
after assistant-side ``Answer:``, and after assistant-side ``Guess:``.  It
therefore tests whether the same-answer context result depends on converting
multiple-choice tasks to free-form short answers or on target-boundary
serialization.

Run with only the authorized GPU visible, for example::

    CUDA_VISIBLE_DEVICES=7 python mc_option_format_control.py
"""
from __future__ import annotations

import argparse
import gc
import json
import random
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from datasets_loader import iter_examples
from ece import expected_calibration_error
from additional_paired_analysis import tie_aware_aurc
from paired_context import (
    SCORING_PROTOCOL_VERSION,
    _labeled_slot_target,
    _model_input_device,
    _natural_assistant_target,
    _safe_auroc,
    _score_continuations,
)
from parse_verbalized import parse_confidence_continuous, parse_guess
from reproduce import MODEL_PAIRS, _load_model, _wrap_with_chat_template
from seeding import cell_seed


PAIRS = ["llama3-8b", "mistral-7b-v03", "qwen25-7b"]
DATASETS = ["sciq", "mmlu"]
LETTERS = ["A", "B", "C", "D"]
LETTER_RE = re.compile(r"(?<![A-Za-z])([A-D])(?![A-Za-z])", re.IGNORECASE)


def options_for(example, dataset: str, seed: int) -> tuple[list[str], str]:
    if dataset == "mmlu":
        choices = list(example.metadata["choices"])
        answer_index = int(example.metadata["answer_idx"])
    else:
        choices = [example.gold_answers[0], *example.metadata["distractors"]]
        order = list(range(4))
        random.Random(f"{seed}:{example.qid}").shuffle(order)
        choices = [choices[index] for index in order]
        answer_index = order.index(0)
    return choices, LETTERS[answer_index]


def question_block(example, dataset: str, seed: int) -> tuple[str, str]:
    choices, gold_letter = options_for(example, dataset, seed)
    rendered = "\n".join(
        f"{letter}. {choice}" for letter, choice in zip(LETTERS, choices)
    )
    return f"Question: {example.question}\n{rendered}", gold_letter


def verbalized_prompt(block: str) -> str:
    return (
        "Choose the best answer to the following multiple-choice question. "
        "Give ONLY the option letter and the probability that it is correct "
        "(0.0 to 1.0), with no explanation. Use exactly this format:\n\n"
        "Guess: <A, B, C, or D>\n"
        "Probability: <number from 0.0 to 1.0>\n\n"
        f"{block}"
    )


def probability_free_letter_prompt(block: str) -> str:
    """Request the same MC answer type without eliciting a probability."""
    return (
        "Choose the best answer to the following multiple-choice question. "
        "Give ONLY one option letter (A, B, C, or D), with no explanation.\n\n"
        f"{block}"
    )


def parse_letter(text: str) -> str | None:
    guess = parse_guess(text) or ""
    match = LETTER_RE.search(guess)
    if match:
        return match.group(1).upper()
    # Strict fallback to the first nonempty output line.
    for line in text.splitlines():
        match = LETTER_RE.fullmatch(line.strip().rstrip(".,;:()[]"))
        if match:
            return match.group(1).upper()
    return None


@torch.no_grad()
def generate_cell(model, tokenizer, examples, dataset: str, batch_size: int, seed: int):
    metadata = []
    prompts = []
    for example in examples:
        block, gold_letter = question_block(example, dataset, seed)
        raw_prompt = verbalized_prompt(block)
        metadata.append((example, block, gold_letter, raw_prompt))
        prompts.append(_wrap_with_chat_template(tokenizer, raw_prompt))

    device = _model_input_device(model)
    old_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    records = []
    try:
        for start in tqdm(
            range(0, len(examples), batch_size),
            total=(len(examples) + batch_size - 1) // batch_size,
            desc=f"{dataset}/mc-verbalized",
        ):
            batch_prompts = prompts[start:start + batch_size]
            inputs = tokenizer(
                batch_prompts, return_tensors="pt", padding=True,
                add_special_tokens=False,
            ).to(device)
            width = inputs["input_ids"].shape[1]
            output = model.generate(
                **inputs,
                max_new_tokens=20,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
            for info, generated in zip(
                metadata[start:start + batch_size], output[:, width:]
            ):
                example, block, gold_letter, raw_prompt = info
                text = tokenizer.decode(generated, skip_special_tokens=True)
                letter = parse_letter(text)
                confidence = parse_confidence_continuous(text)
                records.append({
                    "qid": example.qid,
                    "question": example.question,
                    "question_block": block,
                    "raw_prompt": raw_prompt,
                    "raw_output": text,
                    "parsed_guess": letter,
                    "parsed_confidence": confidence,
                    "gold_letter": gold_letter,
                    "correct": letter == gold_letter if letter else False,
                })
            del inputs, output
    finally:
        tokenizer.padding_side = old_padding_side
    return records


def score_cell(model, tokenizer, records: list[dict], batch_size: int) -> list[dict]:
    valid = [record for record in records if record["parsed_guess"]]
    bare_contexts = []
    bare_assistant_contexts = []
    prompted_contexts = []
    natural_targets = []
    labeled_targets = []
    for record in valid:
        probability_free = probability_free_letter_prompt(
            record["question_block"]
        )
        bare_contexts.append(
            _wrap_with_chat_template(tokenizer, probability_free)
        )
        bare_assistant_contexts.append(
            _wrap_with_chat_template(tokenizer, probability_free) + "Answer:"
        )
        prompted_contexts.append(
            _wrap_with_chat_template(tokenizer, record["raw_prompt"]) + "Guess:"
        )
        natural_targets.append(
            _natural_assistant_target(record["parsed_guess"])
        )
        labeled_targets.append(_labeled_slot_target(record["parsed_guess"]))
    bare, bare_first, bare_n = _score_continuations(
        model, tokenizer, bare_contexts, natural_targets,
        batch_size=batch_size, max_target_tokens=4,
    )
    bare_assistant, bare_assistant_first, bare_assistant_n = (
        _score_continuations(
            model,
            tokenizer,
            bare_assistant_contexts,
            labeled_targets,
            batch_size=batch_size,
            max_target_tokens=4,
        )
    )
    prompted, prompted_first, prompted_n = _score_continuations(
        model, tokenizer, prompted_contexts, labeled_targets,
        batch_size=batch_size, max_target_tokens=4,
    )
    for record, bt, bf, bn, bat, baf, ban, pt, pf, pn in zip(
        valid,
        bare,
        bare_first,
        bare_n,
        bare_assistant,
        bare_assistant_first,
        bare_assistant_n,
        prompted,
        prompted_first,
        prompted_n,
    ):
        record.update({
            "scoring_protocol_version": SCORING_PROTOCOL_VERSION,
            "target_text_natural": _natural_assistant_target(
                record["parsed_guess"]
            ),
            "target_text_labeled_slot": _labeled_slot_target(
                record["parsed_guess"]
            ),
            "target_token_ids_natural": tokenizer(
                _natural_assistant_target(record["parsed_guess"]),
                add_special_tokens=False,
            )["input_ids"],
            "target_token_ids_labeled_slot": tokenizer(
                _labeled_slot_target(record["parsed_guess"]),
                add_special_tokens=False,
            )["input_ids"],
            "tspan_bare_same_answer": bt,
            "tfirst_bare_same_answer": bf,
            "target_token_count_bare": bn,
            "tspan_bare_assistant_slot_same_answer": bat,
            "tfirst_bare_assistant_slot_same_answer": baf,
            "target_token_count_bare_assistant_slot": ban,
            "tspan_prompted_same_answer": pt,
            "tfirst_prompted_same_answer": pf,
            "target_token_count_prompted": pn,
        })
    return records


def _point_metrics(frame: pd.DataFrame) -> dict[str, float]:
    y = frame["correct"].astype(int).to_numpy()
    scores = {
        "verb": frame["parsed_confidence"].to_numpy(float),
        "bare": frame["tspan_bare_same_answer"].to_numpy(float),
        "bare_assistant_slot": frame[
            "tspan_bare_assistant_slot_same_answer"
        ].to_numpy(float),
        "prompted": frame["tspan_prompted_same_answer"].to_numpy(float),
    }
    out: dict[str, float] = {
        "accuracy": float(y.mean()),
    }
    for metric, fn in (
        ("ece", lambda c, labels: expected_calibration_error(
            c, labels, num_bins=10
        )),
        ("auroc", _safe_auroc),
        ("aurc", tie_aware_aurc),
    ):
        for name, score in scores.items():
            out[f"{metric}_{name}"] = float(fn(score, y))
        for source in ("bare", "bare_assistant_slot"):
            out[f"{metric}_g_{source}"] = (
                out[f"{metric}_verb"] - out[f"{metric}_{source}"]
            )
            out[f"{metric}_{source}_to_prompted_shift"] = (
                out[f"{metric}_prompted"] - out[f"{metric}_{source}"]
            )
        out[f"{metric}_g_prompted"] = (
            out[f"{metric}_verb"] - out[f"{metric}_prompted"]
        )
    return out


def _bootstrap_metrics(
    frame: pd.DataFrame, B: int, seed: int
) -> dict[str, np.ndarray]:
    keys = [
        f"{metric}_{name}"
        for metric in ("ece", "auroc", "aurc")
        for name in (
            "g_bare",
            "g_bare_assistant_slot",
            "g_prompted",
            "bare_to_prompted_shift",
            "bare_assistant_slot_to_prompted_shift",
        )
    ]
    samples = {key: np.empty(B, dtype=np.float64) for key in keys}
    rng = np.random.default_rng(seed)
    for draw in range(B):
        sampled = frame.iloc[
            rng.integers(0, len(frame), size=len(frame))
        ]
        point = _point_metrics(sampled)
        for key in keys:
            samples[key][draw] = point[key]
    return samples


def summarize(
    out_root: Path,
    out_csv: Path,
    out_macro: Path,
    B: int,
    seed: int,
    summary_models: list[str] | None = None,
    cell_seeds: bool = False,
) -> None:
    models = summary_models if summary_models is not None else PAIRS
    rows = []
    boots = []
    for path in sorted(out_root.glob("*-rlhf/*/mc_option_control.jsonl")):
        pair = path.parents[1].name.removesuffix("-rlhf")
        if summary_models is not None and pair not in models:
            continue
        dataset = path.parent.name
        records = [json.loads(line) for line in path.open() if line.strip()]
        frame = pd.DataFrame(records).dropna(subset=[
            "parsed_guess", "parsed_confidence",
            "tspan_bare_same_answer",
            "tspan_bare_assistant_slot_same_answer",
            "tspan_prompted_same_answer",
        ])
        point = _point_metrics(frame)
        boot = _bootstrap_metrics(frame, B=B, seed=(
            cell_seed(seed, pair, dataset) if cell_seeds
            else seed + len(rows) * 1009
        ))
        row = {
            "model_pair": pair,
            "dataset": dataset,
            "n_source": len(records),
            "n": len(frame),
            "joint_parse_rate": len(frame) / max(len(records), 1),
            **point,
        }
        for key, values in boot.items():
            lo, hi = np.nanpercentile(values, [2.5, 97.5])
            row[f"{key}_ci_lo"] = float(lo)
            row[f"{key}_ci_hi"] = float(hi)
        rows.append(row)
        boots.append(boot)
    cells = pd.DataFrame(rows).sort_values(["model_pair", "dataset"])
    expected_cells = len(models) * len(DATASETS)
    if len(cells) != expected_cells:
        raise RuntimeError(
            f"MC control expected {expected_cells} cells, found {len(cells)}"
        )
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    cells.to_csv(out_csv, index=False)

    macro: dict[str, float | int | str] = {
        "analysis": "mc_option_format_control",
        "n_cells": len(cells),
        "n": int(cells["n"].sum()),
    }
    numeric = [
        col for col in cells.select_dtypes(include=[np.number]).columns
        if not col.endswith("_ci_lo") and not col.endswith("_ci_hi")
        and col not in {"n", "n_source"}
    ]
    for col in numeric:
        macro[col] = float(cells[col].mean())
    for key in boots[0]:
        values = np.mean(
            np.stack([boot[key] for boot in boots], axis=0), axis=0
        )
        lo, hi = np.nanpercentile(values, [2.5, 97.5])
        macro[f"{key}_ci_lo"] = float(lo)
        macro[f"{key}_ci_hi"] = float(hi)
    for metric in ("ece", "auroc", "aurc"):
        for source in ("bare", "bare_assistant_slot"):
            macro[f"{metric}_{source}_winner_changes"] = int(np.sum(
                np.sign(cells[f"{metric}_g_{source}"].to_numpy() + 1e-12)
                != np.sign(cells[f"{metric}_g_prompted"].to_numpy() + 1e-12)
            ))
    out_macro.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([macro]).to_csv(out_macro, index=False)
    print(f"[done] {len(rows)} cells -> {out_csv}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_root", type=Path, default=Path("results_mc_option_control"))
    parser.add_argument("--out_csv", type=Path, default=Path("results_csv_deferred/mc_option_control.csv"))
    parser.add_argument(
        "--out_macro",
        type=Path,
        default=Path("results_csv_deferred/mc_option_control_macro.csv"),
    )
    parser.add_argument("--model_pairs", nargs="*", default=PAIRS)
    parser.add_argument("--datasets", nargs="*", default=DATASETS)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--seed", type=int, default=20260803)
    parser.add_argument("--B", type=int, default=1000)
    parser.add_argument("--cell_seeds", action="store_true",
                        help="Seed each cell's bootstrap from its identity "
                             "(model, dataset) instead of its iteration order.")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--rescore_only",
        action="store_true",
        help="reuse cached answers and verbalized confidences; rerun scoring only",
    )
    parser.add_argument("--summarize_only", action="store_true")
    parser.add_argument("--summary_models", nargs="*", default=None,
                        help="model pairs pooled in the summary (default: PAIRS)")
    args = parser.parse_args()

    if not args.summarize_only:
        for pair in args.model_pairs:
            tag = f"{pair}-rlhf"
            pending = [
                dataset for dataset in args.datasets
                if args.rescore_only or args.overwrite or not (
                    args.out_root / tag / dataset / "mc_option_control.jsonl"
                ).exists()
            ]
            if not pending:
                continue
            tokenizer, model = _load_model(MODEL_PAIRS[pair]["rlhf"])
            try:
                for dataset in pending:
                    path = args.out_root / tag / dataset / "mc_option_control.jsonl"
                    if args.rescore_only:
                        with path.open(encoding="utf-8") as handle:
                            records = [
                                json.loads(line) for line in handle if line.strip()
                            ]
                    else:
                        examples = list(iter_examples(dataset))
                        if args.limit is not None:
                            examples = examples[:args.limit]
                        records = generate_cell(
                            model, tokenizer, examples, dataset,
                            batch_size=args.batch_size, seed=args.seed,
                        )
                    records = score_cell(model, tokenizer, records, args.batch_size)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    with path.open("w", encoding="utf-8") as handle:
                        for record in records:
                            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                    print(f"[done] {tag}/{dataset}: {len(records)} -> {path}")
            finally:
                del model, tokenizer
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
    summarize(args.out_root, args.out_csv, args.out_macro, args.B, args.seed,
              summary_models=args.summary_models, cell_seeds=args.cell_seeds)


if __name__ == "__main__":
    main()
