"""Tian 2023 setup reproduction: main inference script.

Written in D2 and scheduled for D3 execution.

Three base-RLHF model pairs x four datasets x two or more prompt modes yields
roughly 24+ cells. Each cell stores per-question verbalized response, T1, T2,
T3 diagnostic, gold answers, and correctness.

Output: results/<model_id>/<dataset>/<prompt_mode>.jsonl

D4-D5: analyze.py converts these JSONL files to ECE, drift, and histogram
summaries.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import torch
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoTokenizer,
)
from tqdm import tqdm

from datasets_loader import QAExample, iter_examples, all_dataset_names
from parse_verbalized import (
    answer_correct,
    parse_bare_answer,
    parse_verbalized_response,
)
from prompts import (
    BARE_PROMPT,
    BARE_SHORT_PROMPT,
    VERBALIZED_CONDITIONS,
    PromptSpec,
    format_prompt,
)
from token_probs import compute_token_probs


# ---------------------------------------------------------------------------
# Model pairs (methodology §5.1)
# ---------------------------------------------------------------------------

MODEL_PAIRS = {
    "llama3-8b": {
        "base": "meta-llama/Meta-Llama-3-8B",
        "rlhf": "meta-llama/Meta-Llama-3-8B-Instruct",
    },
    "mistral-7b-v03": {
        "base": "mistralai/Mistral-7B-v0.3",
        "rlhf": "mistralai/Mistral-7B-Instruct-v0.3",
    },
    "qwen25-7b": {
        "base": "Qwen/Qwen2.5-7B",
        "rlhf": "Qwen/Qwen2.5-7B-Instruct",
    },
    # Exp3 (paper_v3): larger open Instruct robustness check. Instruct-only
    # (no base key); select with --variants rlhf. Appendix H only.
    "qwen25-14b": {
        "rlhf": "Qwen/Qwen2.5-14B-Instruct",
    },
    # Qwen scale ladder fill (paper_v5): 32B robustness check. Instruct-only,
    # full precision (~65GB fp16 fits one 80GB A100). Appendix app:32b.
    "qwen25-32b": {
        "rlhf": "Qwen/Qwen2.5-32B-Instruct",
    },
    # Exp5 (paper_v4): large-model specificity diagnostic. Instruct-only,
    # full-precision bf16 sharded across multiple GPUs (device_map="auto"),
    # tiny subset (--limit 250), Cell A/B + generated-vs-gold, 3 datasets
    # (no MMLU). Appendix only; not a scaling study.
    "qwen25-72b": {
        "rlhf": "Qwen/Qwen2.5-72B-Instruct",
    },
    # Newer-generation reproduction of
    # the main grid. Non-thinking mode (enable_thinking=False in
    # _wrap_with_chat_template keeps the answer slot clean).
    "qwen3-8b": {
        "rlhf": "Qwen/Qwen3-8B",
    },
    # Qwen3.5-9B is a recent family; it ships a matching base
    # checkpoint, so it can also serve the base-pair check if needed.
    "qwen35-9b": {
        "base": "Qwen/Qwen3.5-9B-Base",
        "rlhf": "Qwen/Qwen3.5-9B",
    },
    # A recent non-Qwen family in the main grid.  The
    # official BF16 release is used because the default repo ships FP8
    # weights, which A100s cannot run natively.  The checkpoint is a
    # vision-language model; it is loaded as such and given text only.
    "ministral3-8b": {
        "base": "mistralai/Ministral-3-8B-Base-2512",
        "rlhf": "mistralai/Ministral-3-8B-Instruct-2512-BF16",
    },
    # A recent larger check outside
    # Qwen2.5.  Instruct-only, BF16 release; same family as ministral3-8b.
    "ministral3-14b": {
        "rlhf": "mistralai/Ministral-3-14B-Instruct-2512-BF16",
    },
}


@dataclass
class PerExampleRecord:
    qid: str
    question: str
    prompt_mode: str
    verbalized_text: str | None
    parsed_guess: str | None
    parsed_confidence: float | None
    t1_answer_substring_prob: float | None
    t2_first_token_prob: float | None
    t3_first_step_neg_entropy: float | None
    answer_token_count: int
    gold_answers: list[str]
    correct: bool
    elapsed_s: float


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

def _load_model(model_id: str, dtype=torch.float16):
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    # 70B/72B-class models: load full-precision in bf16 (the native dtype)
    # and let device_map="auto" shard across all visible GPUs (~145GB for
    # 72B needs >=3x 80GB A100). No quantization -- the standard setup.
    kwargs = dict(device_map="auto", trust_remote_code=False)
    if any(s in model_id for s in ("70B", "72B", "70b", "72b")):
        kwargs["torch_dtype"] = torch.bfloat16
    else:
        kwargs["torch_dtype"] = dtype
    config = AutoConfig.from_pretrained(model_id, trust_remote_code=False)
    if config.model_type == "mistral3":
        # Ministral 3 ships as Mistral3ForConditionalGeneration; with text-only
        # input it is a causal LM over the same token sequence.
        model = AutoModelForImageTextToText.from_pretrained(model_id, **kwargs)
    else:
        model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    model.eval()
    return tokenizer, model


def _wrap_with_chat_template(tokenizer, prompt: str) -> str:
    """Wrap RLHF/Instruct prompts as a user turn when chat_template exists.

    Base tokenizers usually have chat_template=None, so they return the raw
    prompt unchanged. Methodology v2 Section 6.1.1 keeps the Tian 2023 prompt
    text fixed; this wrapper only adapts the in-context format for RLHF models.
    """
    if getattr(tokenizer, "chat_template", None):
        # enable_thinking=False disables Qwen3's reasoning block, which would
        # otherwise occupy the answer slot; templates that do not reference
        # the variable (all pre-Qwen3 models here) render identically.
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            add_generation_prompt=True,
            tokenize=False,
            enable_thinking=False,
        )
    return prompt


def _generate(model, tokenizer, prompt: str, max_new_tokens: int = 32) -> str:
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
    new_tokens = out[0, inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True)


def run_inference(
    model,
    tokenizer,
    model_id: str,
    dataset_name: str,
    prompt_mode: str,
    prompt_spec: PromptSpec,
    out_path: Path,
    limit: int | None = None,
) -> None:
    """Run one inference cell with an already loaded (model, tokenizer).

    The caller handles model loading and skip checks for existing outputs. This
    function lets one (model_pair, variant) reuse the same loaded model across
    multiple (dataset, prompt_mode) cells.

    prompt_mode values:
    - "bare": question only, token probabilities only.
    - "bare_short": probability-free short-answer instruction used by the
      format-matched reciprocal control.
    - "verbalized_primary"/"verbalized_abl_int"/"verbalized_abl_cat":
        verbalized template, model generation, parse_verbalized, and token
        probability readouts under the drift-controlled variant.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"[infer] {model_id} | {dataset_name} | {prompt_mode}")
    examples = list(iter_examples(dataset_name))
    if limit:
        examples = examples[:limit]

    with out_path.open("w", encoding="utf-8") as f:
        for ex in tqdm(examples, desc=f"{dataset_name}/{prompt_mode}"):
            t0 = time.time()
            prompt_raw = format_prompt(prompt_spec, ex.question)
            prompt = _wrap_with_chat_template(tokenizer, prompt_raw)

            # --- Generate response (both bare and verbalized — Path A fix 2026-05-15) ---
            # Main protocol: generate the model's answer, score that answer for
            # correctness, and compute token-probability readouts on it (not gold).
            if prompt_spec.output_format == "free_text":
                # bare mode: free-form generation. Extract first answer span.
                verbalized_text = _generate(model, tokenizer, prompt, max_new_tokens=32)
                parsed_guess = parse_bare_answer(verbalized_text)
                parsed_conf = None  # bare has no verbalized confidence
            else:
                verbalized_text = _generate(model, tokenizer, prompt, max_new_tokens=32)
                parsed_guess, parsed_conf = parse_verbalized_response(
                    verbalized_text, prompt_spec.output_format
                )

            # --- Correctness on the parsed model-generated answer ---
            correct = answer_correct(parsed_guess, ex.gold_answers)

            # --- Token readouts (T1/T2) plus entropy diagnostic on the generated answer span ---
            # If parsing failed, T1 is set to None and the sample is excluded
            # from ECE in analyze.py (via dropna). This is preferred over
            # fallback-to-gold which would mix two different quantities.
            target = parsed_guess if parsed_guess else ""
            if target:
                tok_res = compute_token_probs(
                    model, tokenizer, prompt, target,
                    device=str(model.device),
                )
                t1, t2, t3, ans_n = (
                    tok_res.t1_answer_substring_prob,
                    tok_res.t2_first_token_prob,
                    tok_res.t3_first_step_neg_entropy,
                    tok_res.answer_token_count,
                )
            else:
                t1 = t2 = t3 = None
                ans_n = 0

            rec = PerExampleRecord(
                qid=ex.qid,
                question=ex.question,
                prompt_mode=prompt_mode,
                verbalized_text=verbalized_text,
                parsed_guess=parsed_guess,
                parsed_confidence=parsed_conf,
                t1_answer_substring_prob=t1,
                t2_first_token_prob=t2,
                t3_first_step_neg_entropy=t3,
                answer_token_count=ans_n,
                gold_answers=ex.gold_answers,
                correct=correct,
                elapsed_s=time.time() - t0,
            )
            f.write(json.dumps(asdict(rec), ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_root", type=str, default="results")
    ap.add_argument("--model_pairs", nargs="*", default=list(MODEL_PAIRS.keys()))
    ap.add_argument("--variants", nargs="*", default=["base", "rlhf"], choices=["base", "rlhf"])
    ap.add_argument("--datasets", nargs="*", default=all_dataset_names())
    ap.add_argument("--prompt_modes", nargs="*", default=["bare", "verbalized_primary"])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--smoke", action="store_true", help="Quick smoke test with limit=4.")
    args = ap.parse_args()

    if args.smoke:
        args.limit = 4

    root = Path(args.results_root)
    print(f"[plan] root={root} | pairs={args.model_pairs} | variants={args.variants}"
          f" | datasets={args.datasets} | modes={args.prompt_modes}")

    for pair_key in args.model_pairs:
        if pair_key not in MODEL_PAIRS:
            print(f"[warn] unknown pair {pair_key}, skipping")
            continue
        for variant in args.variants:
            model_id = MODEL_PAIRS[pair_key][variant]
            tag = f"{pair_key}-{variant}"

            # Collect only missing cells within one (pair, variant); skip model loading if all exist.
            pending: list[tuple[str, str, PromptSpec, Path]] = []
            for ds in args.datasets:
                for pm in args.prompt_modes:
                    if pm == "bare":
                        spec = BARE_PROMPT
                    elif pm == "bare_short":
                        spec = BARE_SHORT_PROMPT
                    else:
                        cond_key = pm.replace("verbalized_", "")
                        if cond_key not in VERBALIZED_CONDITIONS:
                            print(f"[warn] unknown prompt mode {pm}")
                            continue
                        spec = VERBALIZED_CONDITIONS[cond_key]
                    out_path = root / tag / ds / f"{pm}.jsonl"
                    if out_path.exists():
                        print(f"[skip] {out_path} already exists.")
                        continue
                    pending.append((ds, pm, spec, out_path))

            if not pending:
                print(f"[skip-all] {tag}: all cells already exist")
                continue

            print(f"[load] {model_id}  ({len(pending)} cells pending)")
            tokenizer, model = _load_model(model_id)
            try:
                for ds, pm, spec, out_path in pending:
                    try:
                        run_inference(
                            model=model,
                            tokenizer=tokenizer,
                            model_id=model_id,
                            dataset_name=ds,
                            prompt_mode=pm,
                            prompt_spec=spec,
                            out_path=out_path,
                            limit=args.limit,
                        )
                    except Exception as e:
                        print(f"[error] {tag}/{ds}/{pm}: {e}")
                        # Continue to the next cell so one failure does not stop the full run.
            finally:
                del model
                del tokenizer
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
