"""Same-answer, slot-aligned conditioning-context analysis.

The legacy protocol grid compared the token score from a bare generation with
verbalized confidence from a separately generated answer.  Its
``verbalized-prefix`` arm also appended the answer directly after the user
prompt, even though the requested assistant format begins with ``Guess:``.
Consequently, changing the nominal context could also change the answer,
correctness label, and output position being scored.

This script isolates conditioning context more cleanly.  For every parseable
verbalized response it holds fixed

* the question id,
* the exact parsed answer string,
* its correctness label, and
* the verbalized confidence,

then teacher-forces that same answer in two natural contexts:

* bare: the answer starts the assistant turn after a user query ending in
  ``Answer:``;
* verbalized: the confidence-elicitation prompt followed by
  ``Guess: <same answer>``

The natural bare target has no artificial leading space because it begins a
new assistant turn.  The prompted target retains the space after ``Guess:``.
An additional symmetric control moves bare ``Answer:`` to the assistant side,
so both ``Answer:`` and ``Guess:`` use the same leading-space target boundary.
Outputs are per-example JSONL records plus per-cell and macro CSV summaries.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

from ece import expected_calibration_error, kde_ece, ks_calibration, smoothed_ece
from prompts import (BARE_PROMPT, TIAN2023_VERBALIZED, VERBALIZED_CONDITIONS,
                     format_prompt)
from reproduce import MODEL_PAIRS, _load_model, _wrap_with_chat_template
from seeding import cell_seed


DATASETS = ["triviaqa", "sciq", "truthfulqa", "mmlu"]
TIE_EPS = 1e-12
SCORING_PROTOCOL_VERSION = "fixed-answer-boundary-v2"


def _load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _model_input_device(model) -> torch.device:
    """Return the device that should receive input ids, including sharded LMs."""
    try:
        return model.get_input_embeddings().weight.device
    except Exception:
        return next(model.parameters()).device


def _natural_assistant_target(answer: str) -> str:
    """Serialize an answer that starts a fresh assistant turn."""
    return answer.strip()


def _labeled_slot_target(answer: str) -> str:
    """Serialize an answer after an assistant-side label such as ``Guess:``."""
    return " " + answer.strip()


def _assistant_side_answer_context(tokenizer, raw_prompt: str) -> str:
    """Move a trailing user-side ``Answer:`` marker to the assistant side."""
    suffix = "\nAnswer:"
    if not raw_prompt.endswith(suffix):
        raise ValueError("symmetric Answer: control requires a trailing marker")
    user_prompt = raw_prompt[:-len(suffix)]
    return _wrap_with_chat_template(tokenizer, user_prompt) + "Answer:"


def _has_chat_template(tokenizer) -> bool:
    return bool(getattr(tokenizer, "chat_template", None))


@torch.no_grad()
def _score_continuations(
    model,
    tokenizer,
    contexts: list[str],
    continuations: list[str],
    batch_size: int,
    max_target_tokens: int = 32,
    context_special_tokens: bool = False,
) -> tuple[list[float], list[float], list[int]]:
    """Score target continuations in batches using the paper's Tspan/Tfirst.

    Context and continuation are tokenized separately, matching the released
    scorer.  The caller must serialize the continuation for its actual slot:
    no leading space at assistant-turn start, and a leading space after a
    label such as ``Answer:`` or ``Guess:``.
    Right padding does not affect target positions because every target begins
    before padding and an attention mask is supplied.

    ``context_special_tokens`` prepends the tokenizer's own special prefix to
    the context.  Chat-template contexts already carry it, so the flag is only
    set for plain-text (base-model) contexts, which would otherwise be scored
    without a BOS token.
    """
    if len(contexts) != len(continuations):
        raise ValueError("contexts and continuations must have equal length")

    device = _model_input_device(model)
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id

    span_scores: list[float] = []
    first_scores: list[float] = []
    target_lengths: list[int] = []

    starts = range(0, len(contexts), batch_size)
    for start in tqdm(starts, total=(len(contexts) + batch_size - 1) // batch_size,
                      desc="paired scoring"):
        batch_contexts = contexts[start:start + batch_size]
        batch_targets = continuations[start:start + batch_size]

        prefix_ids = [
            tokenizer(c, add_special_tokens=context_special_tokens)["input_ids"]
            for c in batch_contexts
        ]
        target_ids = [
            tokenizer(t, add_special_tokens=False)["input_ids"][:max_target_tokens]
            for t in batch_targets
        ]
        full_ids = [p + t for p, t in zip(prefix_ids, target_ids)]
        max_len = max(len(x) for x in full_ids)

        input_ids = torch.full(
            (len(full_ids), max_len), pad_id, dtype=torch.long, device=device
        )
        attention_mask = torch.zeros_like(input_ids)
        for i, ids in enumerate(full_ids):
            n = len(ids)
            input_ids[i, :n] = torch.tensor(ids, dtype=torch.long, device=device)
            attention_mask[i, :n] = 1

        logits = model(input_ids=input_ids, attention_mask=attention_mask).logits

        for i, (pids, tids) in enumerate(zip(prefix_ids, target_ids)):
            if not tids:
                span_scores.append(float("nan"))
                first_scores.append(float("nan"))
                target_lengths.append(0)
                continue
            p_len = len(pids)
            t_len = len(tids)
            target_logits = logits[i, p_len - 1:p_len - 1 + t_len, :].float()
            target_log_probs = F.log_softmax(target_logits, dim=-1)
            target_tensor = torch.tensor(tids, dtype=torch.long, device=device)
            selected = target_log_probs.gather(1, target_tensor[:, None]).squeeze(1)
            span_scores.append(float(torch.exp(selected.mean())))
            first_scores.append(float(torch.exp(selected[0])))
            target_lengths.append(t_len)

        del input_ids, attention_mask, logits

    return span_scores, first_scores, target_lengths


def _safe_auroc(c: np.ndarray, y: np.ndarray) -> float:
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, c))


def _bin_free_components(c: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """Alternative calibration estimators, reported one by one.

    An earlier version averaged these three into a single composite number.
    That composite mixes quantities on different scales, so it is not computed
    and no reported result uses it.
    """
    return {
        "kde": float(kde_ece(c, y, bandwidth=0.05)),
        "ks": float(ks_calibration(c, y)),
        "smoothed": float(smoothed_ece(c, y)),
    }


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3:
        return float("nan")
    return float(pd.Series(a).corr(pd.Series(b), method="spearman"))


def _point_metrics(records: list[dict]) -> dict:
    df = pd.DataFrame(records).dropna(
        subset=["parsed_confidence", "tspan_bare_same_answer",
                "tspan_bare_assistant_slot_same_answer",
                "tspan_prefix_same_answer"]
    )
    y = df["correct"].astype(int).to_numpy()
    verb = df["parsed_confidence"].to_numpy(dtype=np.float64)
    bare = df["tspan_bare_same_answer"].to_numpy(dtype=np.float64)
    bare_assistant = df[
        "tspan_bare_assistant_slot_same_answer"
    ].to_numpy(dtype=np.float64)
    prefix = df["tspan_prefix_same_answer"].to_numpy(dtype=np.float64)
    first_bare = df["tfirst_bare_same_answer"].to_numpy(dtype=np.float64)
    first_bare_assistant = df[
        "tfirst_bare_assistant_slot_same_answer"
    ].to_numpy(dtype=np.float64)
    first_prefix = df["tfirst_prefix_same_answer"].to_numpy(dtype=np.float64)
    legacy = df["tspan_prefix_legacy_direct"].to_numpy(dtype=np.float64)

    e_verb = expected_calibration_error(verb, y, num_bins=10)
    e_bare = expected_calibration_error(bare, y, num_bins=10)
    e_bare_assistant = expected_calibration_error(
        bare_assistant, y, num_bins=10
    )
    e_prefix = expected_calibration_error(prefix, y, num_bins=10)
    e_first_bare = expected_calibration_error(first_bare, y, num_bins=10)
    e_first_bare_assistant = expected_calibration_error(
        first_bare_assistant, y, num_bins=10
    )
    e_first_prefix = expected_calibration_error(first_prefix, y, num_bins=10)
    e_legacy = expected_calibration_error(legacy, y, num_bins=10)
    bf_components = {}
    for name, values in (
        ("verb", verb), ("bare", bare), ("prefix", prefix)
    ):
        for estimator, value in _bin_free_components(values, y).items():
            bf_components[f"{estimator}_{name}"] = value
    a_verb, a_bare, a_bare_assistant, a_prefix = (
        _safe_auroc(verb, y),
        _safe_auroc(bare, y),
        _safe_auroc(bare_assistant, y),
        _safe_auroc(prefix, y),
    )
    out = {
        "n": int(len(df)),
        "accuracy": float(y.mean()),
        "mean_verb": float(verb.mean()),
        "mean_tok_bare": float(bare.mean()),
        "mean_tok_bare_assistant_slot": float(bare_assistant.mean()),
        "mean_tok_prefix": float(prefix.mean()),
        "mean_tok_prefix_legacy": float(legacy.mean()),
        "ece_verb": e_verb,
        "ece_tok_bare": e_bare,
        "ece_tok_bare_assistant_slot": e_bare_assistant,
        "ece_tok_prefix": e_prefix,
        "ece_tok_first_bare": e_first_bare,
        "ece_tok_first_bare_assistant_slot": e_first_bare_assistant,
        "ece_tok_first_prefix": e_first_prefix,
        "ece_tok_prefix_legacy": e_legacy,
        "g_bare": e_verb - e_bare,
        "g_bare_assistant_slot": e_verb - e_bare_assistant,
        "g_prefix": e_verb - e_prefix,
        "g_first_bare": e_verb - e_first_bare,
        "g_first_bare_assistant_slot": e_verb - e_first_bare_assistant,
        "g_first_prefix": e_verb - e_first_prefix,
        "readout_shift_bare": e_first_bare - e_bare,
        "readout_shift_prefix": e_first_prefix - e_prefix,
        "g_prefix_legacy": e_verb - e_legacy,
        "context_shift": (e_verb - e_bare) - (e_verb - e_prefix),
        "assistant_slot_context_shift": (
            (e_verb - e_bare_assistant) - (e_verb - e_prefix)
        ),
        "auroc_verb": a_verb,
        "auroc_tok_bare": a_bare,
        "auroc_tok_bare_assistant_slot": a_bare_assistant,
        "auroc_tok_prefix": a_prefix,
        "g_bare_auroc": a_verb - a_bare,
        "g_bare_assistant_slot_auroc": a_verb - a_bare_assistant,
        "g_prefix_auroc": a_verb - a_prefix,
        "context_shift_auroc": a_prefix - a_bare,
        "assistant_slot_context_shift_auroc": a_prefix - a_bare_assistant,
        "spearman_verb_bare": _spearman(verb, bare),
        "spearman_verb_bare_assistant_slot": _spearman(
            verb, bare_assistant
        ),
        "spearman_verb_prefix": _spearman(verb, prefix),
        "spearman_bare_prefix": _spearman(bare, prefix),
    }
    out.update(bf_components)
    for estimator in ("kde", "ks", "smoothed"):
        out[f"g_bare_{estimator}"] = (
            out[f"{estimator}_verb"] - out[f"{estimator}_bare"]
        )
        out[f"g_prefix_{estimator}"] = (
            out[f"{estimator}_verb"] - out[f"{estimator}_prefix"]
        )
    return out


def _bootstrap(records: list[dict], B: int, seed: int) -> dict[str, np.ndarray]:
    df = pd.DataFrame(records).dropna(
        subset=["parsed_confidence", "tspan_bare_same_answer",
                "tspan_bare_assistant_slot_same_answer",
                "tspan_prefix_same_answer"]
    )
    y = df["correct"].astype(int).to_numpy()
    verb = df["parsed_confidence"].to_numpy(dtype=np.float64)
    bare = df["tspan_bare_same_answer"].to_numpy(dtype=np.float64)
    bare_assistant = df[
        "tspan_bare_assistant_slot_same_answer"
    ].to_numpy(dtype=np.float64)
    prefix = df["tspan_prefix_same_answer"].to_numpy(dtype=np.float64)
    rng = np.random.default_rng(seed)
    out = {k: np.empty(B, dtype=np.float64) for k in (
        "g_bare", "g_bare_assistant_slot", "g_prefix", "context_shift",
        "assistant_slot_context_shift",
        "g_bare_auroc", "g_bare_assistant_slot_auroc", "g_prefix_auroc",
        "context_shift_auroc", "assistant_slot_context_shift_auroc",
    )}
    for b in range(B):
        idx = rng.integers(0, len(y), size=len(y))
        yr, vr, br, bar, pr = (
            y[idx], verb[idx], bare[idx], bare_assistant[idx], prefix[idx]
        )
        ev = expected_calibration_error(vr, yr, num_bins=10)
        eb = expected_calibration_error(br, yr, num_bins=10)
        eba = expected_calibration_error(bar, yr, num_bins=10)
        ep = expected_calibration_error(pr, yr, num_bins=10)
        out["g_bare"][b] = ev - eb
        out["g_bare_assistant_slot"][b] = ev - eba
        out["g_prefix"][b] = ev - ep
        out["context_shift"][b] = ep - eb
        out["assistant_slot_context_shift"][b] = ep - eba
        av = _safe_auroc(vr, yr)
        ab = _safe_auroc(br, yr)
        aba = _safe_auroc(bar, yr)
        ap = _safe_auroc(pr, yr)
        out["g_bare_auroc"][b] = av - ab
        out["g_bare_assistant_slot_auroc"][b] = av - aba
        out["g_prefix_auroc"][b] = av - ap
        out["context_shift_auroc"][b] = ap - ab
        out["assistant_slot_context_shift_auroc"][b] = ap - aba
    return out


def _ci_columns(samples: dict[str, np.ndarray]) -> dict:
    out = {}
    for key, values in samples.items():
        lo, hi = np.nanpercentile(values, [2.5, 97.5])
        out[f"{key}_ci_lo"] = float(lo)
        out[f"{key}_ci_hi"] = float(hi)
    return out


def run_cell(model, tokenizer, source_path: Path, out_path: Path,
             batch_size: int, limit: int | None,
             verb_spec=TIAN2023_VERBALIZED,
             require_format_marker: bool = False) -> list[dict]:
    source = _load_jsonl(source_path)
    if limit is not None:
        source = source[:limit]
    valid = [
        r for r in source
        if r.get("parsed_guess") and r.get("parsed_confidence") is not None
        and r.get("t1_answer_substring_prob") is not None
        and (not require_format_marker
             or "Probability:" in r.get("verbalized_text", ""))
    ]

    # Base models have no chat template, so there is no assistant-turn boundary
    # to place an answer at.  Their answer always follows a label inside one
    # plain-text stream: the bare target follows ``Answer:`` and the prompted
    # target follows ``Guess:``, both with a leading space, and the context
    # keeps the tokenizer's BOS.  The boundary-matched ``Answer:`` arm is
    # therefore inapplicable for them and is recorded as the bare arm itself.
    chat = _has_chat_template(tokenizer)

    bare_contexts, bare_assistant_contexts, prefix_contexts = [], [], []
    bare_targets, labeled_targets = [], []
    for rec in valid:
        bare_raw = format_prompt(BARE_PROMPT, rec["question"])
        verb_raw = format_prompt(verb_spec, rec["question"])
        if chat:
            bare_contexts.append(_wrap_with_chat_template(tokenizer, bare_raw))
            bare_assistant_contexts.append(
                _assistant_side_answer_context(tokenizer, bare_raw)
            )
            prefix_contexts.append(
                _wrap_with_chat_template(tokenizer, verb_raw) + "Guess:"
            )
            bare_targets.append(_natural_assistant_target(rec["parsed_guess"]))
        else:
            bare_contexts.append(bare_raw)
            bare_assistant_contexts.append(bare_raw)
            prefix_contexts.append(verb_raw + "\nGuess:")
            bare_targets.append(_labeled_slot_target(rec["parsed_guess"]))
        labeled_targets.append(_labeled_slot_target(rec["parsed_guess"]))

    bare_t1, bare_t2, bare_n = _score_continuations(
        model, tokenizer, bare_contexts, bare_targets, batch_size=batch_size,
        context_special_tokens=not chat
    )
    if chat:
        bare_assistant_t1, bare_assistant_t2, bare_assistant_n = _score_continuations(
            model, tokenizer, bare_assistant_contexts, labeled_targets,
            batch_size=batch_size
        )
    else:
        bare_assistant_t1, bare_assistant_t2, bare_assistant_n = (
            bare_t1, bare_t2, bare_n
        )
    prefix_t1, prefix_t2, prefix_n = _score_continuations(
        model, tokenizer, prefix_contexts, labeled_targets, batch_size=batch_size,
        context_special_tokens=not chat
    )

    output = []
    for rec, bt1, bt2, bn, bat1, bat2, ban, pt1, pt2, pn in zip(
        valid, bare_t1, bare_t2, bare_n,
        bare_assistant_t1, bare_assistant_t2, bare_assistant_n,
        prefix_t1, prefix_t2, prefix_n
    ):
        output.append({
            "qid": rec["qid"],
            "question": rec["question"],
            "parsed_guess": rec["parsed_guess"],
            "parsed_confidence": rec["parsed_confidence"],
            "gold_answers": rec["gold_answers"],
            "correct": bool(rec["correct"]),
            "scoring_protocol_version": SCORING_PROTOCOL_VERSION,
            "serialization": "chat" if chat else "plain",
            "assistant_slot_applicable": bool(chat),
            "target_text_natural": (
                _natural_assistant_target(rec["parsed_guess"]) if chat
                else _labeled_slot_target(rec["parsed_guess"])
            ),
            "target_text_labeled_slot": _labeled_slot_target(
                rec["parsed_guess"]
            ),
            "target_token_ids_natural": tokenizer(
                _natural_assistant_target(rec["parsed_guess"]) if chat
                else _labeled_slot_target(rec["parsed_guess"]),
                add_special_tokens=False,
            )["input_ids"],
            "target_token_ids_labeled_slot": tokenizer(
                _labeled_slot_target(rec["parsed_guess"]),
                add_special_tokens=False,
            )["input_ids"],
            "tspan_bare_same_answer": bt1,
            "tfirst_bare_same_answer": bt2,
            "tspan_bare_assistant_slot_same_answer": bat1,
            "tfirst_bare_assistant_slot_same_answer": bat2,
            "tspan_prefix_same_answer": pt1,
            "tfirst_prefix_same_answer": pt2,
            "tspan_prefix_legacy_direct": rec["t1_answer_substring_prob"],
            "target_token_count_bare": bn,
            "target_token_count_bare_assistant_slot": ban,
            "target_token_count_prefix": pn,
        })

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for rec in output:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return output


def parse_tag(tag: str) -> tuple[str, str]:
    return tag.rsplit("-", 1)


MAIN_GROUP_MODELS = ("llama3-8b", "mistral-7b-v03", "qwen25-7b")


def summarize(out_root: Path, out_cells: Path, out_macro: Path,
              B: int, seed: int,
              main_models: tuple[str, ...] = MAIN_GROUP_MODELS,
              main_group: str = "main_7_8b",
              cell_seeds: bool = False) -> None:
    rows, boot_by_group = [], {}
    for path in sorted(out_root.glob("*/*/paired_context.jsonl")):
        tag = path.parents[1].name
        dataset = path.parent.name
        model_pair, variant = parse_tag(tag)
        records = _load_jsonl(path)
        if not records or any(
            record.get("scoring_protocol_version")
            != SCORING_PROTOCOL_VERSION
            for record in records
        ):
            raise RuntimeError(f"stale or incomplete scoring protocol: {path}")
        point = _point_metrics(records)
        boot = _bootstrap(records, B=B, seed=(
            cell_seed(seed, tag, dataset) if cell_seeds else seed + len(rows)
        ))
        analysis_group = (
            main_group if model_pair in main_models else model_pair
        )
        rows.append({
            "model_pair": model_pair,
            "variant": variant,
            "analysis_group": analysis_group,
            "dataset": dataset,
            **point,
            **_ci_columns(boot),
        })
        boot_by_group.setdefault((analysis_group, variant), []).append(boot)

    cells = pd.DataFrame(rows).sort_values(["variant", "model_pair", "dataset"])
    expected = {
        (main_group, "rlhf"): 4 * len(main_models),
        (main_group, "base"): 4 * len(main_models),
        ("qwen25-14b", "rlhf"): 4,
        ("qwen25-32b", "rlhf"): 4,
        ("qwen25-72b", "rlhf"): 4,
    }
    present = set(zip(cells["analysis_group"], cells["variant"]))
    for key, count in expected.items():
        if key not in present:
            continue
        actual = len(cells[
            (cells["analysis_group"] == key[0])
            & (cells["variant"] == key[1])
        ])
        if actual != count:
            raise RuntimeError(
                f"paired summary expected {count} cells for {key}, found {actual}"
            )
    out_cells.parent.mkdir(parents=True, exist_ok=True)
    cells.to_csv(out_cells, index=False)

    macro_rows = []
    for (analysis_group, variant), boots in sorted(boot_by_group.items()):
        group = cells[
            (cells["analysis_group"] == analysis_group)
            & (cells["variant"] == variant)
        ]
        macro = {
            "analysis_group": analysis_group,
            "variant": variant,
            "n_cells": int(len(group)),
        }
        numeric_cols = [c for c in group.select_dtypes(include=[np.number]).columns
                        if not c.endswith("_ci_lo") and not c.endswith("_ci_hi")]
        for col in numeric_cols:
            macro[col] = float(group[col].mean())
        for key in boots[0]:
            arr = np.mean(np.stack([b[key] for b in boots], axis=0), axis=0)
            lo, hi = np.nanpercentile(arr, [2.5, 97.5])
            macro[f"{key}_ci_lo"] = float(lo)
            macro[f"{key}_ci_hi"] = float(hi)
        macro["ece_sign_flips"] = int(np.sum(
            np.sign(group["g_bare"].to_numpy() + TIE_EPS)
            != np.sign(group["g_prefix"].to_numpy() + TIE_EPS)
        ))
        macro["auroc_sign_flips"] = int(np.sum(
            np.sign(group["g_bare_auroc"].to_numpy() + TIE_EPS)
            != np.sign(group["g_prefix_auroc"].to_numpy() + TIE_EPS)
        ))
        macro["ece_assistant_slot_sign_flips"] = int(np.sum(
            np.sign(group["g_bare_assistant_slot"].to_numpy() + TIE_EPS)
            != np.sign(group["g_prefix"].to_numpy() + TIE_EPS)
        ))
        macro["auroc_assistant_slot_sign_flips"] = int(np.sum(
            np.sign(group["g_bare_assistant_slot_auroc"].to_numpy() + TIE_EPS)
            != np.sign(group["g_prefix_auroc"].to_numpy() + TIE_EPS)
        ))
        macro_rows.append(macro)
    pd.DataFrame(macro_rows).to_csv(out_macro, index=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_root", type=Path, default=Path("results"))
    ap.add_argument("--out_root", type=Path, default=Path("results_paired_context"))
    ap.add_argument("--out_cells", type=Path,
                    default=Path("results_csv/paired_context_cells.csv"))
    ap.add_argument("--out_macro", type=Path,
                    default=Path("results_csv/paired_context_macro.csv"))
    ap.add_argument("--model_pairs", nargs="*",
                    default=["llama3-8b", "mistral-7b-v03", "qwen25-7b"])
    ap.add_argument("--variants", nargs="*", default=["rlhf"],
                    choices=["base", "rlhf"])
    ap.add_argument("--datasets", nargs="*", default=DATASETS)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--B", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--main_models", nargs="*", default=list(MAIN_GROUP_MODELS),
                    help="Model pairs pooled into the main macro group.")
    ap.add_argument("--main_group", default="main_7_8b",
                    help="Name of the pooled main analysis group.")
    ap.add_argument("--summarize_only", action="store_true")
    ap.add_argument("--cell_seeds", action="store_true",
                    help="Seed each cell's bootstrap from its identity "
                         "(model, dataset) instead of its iteration order.")
    ap.add_argument("--skip_summary", action="store_true",
                    help="Score cells only; run summarize in a later pass.")
    ap.add_argument("--source_file", default="verbalized_primary.jsonl",
                    help="Generation file to read inside each cell directory.")
    ap.add_argument("--verb_spec", default="primary",
                    choices=sorted(VERBALIZED_CONDITIONS),
                    help="Elicitation prompt that produced --source_file; it "
                         "also defines the prompted scoring context.")
    ap.add_argument("--require_format_marker", action="store_true",
                    help="Keep only outputs that contain an explicit "
                         "'Probability:' marker.")
    args = ap.parse_args()

    if not args.summarize_only:
        for pair in args.model_pairs:
            for variant in args.variants:
                if pair not in MODEL_PAIRS or variant not in MODEL_PAIRS[pair]:
                    continue
                tag = f"{pair}-{variant}"
                pending = []
                for dataset in args.datasets:
                    source = args.results_root / tag / dataset / args.source_file
                    target = args.out_root / tag / dataset / "paired_context.jsonl"
                    if source.exists() and (args.overwrite or not target.exists()):
                        pending.append((dataset, source, target))
                if not pending:
                    continue

                model_id = MODEL_PAIRS[pair][variant]
                print(f"[load] {model_id}")
                tokenizer, model = _load_model(model_id)
                for dataset, source, target in pending:
                    print(f"[score] {tag}/{dataset}")
                    run_cell(model, tokenizer, source, target,
                             batch_size=args.batch_size, limit=args.limit,
                             verb_spec=VERBALIZED_CONDITIONS[args.verb_spec],
                             require_format_marker=args.require_format_marker)
                del model
                torch.cuda.empty_cache()

    if args.skip_summary:
        print("[done] scoring only; summary skipped")
        return

    summarize(args.out_root, args.out_cells, args.out_macro, B=args.B, seed=args.seed,
              main_models=tuple(args.main_models), main_group=args.main_group,
              cell_seeds=args.cell_seeds)
    print(f"[done] {args.out_cells} | {args.out_macro}")


if __name__ == "__main__":
    main()
