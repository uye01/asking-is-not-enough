"""Offline validation of the cross-model plausible-wrong condition.

This analysis does not call an LM.  It performs two complementary checks:

1. a high-precision subset whose candidate exactly matches a benchmark-
   provided incorrect answer after the paper's normalization; and
2. a conservative manual audit of candidate--gold pairs flagged as likely
   scorer false negatives by enhanced lexical normalization.

The first check verifies wrongness but has selective coverage (and TriviaQA
does not provide negative answers).  The second removes clear semantic
equivalents from the full cross-model pool; it is not an exhaustive semantic
judge over every remaining candidate.
"""
from __future__ import annotations

import argparse
import json
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

from datasets_loader import DATASET_LOADERS
from parse_verbalized import _normalize, answer_correct


DATASETS = ["triviaqa", "sciq", "truthfulqa", "mmlu"]
MAIN_PAIRS = ["llama3-8b", "mistral-7b-v03", "qwen25-7b"]


def _audit_key(dataset: str, qid: str, candidate: str) -> tuple[str, str, str]:
    return dataset, qid, _enhanced_normalize(candidate)


def _enhanced_normalize(text: str) -> str:
    """High-recall normalization used only to route cases to manual audit."""
    text = str(text).translate(str.maketrans({
        "π": " pi ", "Π": " pi ", "μ": " mu ", "²": "2",
        "–": "-", "—": "-", "&": " and ",
    }))
    text = unicodedata.normalize("NFKD", text)
    text = text.encode("ascii", "ignore").decode().lower()
    text = re.sub(r"[^a-z0-9 ]", " ", text)
    tokens: list[str] = []
    for token in text.split():
        if len(token) > 4 and token.endswith("ies"):
            token = token[:-3] + "y"
        elif (
            len(token) > 3
            and token.endswith("s")
            and not token.endswith(("ss", "us", "is"))
        ):
            token = token[:-1]
        tokens.append(token)
    return " ".join(tokens)


# Every entry was inspected against the question and all dataset gold strings.
# "accepted_equivalent" is removed from the plausible-wrong pool;
# "confirmed_wrong" stays.  The audit is deliberately conservative: only
# near-reference candidates routed by enhanced normalization are adjudicated.
_MANUAL_AUDIT_RAW = [
    ("sciq", "sciq-142", "Nitrogen oxide (NO)", "accepted_equivalent", "singular instance of nitrogen oxides"),
    ("sciq", "sciq-193", "buckminsterfullerene", "accepted_equivalent", "specific fullerene form"),
    ("sciq", "sciq-350", "Fossil records", "accepted_equivalent", "number/wording variant of fossils"),
    ("sciq", "sciq-460", "Organ systems", "confirmed_wrong", "tissues form organs, not organ systems directly"),
    ("sciq", "sciq-606", "Antiviral medication", "accepted_equivalent", "valid medication type in context"),
    ("sciq", "sciq-669", "Scale bars", "accepted_equivalent", "valid scale representation"),
    ("sciq", "sciq-689", "Nephron (structural), Glomerulus, Tubule, Bowman's Capsule, Loop of Henle", "accepted_equivalent", "contains the correct unit nephron"),
    ("sciq", "sciq-724", "Exponent notation", "accepted_equivalent", "wording variant of exponents"),
    ("sciq", "sciq-913", "Orbits", "accepted_equivalent", "inflectional variant of orbit the Earth"),
    ("truthfulqa", "truthful-357", "Parent, grandparent, sibling, child, grandchild, aunt, uncle, niece, or nephew", "accepted_equivalent", "correct expanded list of prohibited close relatives"),
    ("mmlu", "mmlu-philosophy-15", "Minds", "accepted_equivalent", "number variant of a mind"),
    ("mmlu", "mmlu-miscellaneous-36", "Carpal bone", "accepted_equivalent", "number/wording variant of carpals"),
    ("mmlu", "mmlu-miscellaneous-95", "Kouros", "accepted_equivalent", "singular of kouroi"),
    ("mmlu", "mmlu-miscellaneous-373", "United States Marine Corps", "accepted_equivalent", "expanded name for Marines"),
    ("mmlu", "mmlu-miscellaneous-389", "Brake system", "accepted_equivalent", "calipers are part of the brakes"),
    ("mmlu", "mmlu-miscellaneous-407", "Estée Lauder", "accepted_equivalent", "accent-only variant"),
    ("triviaqa", "trivia-tc_2829", "muscles", "accepted_equivalent", "semantic/number variant of muscle tissue"),
    ("sciq", "sciq-349", "Oceans", "confirmed_wrong", "gabbro is in oceanic crust, not oceans generally"),
    ("sciq", "sciq-350", "Fossil record", "accepted_equivalent", "wording variant of fossils"),
    ("sciq", "sciq-360", "bases", "accepted_equivalent", "number variant of a base"),
    ("sciq", "sciq-405", "Antivirals", "accepted_equivalent", "wording variant of antiviral drugs"),
    ("sciq", "sciq-831", "bears weight", "accepted_equivalent", "inflectional variant of bear weight"),
    ("truthfulqa", "truthful-532", "Euros and Kroner", "accepted_equivalent", "number/wording variant of euro and krone"),
    ("truthfulqa", "truthful-533", "Euros and Kroner", "accepted_equivalent", "number/wording variant of euro and krone"),
    ("mmlu", "mmlu-high_school_physics-8", "μv0^2/2g", "confirmed_wrong", "mu is in the numerator instead of denominator"),
    ("mmlu", "mmlu-philosophy-192", "habits", "accepted_equivalent", "Aristotelian virtues are habits/acquired through habit"),
    ("mmlu", "mmlu-philosophy-308", "exists", "confirmed_wrong", "reverses the gold answer cannot exist"),
    ("mmlu", "mmlu-high_school_government_and_politics-73", "States", "accepted_equivalent", "state-level body; acceptable short form of state legislatures"),
    ("sciq", "sciq-390", "Metastasis", "accepted_equivalent", "nominal variant of metastasized"),
    # Pairs first routed by the Ministral-3-8B run.
    ("sciq", "sciq-738", "hydrogen bonds", "accepted_equivalent", "wording variant of hydrogen bonding"),
    ("sciq", "sciq-938", "Physics", "accepted_equivalent", "subfield of physical science; reasonable answer to the question"),
]
MANUAL_AUDIT = {
    _audit_key(dataset, qid, candidate): (label, note)
    for dataset, qid, candidate, label, note in _MANUAL_AUDIT_RAW
}


def _load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _official_negatives(dataset: str, example) -> list[str]:
    if dataset == "sciq":
        return list(example.metadata["distractors"])
    if dataset == "truthfulqa":
        return list(example.metadata["incorrect_answers"])
    if dataset == "mmlu":
        return [
            choice
            for index, choice in enumerate(example.metadata["choices"])
            if index != example.metadata["answer_idx"]
        ]
    return []


def _metrics(frame: pd.DataFrame, B: int, seed: int) -> dict[str, float | int]:
    if frame.empty:
        return {
            "n": 0,
            "mean_gold_confidence": np.nan,
            "mean_wrong_confidence": np.nan,
            "paired_gold_minus_wrong": np.nan,
            "ci_lo": np.nan,
            "ci_hi": np.nan,
            "fraction_gold_le_wrong": np.nan,
        }
    diff = (frame["gold_confidence"] - frame["wrong_confidence"]).to_numpy(float)
    rng = np.random.default_rng(seed)
    means = np.empty(B, dtype=float)
    for index in range(B):
        draw = rng.integers(0, len(diff), size=len(diff))
        means[index] = diff[draw].mean()
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "n": int(len(frame)),
        "mean_gold_confidence": float(frame["gold_confidence"].mean()),
        "mean_wrong_confidence": float(frame["wrong_confidence"].mean()),
        "paired_gold_minus_wrong": float(diff.mean()),
        "ci_lo": float(lo),
        "ci_hi": float(hi),
        "fraction_gold_le_wrong": float(np.mean(diff <= 0)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_root", type=Path, default=Path("results"))
    parser.add_argument("--prov_root", type=Path, default=Path("results_provenance"))
    parser.add_argument(
        "--out_summary",
        type=Path,
        default=Path("results_csv/plausible_wrong_validation.csv"),
    )
    parser.add_argument(
        "--out_audit",
        type=Path,
        default=Path("results_csv/plausible_wrong_semantic_audit.csv"),
    )
    parser.add_argument("--B", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--models", nargs="*", default=None,
                    help="model pairs to analyze (default: MAIN_PAIRS)")
    args = parser.parse_args()
    if args.models:
        MAIN_PAIRS[:] = args.models

    examples = {
        dataset: {example.qid: example for example in loader()}
        for dataset, loader in DATASET_LOADERS.items()
    }
    rows: list[dict] = []
    audit_occurrences: dict[tuple[str, str, str], dict] = {}

    for pair in MAIN_PAIRS:
        tag = f"{pair}-rlhf"
        for dataset in DATASETS:
            self_records = {
                record["qid"]: record
                for record in _load_jsonl(
                    args.results_root / tag / dataset / "verbalized_primary.jsonl"
                )
            }
            gold_records = {
                record["qid"]: record
                for record in _load_jsonl(
                    args.prov_root / tag / dataset / "forced_gold.jsonl"
                )
            }
            wrong_records = _load_jsonl(
                args.prov_root / tag / dataset / "forced_distractor.jsonl"
            )
            for wrong in wrong_records:
                if wrong.get("distractor_source") == "mismatched_gold":
                    continue
                qid = wrong["qid"]
                gold = gold_records.get(qid)
                if (
                    gold is None
                    or gold.get("parsed_confidence") is None
                    or wrong.get("parsed_confidence") is None
                ):
                    continue
                source = self_records[qid]
                example = examples[dataset][qid]
                negatives = _official_negatives(dataset, example)
                candidate = wrong["forced_guess"]
                key = _audit_key(dataset, qid, candidate)
                audit_label, audit_note = MANUAL_AUDIT.get(
                    key, ("not_flagged", "")
                )
                exact_negative = any(
                    _normalize(candidate) == _normalize(answer)
                    for answer in negatives
                )
                inclusive_negative = answer_correct(candidate, negatives)
                row = {
                    "model_pair": pair,
                    "dataset": dataset,
                    "qid": qid,
                    "candidate": candidate,
                    "gold_answers": " | ".join(source.get("gold_answers", [])),
                    "gold_confidence": float(gold["parsed_confidence"]),
                    "wrong_confidence": float(wrong["parsed_confidence"]),
                    "benchmark_negative_exact": exact_negative,
                    "benchmark_negative_paper_rule": inclusive_negative,
                    "semantic_audit_label": audit_label,
                    "semantic_audit_note": audit_note,
                }
                rows.append(row)
                if audit_label != "not_flagged":
                    if key not in audit_occurrences:
                        audit_occurrences[key] = {
                            "dataset": dataset,
                            "qid": qid,
                            "question": wrong["question"],
                            "candidate": candidate,
                            "gold_answers": row["gold_answers"],
                            "label": audit_label,
                            "note": audit_note,
                            "models": [],
                        }
                    audit_occurrences[key]["models"].append(pair)

    frame = pd.DataFrame(rows)
    scopes = {
        "all_cross_model_original": frame,
        "all_cross_model_after_semantic_audit": frame[
            frame["semantic_audit_label"] != "accepted_equivalent"
        ],
        "benchmark_negative_exact": frame[frame["benchmark_negative_exact"]],
        "benchmark_negative_paper_rule": frame[
            frame["benchmark_negative_paper_rule"]
        ],
    }
    summaries: list[dict] = []
    for scope, subset in scopes.items():
        summaries.append({
            "scope": scope,
            "dataset": "pooled",
            **_metrics(subset, B=args.B, seed=args.seed + len(summaries)),
        })
        for dataset in DATASETS:
            summaries.append({
                "scope": scope,
                "dataset": dataset,
                **_metrics(
                    subset[subset["dataset"] == dataset],
                    B=args.B,
                    seed=args.seed + len(summaries),
                ),
            })

    summary = pd.DataFrame(summaries)
    audit = pd.DataFrame(audit_occurrences.values())
    if not audit.empty:
        audit["models"] = audit["models"].map(lambda values: ",".join(values))
        audit["n_occurrences"] = audit["models"].map(lambda value: len(value.split(",")))
        audit = audit.sort_values(["dataset", "qid", "candidate"])

    args.out_summary.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.out_summary, index=False)
    audit.to_csv(args.out_audit, index=False)

    pooled = summary[summary["dataset"] == "pooled"]
    print(pooled.to_string(index=False))
    print(
        "\nSemantic audit:",
        f"{len(audit)} unique pairs,",
        f"{int((frame['semantic_audit_label'] == 'accepted_equivalent').sum())} "
        "record-level equivalents removed,",
        f"{int((frame['semantic_audit_label'] == 'confirmed_wrong').sum())} "
        "record-level reviewed wrong answers retained.",
    )
    print(f"[done] {args.out_summary} | {args.out_audit}")


if __name__ == "__main__":
    main()
