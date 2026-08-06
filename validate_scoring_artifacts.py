"""Acceptance checks for the corrected fixed-answer scoring artifacts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from paired_context import SCORING_PROTOCOL_VERSION


ROOT = Path(__file__).resolve().parent
DATASETS = {"triviaqa", "sciq", "truthfulqa", "mmlu"}
MAIN_PAIRS = {"llama3-8b", "mistral-7b-v03", "qwen25-7b"}
ALL_PAIRED = MAIN_PAIRS | {"qwen25-14b", "qwen25-32b"}

# Computed before the scoring-only reruns.  These cover every field that must
# remain immutable while the likelihood fields are replaced.
EXPECTED_INVARIANT_DIGESTS = {
    "paired": "3f0a2cacdc219e9baf91174d4225f82ff397f0ab96f7158e88b8515eff179b1d",
    "reciprocal_short": "11827825c3a8fe63ed9147505574883bb307f8d72cef8410679ffd33cf3b026b",
    "reciprocal_legacy": "230aa74c9ce29c6b003703e04f652307b303b4334fa19e310fd50af1666b588d",
    "mc": "d8c767e86211550291f9281f4a702f5935476b19718bf9c7a07946d906d1bc94",
}
INVARIANT_FIELDS = (
    "qid",
    "parsed_guess",
    "parsed_confidence",
    "correct",
    "gold_answers",
    "gold_letter",
    "question_block",
    "raw_prompt",
    "raw_output",
    "confidence_raw_output",
    "answer_origin",
)


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def invariant_digest(paths: list[Path]) -> str:
    digest = hashlib.sha256()
    for path in paths:
        for record in load_jsonl(path):
            payload = {key: record.get(key) for key in INVARIANT_FIELDS}
            digest.update(
                json.dumps(
                    payload, sort_keys=True, ensure_ascii=False
                ).encode()
            )
    return digest.hexdigest()


def assert_common(path: Path, records: list[dict]) -> None:
    assert records, f"empty cell: {path}"
    qids = [record["qid"] for record in records]
    assert len(qids) == len(set(qids)), f"duplicate qid: {path}"
    assert all(
        record.get("scoring_protocol_version") == SCORING_PROTOCOL_VERSION
        for record in records
    ), f"stale protocol: {path}"
    for record in records:
        for field in (
            "target_text_natural",
            "target_text_labeled_slot",
            "target_token_ids_natural",
            "target_token_ids_labeled_slot",
        ):
            assert record.get(field) is not None, f"missing {field}: {path}"
        assert record["target_text_natural"] == record["parsed_guess"].strip()
        assert record["target_text_labeled_slot"] == (
            " " + record["parsed_guess"].strip()
        )
        for key, value in record.items():
            if key.startswith(("tspan_", "tfirst_")):
                assert value is not None and 0.0 <= value <= 1.0, (
                    f"invalid score {key}={value}: {path}"
                )


def validate_paired() -> list[Path]:
    paths = sorted(
        (ROOT / "results_paired_context").glob(
            "*-rlhf/*/paired_context.jsonl"
        )
    )
    assert len(paths) == 20, f"expected 20 paired cells, found {len(paths)}"
    observed: dict[str, set[str]] = {}
    for path in paths:
        pair = path.parents[1].name.removesuffix("-rlhf")
        dataset = path.parent.name
        observed.setdefault(pair, set()).add(dataset)
        records = load_jsonl(path)
        assert_common(path, records)
        for record in records:
            assert record["target_token_count_bare"] == len(
                record["target_token_ids_natural"]
            )
            assert record["target_token_count_bare_assistant_slot"] == len(
                record["target_token_ids_labeled_slot"]
            )
            assert record["target_token_count_prefix"] == len(
                record["target_token_ids_labeled_slot"]
            )
    assert set(observed) == ALL_PAIRED
    assert all(datasets == DATASETS for datasets in observed.values())
    return paths


def validate_reciprocal(dirname: str, source_mode: str) -> list[Path]:
    paths = sorted(
        (ROOT / dirname).glob("*-rlhf/*/reciprocal_control.jsonl")
    )
    assert len(paths) == 12, (
        f"expected 12 reciprocal cells in {dirname}, found {len(paths)}"
    )
    for path in paths:
        records = load_jsonl(path)
        assert_common(path, records)
        assert all(
            record["answer_origin"] == source_mode for record in records
        ), f"answer-origin mismatch: {path}"
        for record in records:
            assert record["target_token_count_origin"] == len(
                record["target_token_ids_natural"]
            )
            assert record[
                "target_token_count_origin_assistant_slot"
            ] == len(record["target_token_ids_labeled_slot"])
            assert record["target_token_count_prompted"] == len(
                record["target_token_ids_labeled_slot"]
            )
    return paths


def validate_mc() -> list[Path]:
    paths = sorted(
        (ROOT / "results_mc_option_control").glob(
            "*-rlhf/*/mc_option_control.jsonl"
        )
    )
    assert len(paths) == 6, f"expected 6 MC cells, found {len(paths)}"
    for path in paths:
        records = load_jsonl(path)
        scored = [record for record in records if record.get("parsed_guess")]
        assert_common(path, scored)
        for record in scored:
            assert record["target_token_count_bare"] == len(
                record["target_token_ids_natural"]
            )
            assert record[
                "target_token_count_bare_assistant_slot"
            ] == len(record["target_token_ids_labeled_slot"])
            assert record["target_token_count_prompted"] == len(
                record["target_token_ids_labeled_slot"]
            )
    return paths


def main() -> None:
    groups = {
        "paired": validate_paired(),
        "reciprocal_short": validate_reciprocal(
            "results_reciprocal_control_short", "bare_short"
        ),
        "reciprocal_legacy": validate_reciprocal(
            "results_reciprocal_control", "bare"
        ),
        "mc": validate_mc(),
    }
    for name, paths in groups.items():
        actual = invariant_digest(paths)
        expected = EXPECTED_INVARIANT_DIGESTS[name]
        assert actual == expected, (
            f"immutable-field digest changed for {name}: "
            f"expected {expected}, got {actual}"
        )
        print(f"{name}: {len(paths)} cells, invariant digest {actual} [OK]")


if __name__ == "__main__":
    main()
