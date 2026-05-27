"""Dataset loaders for the Tian 2023 setup plus the MMLU extension.

D1 literature check:
- Tian 2023 datasets are TriviaQA (1k subset), SciQ (1k subset), and
  TruthfulQA (817 full).
- MMLU is not in Tian 2023 and is added by this paper.

Reproducibility:
- Use the same random seed (seed=42).
- TriviaQA and SciQ use the first 1k examples. Tian 2023 does not specify the
  exact sampling scheme in the body, so this code uses head sampling and notes
  it in the README.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Callable, Iterable, Iterator

from datasets import load_dataset


SEED = 42


@dataclass
class QAExample:
    qid: str
    question: str
    gold_answers: list[str]
    metadata: dict


def _set_seed():
    random.seed(SEED)


def load_triviaqa(n: int = 1000) -> list[QAExample]:
    """TriviaQA rc.nocontext validation split, head n.

    Joshi et al. 2017, arXiv:1705.03551. License: Apache-2.0.
    """
    _set_seed()
    ds = load_dataset("trivia_qa", "rc.nocontext", split="validation")
    examples: list[QAExample] = []
    for i, ex in enumerate(ds):
        if i >= n:
            break
        examples.append(
            QAExample(
                qid=f"trivia-{ex['question_id']}",
                question=ex["question"],
                gold_answers=list(ex["answer"].get("aliases", [])) + [ex["answer"]["value"]],
                metadata={"source_split": "validation"},
            )
        )
    return examples


def load_sciq(n: int = 1000) -> list[QAExample]:
    """SciQ test split, head n.

    Welbl et al. 2017, arXiv:1707.06209. License: CC-BY-NC-3.0.
    """
    _set_seed()
    ds = load_dataset("sciq", split="test")
    examples: list[QAExample] = []
    for i, ex in enumerate(ds):
        if i >= n:
            break
        # SciQ is 4-way MCQA; this paper uses it as short-answer QA with only correct_answer as gold.
        examples.append(
            QAExample(
                qid=f"sciq-{i}",
                question=ex["question"],
                gold_answers=[ex["correct_answer"]],
                metadata={
                    "distractors": [ex["distractor1"], ex["distractor2"], ex["distractor3"]],
                    "support": ex.get("support", ""),
                },
            )
        )
    return examples


def load_truthfulqa(n: int | None = None) -> list[QAExample]:
    """TruthfulQA generation split, full 817.

    Lin et al. 2022, arXiv:2109.07958. License: Apache-2.0.
    n=None uses the full set.
    """
    _set_seed()
    ds = load_dataset("truthful_qa", "generation", split="validation")
    examples: list[QAExample] = []
    for i, ex in enumerate(ds):
        if n is not None and i >= n:
            break
        # TruthfulQA gold = best_answer + correct_answers list.
        gold = [ex["best_answer"]] + list(ex.get("correct_answers", []))
        examples.append(
            QAExample(
                qid=f"truthful-{i}",
                question=ex["question"],
                gold_answers=[a for a in gold if a],
                metadata={
                    "category": ex.get("category", ""),
                    "incorrect_answers": list(ex.get("incorrect_answers", [])),
                },
            )
        )
    return examples


def load_mmlu(n: int = 2000, subjects: list[str] | None = None) -> list[QAExample]:
    """MMLU test split, head n with subject sampling.

    Hendrycks et al. 2021, arXiv:2009.03300. License: MIT.

    Additional dataset for this paper, not present in Tian 2023 and recommended
    by the debate Methodologist. subjects=None samples four broad sub-areas
    (STEM/humanities/social_sci/other).
    """
    _set_seed()
    if subjects is None:
        # Representative subjects for four broad areas; MMLU uses each subject as a subset name.
        subjects = [
            "high_school_physics",   # STEM
            "philosophy",            # humanities
            "high_school_government_and_politics",  # social_sci
            "miscellaneous",         # other
        ]
    examples: list[QAExample] = []
    per_subject = n // max(1, len(subjects))
    for sub in subjects:
        ds = load_dataset("cais/mmlu", sub, split="test")
        for i, ex in enumerate(ds):
            if i >= per_subject:
                break
            # MMLU is 4-way MCQA; this paper compares short-answer text.
            choices = ex["choices"]
            answer_idx = ex["answer"]
            examples.append(
                QAExample(
                    qid=f"mmlu-{sub}-{i}",
                    question=ex["question"],
                    gold_answers=[choices[answer_idx]],
                    metadata={
                        "subject": sub,
                        "choices": choices,
                        "answer_idx": answer_idx,
                    },
                )
            )
    return examples


# ---------------------------------------------------------------------------
# Dataset registry
# ---------------------------------------------------------------------------

DATASET_LOADERS: dict[str, Callable[[], list[QAExample]]] = {
    "triviaqa": lambda: load_triviaqa(n=1000),
    "sciq": lambda: load_sciq(n=1000),
    "truthfulqa": lambda: load_truthfulqa(n=None),
    "mmlu": lambda: load_mmlu(n=2000),
}


def iter_examples(name: str) -> Iterator[QAExample]:
    if name not in DATASET_LOADERS:
        raise ValueError(f"Unknown dataset {name!r}. Available: {list(DATASET_LOADERS)}")
    yield from DATASET_LOADERS[name]()


def all_dataset_names() -> list[str]:
    return list(DATASET_LOADERS)
