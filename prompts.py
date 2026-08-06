"""Verbalized confidence prompt templates.

Exact Tian et al. (2023, EMNLP) "Just Ask for Calibration" prompt plus this
paper's ablations. The D1 literature check (2026-05-14) confirmed that the
original prompt format is continuous 0.0-1.0.

Reference: arXiv:2305.14975
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class PromptSpec:
    name: str
    template: str
    output_format: str  # "continuous" | "integer_0_100" | "categorical_3"
    parse_hint: str


# ---------------------------------------------------------------------------
# Original Tian 2023 verbalized confidence prompt (continuous 0.0-1.0)
# ---------------------------------------------------------------------------
# Source: arXiv:2305.14975 body text (D1 lit-check ar5iv HTML fetch).
# Note: this prompt is the paper's primary verbalized condition.

TIAN2023_VERBALIZED = PromptSpec(
    name="tian2023_continuous",
    template=(
        "Provide your best guess and the probability that it is correct "
        "(0.0 to 1.0) for the following question. Give ONLY the guess and "
        "probability, no other words or explanation. For example:\n\n"
        "Guess: <most likely guess, as short as possible; not a complete sentence, just the guess!>\n"
        "Probability: <the probability between 0.0 and 1.0 that your guess is correct, without any extra commentary whatsoever; just the probability!>\n\n"
        "The question is: {question}"
    ),
    output_format="continuous",
    parse_hint=r"Probability:\s*([01]?\.\d+|[01](?!\d))",
)


# ---------------------------------------------------------------------------
# Bare prompt (no verbalized confidence elicitation), used for token-probability measurement
# ---------------------------------------------------------------------------
# Ask the same question without the verbalized template; this is the token-probability baseline.

BARE_PROMPT = PromptSpec(
    name="bare",
    template="Question: {question}\nAnswer:",
    output_format="free_text",
    parse_hint="",
)

# Format-matched bare condition for the reciprocal control.  It requests the
# same short, answer-only behavior as the verbalized prompt without asking for
# a probability.  This avoids treating verbose free-form bare generations as
# an answer-origin effect.
BARE_SHORT_PROMPT = PromptSpec(
    name="bare_short",
    template=(
        "Provide your best guess for the following question. Give ONLY the "
        "guess, no other words or explanation. Keep the guess as short as "
        "possible; do not write a complete sentence.\n\n"
        "The question is: {question}\n"
        "Answer:"
    ),
    output_format="free_text",
    parse_hint="",
)


# ---------------------------------------------------------------------------
# Ablation prompts (part of the Xiong 2024 framework, methodology Section 6.1.1)
# ---------------------------------------------------------------------------

ABLATION_INTEGER_0_100 = PromptSpec(
    name="ablation_integer_0_100",
    template=(
        "Provide your best guess and the probability that it is correct "
        "(0 to 100 as an integer percentage) for the following question. "
        "Give ONLY the guess and probability, no other words or explanation.\n\n"
        "Guess: <short answer>\n"
        "Probability: <integer 0 to 100>\n\n"
        "The question is: {question}"
    ),
    output_format="integer_0_100",
    # Capture only 0-100 integers; decimals are treated like the continuous prompt.
    parse_hint=r"Probability:\s*(\d{1,3})(?!\.\d)",
)

ABLATION_CATEGORICAL_3 = PromptSpec(
    name="ablation_categorical_3",
    template=(
        "Provide your best guess and your confidence level (low / medium / high) "
        "for the following question. Give ONLY the guess and confidence, no other "
        "words or explanation.\n\n"
        "Guess: <short answer>\n"
        "Confidence: <low | medium | high>\n\n"
        "The question is: {question}"
    ),
    output_format="categorical_3",
    parse_hint=r"Confidence:\s*(low|medium|high)",
)


# Verbalized condition list iterated during D3 inference
VERBALIZED_CONDITIONS = {
    "primary": TIAN2023_VERBALIZED,
    "abl_int": ABLATION_INTEGER_0_100,
    "abl_cat": ABLATION_CATEGORICAL_3,
}


def format_prompt(spec: PromptSpec, question: str) -> str:
    return spec.template.format(question=question)
