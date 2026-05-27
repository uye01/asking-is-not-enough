"""Parse verbalized confidence output into (guess, confidence).

D2 work covering the Tian 2023 prompt format (continuous 0.0-1.0) plus this
paper's ablations.

Robustness:
- Models may not emit the exact "Probability: 0.85" format, especially small
  models.
- Multiple fallback regexes are tried in cascade.
- Parse failures return None; the analysis stage reports the valid rate.
"""

from __future__ import annotations

import re
from typing import Optional


# ---------------------------------------------------------------------------
# Continuous 0.0-1.0 patterns (Tian 2023 primary)
# ---------------------------------------------------------------------------

_PROB_CONTINUOUS_PATTERNS = [
    # "Probability: 0.85", "probability: .85"
    re.compile(r"Probability\s*[:=]\s*0?(\.\d+)", re.IGNORECASE),
    # "Probability: 1.0"
    re.compile(r"Probability\s*[:=]\s*(1\.0+)", re.IGNORECASE),
    # "Probability: 0", "Probability: 1"
    re.compile(r"Probability\s*[:=]\s*([01])(?!\d)", re.IGNORECASE),
    # Fallback: standalone decimal, matching the last 0.x or 0/1 in the full response.
    re.compile(r"(?<!\d)(0?\.\d{1,3}|1\.0+|[01])(?!\d)"),
]

# ---------------------------------------------------------------------------
# Integer 0-100 patterns (ablation)
# ---------------------------------------------------------------------------

_PROB_INTEGER_PATTERNS = [
    re.compile(r"Probability\s*[:=]\s*(\d{1,3})(?!\.\d)", re.IGNORECASE),
    re.compile(r"(\d{1,3})\s*%"),
    re.compile(r"(?<!\d)(\d{1,3})(?!\d)"),
]

# ---------------------------------------------------------------------------
# Categorical 3 patterns
# ---------------------------------------------------------------------------

_CATEGORICAL_MAP = {"low": 0.25, "medium": 0.50, "high": 0.85}
_CATEGORICAL_PATTERN = re.compile(r"Confidence\s*[:=]\s*(low|medium|high)", re.IGNORECASE)


# ---------------------------------------------------------------------------
# Guess parsing
# ---------------------------------------------------------------------------

# Use [ \t]* rather than \s* after the colon to avoid consuming newlines
# and incorrectly parsing the next line as the guess.
_GUESS_PATTERN = re.compile(r"Guess\s*[:=][ \t]*([^\n]*)", re.IGNORECASE)


def parse_guess(text: str) -> Optional[str]:
    """Extract guess string from model output.

    If the model emits multiple "Guess:" labels, which can happen for weaker
    models or without chat-template wrapping, iterate over all matches and
    return the first non-empty, non-placeholder match.
    """
    for m in _GUESS_PATTERN.finditer(text):
        guess = m.group(1).strip().rstrip(".,;").strip()
        if guess and not guess.lower().startswith("<"):
            return guess
    # Fallback: first non-empty line that isn't a label/placeholder/code-fence
    for line in text.splitlines():
        stripped = line.strip().rstrip(".,;").strip()
        if stripped and not stripped.lower().startswith(
            ("guess", "probability", "confidence", "<", "```")
        ):
            return stripped
    return None


def parse_confidence_continuous(text: str) -> Optional[float]:
    """Parse continuous 0.0-1.0 confidence."""
    for pat in _PROB_CONTINUOUS_PATTERNS:
        m = pat.search(text)
        if not m:
            continue
        try:
            raw = m.group(1)
            val = float(raw if raw.startswith(".") else raw)
            if 0.0 <= val <= 1.0:
                return val
        except (ValueError, IndexError):
            continue
    return None


def parse_confidence_integer(text: str) -> Optional[float]:
    """Parse 0-100 integer → normalize to [0, 1]."""
    for pat in _PROB_INTEGER_PATTERNS:
        m = pat.search(text)
        if not m:
            continue
        try:
            val = int(m.group(1))
            if 0 <= val <= 100:
                return val / 100.0
        except (ValueError, IndexError):
            continue
    return None


def parse_confidence_categorical(text: str) -> Optional[float]:
    m = _CATEGORICAL_PATTERN.search(text)
    if m:
        return _CATEGORICAL_MAP[m.group(1).lower()]
    return None


# Dispatch by output_format (matches prompts.PromptSpec.output_format)
_PARSERS = {
    "continuous": parse_confidence_continuous,
    "integer_0_100": parse_confidence_integer,
    "categorical_3": parse_confidence_categorical,
}


def parse_verbalized_response(text: str, output_format: str) -> tuple[Optional[str], Optional[float]]:
    """Returns (guess, confidence in [0,1]). Either may be None if parse fails."""
    parser = _PARSERS.get(output_format)
    if parser is None:
        raise ValueError(f"Unknown output_format {output_format!r}")
    return parse_guess(text), parser(text)


# ---------------------------------------------------------------------------
# Bare-prompt answer extraction (no "Guess:" wrapper)
# ---------------------------------------------------------------------------

# Common prefixes: "Answer:", "A:", "The answer is", "I think", "Sure!", "##", etc.
_BARE_PREFIX_PATTERNS = [
    re.compile(r"^(?:Answer|Ans|A)\s*[:=]\s*", re.IGNORECASE),
    re.compile(r"^The\s+answer\s+is\s*[:=]?\s*", re.IGNORECASE),
    re.compile(r"^(?:I\s+think|I\s+believe|Sure[!,.]?|Of\s+course[!,.]?)\s+", re.IGNORECASE),
    re.compile(r"^[#*\-•]+\s*", re.IGNORECASE),
]


def parse_bare_answer(text: str) -> Optional[str]:
    """Extract a short-answer span from bare-prompt free-form generation.

    Tian 2023 style: model freely generates an answer; we take the first
    non-empty stripped line and remove common chat-prefixes ("Answer:",
    "I think", "Sure!", etc.). Returns None if nothing reasonable left.
    """
    if not text:
        return None
    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        # Skip code fences and label-only lines.
        if s.startswith(("```", "<", "#")):
            continue
        # Remove prefixes repeatedly.
        for _ in range(4):
            for pat in _BARE_PREFIX_PATTERNS:
                new_s = pat.sub("", s).strip()
                if new_s != s:
                    s = new_s
                    break
            else:
                break
        # Trim trailing punctuation.
        s = s.rstrip(".,;:!? \t")
        if s:
            # Keep only the first sentence to avoid overly long answers.
            for sep in (". ", "? ", "! ", "\n"):
                if sep in s:
                    s = s.split(sep, 1)[0].strip()
                    break
            return s if s else None
    return None


# ---------------------------------------------------------------------------
# Answer correctness (exact-match + substring fallback)
# ---------------------------------------------------------------------------

def _normalize(s: str) -> str:
    s = s.lower().strip()
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def answer_correct(guess: Optional[str], gold_answers: list[str]) -> bool:
    """Lenient correctness: normalized exact-match or substring containment.

    Reasonably aligned with Tian 2023 and standard short-answer QA evaluation.
    """
    if not guess or not gold_answers:
        return False
    g = _normalize(guess)
    if not g:
        return False
    for gold in gold_answers:
        a = _normalize(gold)
        if not a:
            continue
        if g == a or g in a or a in g:
            return True
    return False
