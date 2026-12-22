"""Answer extraction, scoring and paired accuracy statistics."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from typing import Optional, Sequence

# Thousands separators must be well formed, so "18," at a sentence end is 18.
_NUMBER = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?")
_Z_95 = 1.959963984540054


@dataclass(frozen=True, slots=True)
class ExtractedAnswer:
    """The number a response committed to, and how it was found."""

    value: Optional[str]
    method: Optional[str]  # "boxed", "last_number", or None when nothing found


@dataclass(frozen=True, slots=True)
class AccuracySummary:
    """Fraction of questions answered correctly, with a 95% Wilson interval."""

    count: int
    correct: int
    accuracy: float
    ci_low: float
    ci_high: float


@dataclass(frozen=True, slots=True)
class PairedAccuracy:
    """Two systems scored on the same questions, compared question by question.

    ``difference`` is candidate accuracy minus baseline accuracy. Only questions
    where the systems disagree carry information about which is better, so the
    McNemar test uses just ``baseline_only`` and ``candidate_only``.
    """

    count: int
    both_correct: int
    baseline_only: int
    candidate_only: int
    both_wrong: int
    difference: float
    difference_ci_low: float
    difference_ci_high: float
    mcnemar_p_value: float


def _last_boxed(text: str) -> Optional[str]:
    """Return the contents of the last ``\\boxed{...}``, allowing nested braces."""
    start = text.rfind("\\boxed")
    while start != -1:
        cursor = start + len("\\boxed")
        while cursor < len(text) and text[cursor] == " ":
            cursor += 1
        if cursor < len(text) and text[cursor] == "{":
            depth = 0
            for end in range(cursor, len(text)):
                if text[end] == "{":
                    depth += 1
                elif text[end] == "}":
                    depth -= 1
                    if depth == 0:
                        return text[cursor + 1 : end]
        start = text.rfind("\\boxed", 0, start)
    return None


def normalize_number(text: str) -> Optional[str]:
    """Canonical decimal text, so "1,000", "1000.00" and "1000" compare equal."""
    try:
        value = Decimal(text.replace(",", "").strip())
    except InvalidOperation:
        return None
    if not value.is_finite():
        return None
    if value == value.to_integral_value():
        return str(int(value))
    return format(value.normalize(), "f")


def _last_number(text: str) -> Optional[str]:
    matches = _NUMBER.findall(text)
    return normalize_number(matches[-1]) if matches else None


def extract_final_answer(text: str) -> ExtractedAnswer:
    """Find the final numeric answer in a model response.

    The prompt asks for ``\\boxed{}``. Inside the last box the last number wins,
    so ``\\boxed{12 + 6 = 18}`` and ``\\boxed{\\$18}`` both give 18. Without a box,
    the last number in the response is used.
    """
    boxed = _last_boxed(text)
    if boxed is not None:
        value = _last_number(boxed)
        if value is not None:
            return ExtractedAnswer(value=value, method="boxed")
    value = _last_number(text)
    if value is not None:
        return ExtractedAnswer(value=value, method="last_number")
    return ExtractedAnswer(value=None, method=None)


def answers_match(predicted: Optional[str], gold: str) -> bool:
    """Exact numeric equality after normalization."""
    if predicted is None:
        return False
    expected = normalize_number(gold)
    return expected is not None and normalize_number(predicted) == expected


def wilson_interval(correct: int, count: int) -> tuple[float, float]:
    """95% Wilson score interval for a proportion; stays inside [0, 1]."""
    if count <= 0:
        raise ValueError("count must be positive")
    if not 0 <= correct <= count:
        raise ValueError("correct must be between 0 and count")
    p = correct / count
    z2 = _Z_95 * _Z_95
    denominator = 1 + z2 / count
    centre = (p + z2 / (2 * count)) / denominator
    half = (_Z_95 / denominator) * math.sqrt(
        p * (1 - p) / count + z2 / (4 * count * count)
    )
    return max(0.0, centre - half), min(1.0, centre + half)


def mcnemar_exact_p(baseline_only: int, candidate_only: int) -> float:
    """Two-sided exact McNemar test (binomial test on the discordant pairs)."""
    discordant = baseline_only + candidate_only
    if discordant == 0:
        return 1.0
    smaller = min(baseline_only, candidate_only)
    tail = sum(math.comb(discordant, i) for i in range(smaller + 1))
    return float(min(Fraction(1), Fraction(2 * tail, 2**discordant)))


def summarize_accuracy(correct: Sequence[bool]) -> AccuracySummary:
    """Accuracy and its 95% interval for one system."""
    count = len(correct)
    hits = sum(bool(item) for item in correct)
    low, high = wilson_interval(hits, count)
    return AccuracySummary(
        count=count,
        correct=hits,
        accuracy=hits / count,
        ci_low=low,
        ci_high=high,
    )


def compare_paired_accuracy(
    baseline: Sequence[bool], candidate: Sequence[bool]
) -> PairedAccuracy:
    """Compare two systems on identical questions in identical order."""
    if len(baseline) != len(candidate) or not baseline:
        raise ValueError("paired accuracy needs two equal, non-empty sequences")
    pairs = list(zip(map(bool, baseline), map(bool, candidate)))
    count = len(pairs)
    both_correct = sum(a and b for a, b in pairs)
    baseline_only = sum(a and not b for a, b in pairs)
    candidate_only = sum(b and not a for a, b in pairs)
    both_wrong = count - both_correct - baseline_only - candidate_only
    difference = (candidate_only - baseline_only) / count
    # Wald interval for a difference of paired proportions.
    variance = (
        baseline_only + candidate_only - (candidate_only - baseline_only) ** 2 / count
    )
    half = _Z_95 * math.sqrt(max(0.0, variance)) / count
    return PairedAccuracy(
        count=count,
        both_correct=both_correct,
        baseline_only=baseline_only,
        candidate_only=candidate_only,
        both_wrong=both_wrong,
        difference=difference,
        difference_ci_low=difference - half,
        difference_ci_high=difference + half,
        mcnemar_p_value=mcnemar_exact_p(baseline_only, candidate_only),
    )
