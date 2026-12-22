"""Tests for GSM8K loading, answer extraction and paired accuracy statistics."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from inference_os.metrics.accuracy import (
    answers_match,
    compare_paired_accuracy,
    extract_final_answer,
    mcnemar_exact_p,
    summarize_accuracy,
    wilson_interval,
)
from inference_os.workloads.gsm8k import (
    file_sha256,
    load_gsm8k,
    parse_gold_answer,
    render_gsm8k_prompt,
)


@pytest.mark.parametrize(
    ("text", "value", "method"),
    [
        ("so she makes \\boxed{18} dollars.", "18", "boxed"),
        ("\\boxed{\\$1,234.00}", "1234", "boxed"),
        ("\\boxed{12 + 6 = 18}", "18", "boxed"),
        ("\\boxed{\\text{5 hours}}", "5", "boxed"),
        ("$\\boxed{ -3 }$", "-3", "boxed"),
        ("first \\boxed{4} then \\boxed{9}", "9", "boxed"),
        ("The answer is 42.", "42", "last_number"),
        ("sold 18, kept 4,", "4", "last_number"),
        ("\\boxed{none} but 7 apples", "7", "last_number"),
        ("no digits here", None, None),
    ],
)
def test_extract_final_answer(text: str, value: str | None, method: str | None) -> None:
    extracted = extract_final_answer(text)
    assert (extracted.value, extracted.method) == (value, method)


def test_answers_match_numerically() -> None:
    assert answers_match("1234", "1,234")
    assert answers_match("18.0", "18")
    assert not answers_match("18.5", "18")
    assert not answers_match(None, "18")


def test_wilson_interval_and_summary() -> None:
    low, high = wilson_interval(1000, 1319)
    assert low == pytest.approx(0.7343, abs=1e-4)
    assert high == pytest.approx(0.7805, abs=1e-4)
    assert wilson_interval(0, 10)[0] == 0.0
    assert wilson_interval(10, 10)[1] == pytest.approx(1.0)
    summary = summarize_accuracy([True, True, False, True])
    assert (summary.count, summary.correct, summary.accuracy) == (4, 3, 0.75)
    with pytest.raises(ValueError):
        wilson_interval(5, 4)


def test_mcnemar_exact() -> None:
    assert mcnemar_exact_p(0, 0) == 1.0
    assert mcnemar_exact_p(0, 10) == pytest.approx(2 / 1024)
    assert mcnemar_exact_p(5, 5) == 1.0
    assert mcnemar_exact_p(30, 45) == pytest.approx(0.1053, abs=1e-4)


def test_compare_paired_accuracy() -> None:
    paired = compare_paired_accuracy(
        [True, True, False, False, True], [True, False, True, False, False]
    )
    assert (paired.both_correct, paired.baseline_only) == (1, 2)
    assert (paired.candidate_only, paired.both_wrong) == (1, 1)
    assert paired.difference == pytest.approx(-0.2)
    assert paired.difference_ci_low < paired.difference < paired.difference_ci_high
    with pytest.raises(ValueError):
        compare_paired_accuracy([True], [True, False])


def test_load_gsm8k_checks_hash(tmp_path: Path) -> None:
    path = tmp_path / "test.jsonl"
    rows = [{"question": "Q one?", "answer": "steps\n#### 1,200"}]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    items = load_gsm8k(path, expected_sha256=file_sha256(path))
    assert (items[0].index, items[0].gold) == (0, "1200")
    with pytest.raises(ValueError, match="sha256"):
        load_gsm8k(path, expected_sha256="0" * 64)
    with pytest.raises(ValueError, match="####"):
        parse_gold_answer("no marker")


def test_committed_gsm8k_test_split() -> None:
    items = load_gsm8k(
        "data/gsm8k/test.jsonl",
        expected_sha256=(
            "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14"
        ),
    )
    assert len(items) == 1319
    assert items[0].gold == "18"
    assert all(item.gold.lstrip("-").isdigit() for item in items)


def test_render_gsm8k_prompt_uses_chat_template() -> None:
    class Template:
        def apply_chat_template(self, messages: list[dict[str, str]]) -> str:
            return f"[{messages[0]['role']}] {messages[0]['content']} [assistant]"

        def encode(self, text: str) -> list[int]:
            return [0] * len(text.split())

    prompt = render_gsm8k_prompt(Template(), "What is 2+2?", "Box it.")
    assert prompt == "[user] What is 2+2?\nBox it. [assistant]"
