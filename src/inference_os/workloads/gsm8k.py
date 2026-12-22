"""GSM8K grade-school math questions for measuring answer quality."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

GSM8K_INSTRUCTION = (
    "Please reason step by step, and put your final answer within \\boxed{}."
)


class ChatTemplateTokenizer(Protocol):
    """A tokenizer that can render chat messages the way the model was trained."""

    def apply_chat_template(self, messages: list[dict[str, str]]) -> str: ...

    def encode(self, text: str) -> list[int]: ...


@dataclass(frozen=True, slots=True)
class GSM8KItem:
    """One question and its reference answer, kept in dataset order."""

    index: int
    question: str
    gold: str


def file_sha256(path: Path | str) -> str:
    """Hash a file so a run can prove which exact dataset it used."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_gold_answer(answer_text: str) -> str:
    """Return the final answer GSM8K places after ``####``, without commas."""
    if "####" not in answer_text:
        raise ValueError("GSM8K answer has no '####' final-answer marker")
    gold = answer_text.rsplit("####", 1)[1].strip().replace(",", "")
    if not gold:
        raise ValueError("GSM8K answer has an empty final answer")
    return gold


def load_gsm8k(
    path: Path | str, *, expected_sha256: str | None = None
) -> list[GSM8KItem]:
    """Load GSM8K JSON lines, refusing a file that differs from the expected one."""
    source = Path(path)
    if expected_sha256 is not None:
        observed = file_sha256(source)
        if observed != expected_sha256:
            raise ValueError(
                f"GSM8K file {source} has sha256 {observed}, expected {expected_sha256}"
            )
    items = []
    for index, line in enumerate(source.read_text(encoding="utf-8").splitlines()):
        if not line.strip():
            continue
        record = json.loads(line)
        items.append(
            GSM8KItem(
                index=index,
                question=str(record["question"]),
                gold=parse_gold_answer(str(record["answer"])),
            )
        )
    if not items:
        raise ValueError(f"GSM8K file {source} contains no questions")
    return items


def render_gsm8k_prompt(
    tokenizer: ChatTemplateTokenizer,
    question: str,
    instruction: str = GSM8K_INSTRUCTION,
) -> str:
    """Wrap one question in the model's own chat template, ready to answer."""
    messages = [{"role": "user", "content": f"{question}\n{instruction}"}]
    return tokenizer.apply_chat_template(messages)
