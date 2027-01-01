"""Deterministic "rename a function" code edits, whose answer copies the prompt.

Editing code is the classic case for n-gram speculative decoding. The answer
repeats almost all of the prompt, so the tokens that come next can often be found
by looking up the last few tokens in the prompt. Every task has one exact correct
answer, so each output can also be scored.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass
from typing import Protocol

VERBS = (
    "compute", "load", "parse", "filter", "merge", "count", "scale", "format",
    "collect", "update", "validate", "summarize", "normalize", "group", "rank",
    "clean", "split", "resolve", "build", "score",
)  # fmt: skip
NOUNS = (
    "orders", "scores", "events", "prices", "records", "readings", "users",
    "items", "totals", "samples", "tickets", "invoices", "metrics", "batches",
    "accounts", "routes", "shipments", "sessions", "payments", "alerts",
)  # fmt: skip
FIELDS = ("status", "region", "owner", "category", "label", "source", "team")

# The function every task renames. Callers below use it, so a correct answer
# changes the definition and every call site.
_TARGET = """def {name}(values, threshold={a}):
    total = 0
    for value in values:
        if value > threshold:
            total += value * {b}
    return total
"""
_CALLERS = (
    """def {name}(values):
    cleaned = [value for value in values if value is not None]
    return {target}(cleaned) / max(len(cleaned), 1)
""",
    """def {name}(batches):
    summary = []
    for batch in batches:
        summary.append({target}(batch, threshold={a}))
    return summary
""",
    """def {name}(groups):
    best = None
    for key, values in groups.items():
        score = {target}(values)
        if best is None or score > best[1]:
            best = (key, score)
    return best
""",
)
_OTHERS = (
    """def {name}(rows, key="{field}"):
    result = {{}}
    for row in rows:
        result.setdefault(row[key], []).append(row)
    return result
""",
    """def {name}(text, limit={a}):
    words = text.split()
    kept = [word.strip(".,") for word in words if len(word) > {b}]
    return " ".join(kept[:limit])
""",
    """def {name}(items, factor={f}):
    scaled = []
    for item in items:
        scaled.append(round(item * factor, {b}))
    return scaled
""",
    """def {name}(record):
    if "{field}" not in record:
        raise KeyError("missing {field}")
    return str(record["{field}"]).strip().lower()
""",
    """def {name}(left, right):
    merged = dict(left)
    for key, value in right.items():
        merged[key] = merged.get(key, 0) + value
    return merged
""",
    """def {name}(values, window={b}):
    averages = []
    for start in range(0, len(values) - window + 1):
        chunk = values[start:start + window]
        averages.append(sum(chunk) / window)
    return averages
""",
)
INSTRUCTION = (
    "Rename the function `{old}` to `{new}` in the Python module below. Update "
    "its definition and every call to it, and change nothing else. Reply with "
    "only the complete updated module in one ```python code block."
)
_CODE_BLOCK = re.compile(r"```(?:python|py)?[ \t]*\n(.*?)```", re.DOTALL)


class ChatTokenizer(Protocol):
    def apply_chat_template(self, messages: list[dict[str, str]]) -> str: ...


@dataclass(frozen=True, slots=True)
class CodeEditTask:
    """One module, the function to rename, and the exact correct answer."""

    index: int
    source: str
    old_name: str
    new_name: str
    expected: str


def generate_code_edit_tasks(
    count: int, *, seed: int, functions_per_file: int
) -> list[CodeEditTask]:
    """Build ``count`` distinct tasks; the same seed always gives the same tasks."""
    if count <= 0:
        raise ValueError("count must be positive")
    if functions_per_file < 1 + len(_CALLERS):
        raise ValueError(f"functions_per_file must be at least {1 + len(_CALLERS)}")
    return [_task(index, seed, functions_per_file) for index in range(count)]


def _task(index: int, seed: int, functions: int) -> CodeEditTask:
    rng = random.Random(f"e012-code-edit:{seed}:{index}")
    names = [f"{verb}_{noun}" for verb in VERBS for noun in NOUNS]
    chosen = rng.sample(names, functions + 1)
    target, renamed, others = chosen[0], chosen[1], chosen[2:]

    def values() -> dict[str, object]:
        return {
            "a": rng.randint(2, 90),
            "b": rng.randint(2, 6),
            "f": round(rng.uniform(0.5, 3.0), 2),
            "field": rng.choice(FIELDS),
            "target": target,
        }

    blocks = [_TARGET.format(name=target, **values())]
    bodies = list(_CALLERS) + [
        rng.choice(_OTHERS) for _ in range(functions - 1 - len(_CALLERS))
    ]
    rng.shuffle(bodies)
    blocks += [body.format(name=name, **values()) for body, name in zip(bodies, others)]
    module = rng.choice(NOUNS)
    header = (
        f'"""Helpers for the {module} pipeline."""\n\n'
        f"DEFAULT_LIMIT = {rng.randint(10, 500)}\n"
    )
    source = header + "\n\n" + "\n\n".join(blocks)
    expected = re.sub(rf"\b{re.escape(target)}\b", renamed, source)
    return CodeEditTask(index, source, target, renamed, expected)


def render_code_edit_prompt(tokenizer: ChatTokenizer, task: CodeEditTask) -> str:
    """Wrap one task in the model's chat template."""
    content = (
        INSTRUCTION.format(old=task.old_name, new=task.new_name)
        + f"\n\n```python\n{task.source}```"
    )
    return tokenizer.apply_chat_template([{"role": "user", "content": content}])


def extract_code_block(text: str) -> str | None:
    """Return the first fenced code block of a response, if there is one."""
    match = _CODE_BLOCK.search(text)
    return match.group(1) if match else None


def score_code_edit(task: CodeEditTask, output: str) -> bool:
    """True when the returned module is exactly the expected one.

    Surrounding whitespace is ignored; everything else must match.
    """
    code = extract_code_block(output)
    return code is not None and code.strip() == task.expected.strip()
