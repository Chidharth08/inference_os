"""Tests for the deterministic code-edit workload."""

from __future__ import annotations

import ast

import pytest

from inference_os.workloads.code_edit import (
    extract_code_block,
    generate_code_edit_tasks,
    render_code_edit_prompt,
    score_code_edit,
)
from tests.test_e011 import ChatWordTokenizer


def test_tasks_are_deterministic_and_distinct() -> None:
    first = generate_code_edit_tasks(20, seed=42, functions_per_file=10)
    again = generate_code_edit_tasks(20, seed=42, functions_per_file=10)
    other = generate_code_edit_tasks(20, seed=7, functions_per_file=10)
    assert first == again
    assert first != other
    assert len({task.source for task in first}) == 20


def test_expected_answer_renames_definition_and_every_call() -> None:
    for task in generate_code_edit_tasks(20, seed=42, functions_per_file=10):
        ast.parse(task.source)
        ast.parse(task.expected)
        assert task.old_name != task.new_name
        assert task.new_name not in task.source
        assert task.old_name not in task.expected
        # One definition and three callers.
        assert task.source.count(f"{task.old_name}(") == 4
        assert task.expected.count(f"{task.new_name}(") == 4
        defined = [
            node.name
            for node in ast.parse(task.source).body
            if isinstance(node, ast.FunctionDef)
        ]
        assert len(defined) == len(set(defined)) == 10


def test_scoring_requires_the_exact_module() -> None:
    task = generate_code_edit_tasks(1, seed=42, functions_per_file=5)[0]
    assert score_code_edit(task, f"Sure:\n```python\n{task.expected}```\nDone.")
    assert score_code_edit(task, f"```\n{task.expected}\n```")
    assert not score_code_edit(task, f"```python\n{task.source}```")
    assert not score_code_edit(task, task.expected)
    assert extract_code_block("no code here") is None


def test_prompt_contains_names_and_source() -> None:
    task = generate_code_edit_tasks(1, seed=42, functions_per_file=5)[0]
    prompt = render_code_edit_prompt(ChatWordTokenizer(), task)
    assert f"`{task.old_name}`" in prompt and f"`{task.new_name}`" in prompt
    assert task.source.split()[0] in prompt
    with pytest.raises(ValueError, match="at least"):
        generate_code_edit_tasks(1, seed=1, functions_per_file=3)
