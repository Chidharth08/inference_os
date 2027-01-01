"""Tests for speculative-decoding counter deltas."""

from __future__ import annotations

import pytest

from inference_os.telemetry.vllm_metrics import (
    VLLMMetricsSnapshot,
    compute_spec_decode_delta,
    parse_prometheus_text,
)


def _snapshot(
    drafts: int, proposed: int, accepted: int, generated: int, per_pos: list[int] | None
) -> VLLMMetricsSnapshot:
    model = 'model_name="m",engine="0"'
    lines = [f"vllm:generation_tokens_total{{{model}}} {generated}"]
    if per_pos is not None:
        lines += [
            f"vllm:spec_decode_num_drafts_total{{{model}}} {drafts}",
            f"vllm:spec_decode_num_draft_tokens_total{{{model}}} {proposed}",
            f"vllm:spec_decode_num_accepted_tokens_total{{{model}}} {accepted}",
        ] + [
            f"vllm:spec_decode_num_accepted_tokens_per_pos_total{{{model},"
            f'position="{index}"}} {value}'
            for index, value in enumerate(per_pos)
        ]
    text = "\n".join(lines)
    return VLLMMetricsSnapshot("t", text, parse_prometheus_text(text))


def test_spec_decode_delta_and_derived_rates() -> None:
    before = _snapshot(10, 40, 20, 100, [8, 6, 4, 2])
    after = _snapshot(110, 440, 320, 600, [98, 86, 74, 62])
    delta = compute_spec_decode_delta(before, after)
    assert delta.drafts == 100 and delta.draft_tokens == 400
    assert delta.accepted_tokens == 300 and delta.generation_tokens == 500
    assert delta.accepted_per_position == (90.0, 80.0, 70.0, 60.0)
    assert delta.acceptance_rate == pytest.approx(0.75)
    assert delta.mean_accepted_per_draft == pytest.approx(3.0)
    assert delta.accepted_share_of_output == pytest.approx(0.6)
    assert delta.to_dict()["accepted_per_position"] == [90.0, 80.0, 70.0, 60.0]


def test_spec_decode_counters_absent_when_speculation_is_off() -> None:
    delta = compute_spec_decode_delta(
        _snapshot(0, 0, 0, 5, None), _snapshot(0, 0, 0, 9, None)
    )
    assert delta.drafts is None and delta.accepted_per_position == ()
    assert delta.acceptance_rate is None
    assert delta.generation_tokens == 4


def test_spec_decode_counter_reset_is_refused() -> None:
    with pytest.raises(ValueError, match="reset"):
        compute_spec_decode_delta(
            _snapshot(10, 40, 20, 100, [1, 1, 1, 1]),
            _snapshot(5, 40, 20, 100, [1, 1, 1, 1]),
        )
