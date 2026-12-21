"""Unit tests for per-token timing and inter-token latency summaries."""

from __future__ import annotations

import asyncio
from typing import AsyncGenerator

import pytest

from inference_os.metrics.itl import summarize_itl
from inference_os.metrics.request import RequestMeasurement
from inference_os.runner.request import run_single_request

MS = 1_000_000


def _measurement(request_id: str, arrivals_ms: list[int]) -> RequestMeasurement:
    times = tuple(value * MS for value in arrivals_ms)
    return RequestMeasurement(
        request_id=request_id,
        start_time_ns=0,
        first_token_time_ns=times[0],
        completion_time_ns=times[-1],
        input_tokens=8,
        output_tokens=len(times),
        success=True,
        chunk_times_ns=times,
    )


async def _stream() -> AsyncGenerator[str, None]:
    for chunk in ("a", "b", "c"):
        yield chunk


def _clock(values: list[int]):
    iterator = iter(values)
    return lambda: next(iterator)


def test_chunk_times_are_recorded_only_when_requested() -> None:
    recorded = asyncio.run(
        run_single_request(
            "r", _stream(), 8, 3, _clock([0, 10, 30, 70, 80]), record_chunk_times=True
        )
    )
    assert recorded.chunk_times_ns == (10, 30, 70)
    assert recorded.first_token_time_ns == 10
    assert recorded.inter_token_gaps_seconds == pytest.approx((20e-9, 40e-9))

    # The default path must read the clock exactly three times, as in E000–E009.
    default = asyncio.run(run_single_request("r", _stream(), 8, 3, _clock([0, 10, 80])))
    assert default.chunk_times_ns is None
    assert default.inter_token_gaps_seconds == ()


@pytest.mark.parametrize(
    ("times", "message"),
    [
        ((20, 30), "begin at first_token"),
        ((10, 40, 30), "non-decreasing"),
        ((10, 90), "after completion"),
    ],
)
def test_chunk_time_invariants(times: tuple[int, ...], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        RequestMeasurement(
            request_id="r",
            start_time_ns=0,
            first_token_time_ns=10,
            completion_time_ns=80,
            input_tokens=1,
            output_tokens=2,
            success=True,
            chunk_times_ns=times,
        )


def test_itl_exposes_a_stall_that_tpot_averages_away() -> None:
    smooth = _measurement("smooth", [100 + 20 * index for index in range(101)])
    # Same response, but everything after token 50 arrives one second later.
    stalled = _measurement(
        "stalled",
        [100 + 20 * index + (1000 if index > 50 else 0) for index in range(101)],
    )
    assert smooth.tpot_seconds == pytest.approx(0.020)
    assert stalled.tpot_seconds == pytest.approx(0.030)

    summary = summarize_itl([smooth, stalled], stall_threshold_seconds=0.2)
    assert summary.gap_stats is not None and summary.worst_gap_stats is not None
    assert summary.gap_stats.count == 200
    assert summary.gap_stats.p95 == pytest.approx(0.020)
    assert summary.worst_gap_stats.max == pytest.approx(1.020)
    assert summary.stall_count == 1
    assert summary.stalled_requests == 1
    assert summary.gaps_above_edge["1"] == 1
    assert summary.gaps_above_edge["2.5"] == 0
    assert summary.chunks_per_output_token == pytest.approx(1.0)


def test_itl_rejects_measurements_without_chunk_times() -> None:
    missing = RequestMeasurement("r", 0, 10, 1, 1, True, first_token_time_ns=5)
    with pytest.raises(ValueError, match="record_chunk_times"):
        summarize_itl([missing], stall_threshold_seconds=0.2)
    empty = summarize_itl([], stall_threshold_seconds=0.2)
    assert empty.gap_stats is None and empty.chunks_per_output_token is None
