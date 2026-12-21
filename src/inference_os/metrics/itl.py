"""Inter-token latency (ITL) metrics for streamed responses.

TPOT is one average per request, so a single one-second freeze in a 128-token
answer barely moves it. ITL keeps every individual wait, which is what a reader
watching a streamed answer experiences.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

from inference_os.metrics.request import RequestMeasurement
from inference_os.metrics.summary import MetricStats, calculate_metric_stats

# Reported at every edge so conclusions do not rest on one chosen threshold.
GAP_EDGES_SECONDS: tuple[float, ...] = (
    0.025,
    0.05,
    0.1,
    0.15,
    0.2,
    0.3,
    0.5,
    0.75,
    1.0,
    2.5,
)


@dataclass(frozen=True, slots=True)
class ITLSummary:
    """Token-gap statistics for a group of successful streamed requests."""

    request_count: int
    gap_stats: Optional[MetricStats]
    worst_gap_stats: Optional[MetricStats]
    stall_threshold_seconds: float
    stall_count: int
    stalled_requests: int
    gaps_above_edge: dict[str, int]
    chunks_per_output_token: Optional[float]


def summarize_itl(
    measurements: Sequence[RequestMeasurement],
    *,
    stall_threshold_seconds: float,
) -> ITLSummary:
    """Summarize individual token gaps and each request's single worst gap.

    ``gap_stats`` pools every gap from every request. ``worst_gap_stats`` keeps one
    value per request, so rare stalls stay visible among thousands of normal gaps.
    """
    if stall_threshold_seconds <= 0:
        raise ValueError("stall_threshold_seconds must be positive")
    successful = [item for item in measurements if item.success]
    if any(item.chunk_times_ns is None for item in successful):
        raise ValueError("ITL requires measurements with record_chunk_times enabled")

    gaps_by_request = [item.inter_token_gaps_seconds for item in successful]
    gaps = [gap for request in gaps_by_request for gap in request]
    worst = [max(request) for request in gaps_by_request if request]
    chunks = sum(len(item.chunk_times_ns or ()) for item in successful)
    output_tokens = sum(item.output_tokens for item in successful)
    return ITLSummary(
        request_count=len(successful),
        gap_stats=calculate_metric_stats(gaps),
        worst_gap_stats=calculate_metric_stats(worst),
        stall_threshold_seconds=stall_threshold_seconds,
        stall_count=sum(gap > stall_threshold_seconds for gap in gaps),
        stalled_requests=sum(value > stall_threshold_seconds for value in worst),
        gaps_above_edge={
            f"{edge:g}": sum(gap > edge for gap in gaps) for edge in GAP_EDGES_SECONDS
        },
        chunks_per_output_token=chunks / output_tokens if output_tokens else None,
    )
