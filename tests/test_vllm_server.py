"""Tests for live scheduler verification and server-side histogram counts."""

from __future__ import annotations

import asyncio

import httpx
import pytest

from inference_os.telemetry.vllm_metrics import (
    VLLMMetricsSnapshot,
    compute_histogram_count_above_delta,
    parse_prometheus_text,
)
from inference_os.telemetry.vllm_server import (
    VLLMSchedulerConfig,
    fetch_vllm_scheduler_config,
    parse_scheduler_config,
    validate_scheduler_server_config,
)


def _payload(enabled: object = True, budget: int = 512) -> dict:
    return {
        "vllm_config": {
            "scheduler_config": {
                "enable_chunked_prefill": enabled,
                "max_num_batched_tokens": budget,
                "max_num_seqs": 64,
            }
        },
        "system_env": {"hostname": "must-not-be-kept"},
    }


def _fetch(response: httpx.Response) -> VLLMSchedulerConfig:
    async def run() -> VLLMSchedulerConfig:
        transport = httpx.MockTransport(lambda request: response)
        async with httpx.AsyncClient(transport=transport) as client:
            return await fetch_vllm_scheduler_config("http://test", client=client)

    return asyncio.run(run())


def test_fetch_scheduler_config() -> None:
    config = _fetch(httpx.Response(200, json=_payload()))
    assert config == VLLMSchedulerConfig(True, 512, 64)
    with pytest.raises(ValueError, match="VLLM_SERVER_DEV_MODE=1"):
        _fetch(httpx.Response(404))


@pytest.mark.parametrize("payload", [{}, {"vllm_config": "text"}, _payload("yes")])
def test_malformed_server_info_is_rejected(payload: dict) -> None:
    with pytest.raises(ValueError, match="server_info"):
        parse_scheduler_config(payload)


def test_scheduler_validation_rejects_mismatches() -> None:
    on = VLLMSchedulerConfig(True, 512, 64)
    off = VLLMSchedulerConfig(False, 32768, 64)

    def check(live, enabled, budget, longest=4096) -> None:
        validate_scheduler_server_config(
            live,
            expected_enabled=enabled,
            expected_token_budget=budget,
            longest_prompt_tokens=longest,
        )

    check(on, True, 512)
    check(off, False, None)
    with pytest.raises(ValueError, match="chunked-prefill state"):
        check(on, False, None)
    with pytest.raises(ValueError, match="max_num_batched_tokens"):
        check(on, True, 1024)
    with pytest.raises(ValueError, match="never split"):
        check(on, True, 512, longest=512)


def _snapshot(low: int, total: int) -> VLLMMetricsSnapshot:
    text = (
        f'm_bucket{{engine="0",le="0.2"}} {low}\nm_bucket{{engine="0",le="+Inf"}} '
        f"{total}\n"
    )
    return VLLMMetricsSnapshot("now", text, parse_prometheus_text(text))


def test_histogram_count_above_threshold_in_window() -> None:
    before, after = _snapshot(10, 12), _snapshot(100, 109)
    assert compute_histogram_count_above_delta(before, after, "m", 0.2) == 7
    assert compute_histogram_count_above_delta(before, after, "absent", 0.2) is None
    with pytest.raises(ValueError, match="exact bucket boundary"):
        after.histogram_count_above("m", 0.25)
