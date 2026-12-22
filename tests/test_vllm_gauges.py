"""Tests for sampling vLLM's running, waiting and KV-usage gauges."""

from __future__ import annotations

import asyncio

import httpx
import pytest

from inference_os.telemetry.vllm_metrics import VLLMGaugePoller, extract_vllm_gauges

METRICS = """# HELP vllm:num_requests_running Running
vllm:num_requests_running{engine="0",model_name="m"} 3.0
vllm:num_requests_running{engine="1",model_name="m"} 2.0
vllm:num_requests_waiting{engine="0",model_name="m"} 4.0
vllm:num_requests_waiting_by_reason{engine="0",model_name="m",reason="capacity"} 4.0
vllm:kv_cache_usage_perc{engine="0",model_name="m"} 0.5
vllm:kv_cache_usage_perc{engine="1",model_name="m"} 0.75
"""


def test_extract_gauges_sums_requests_and_takes_fullest_cache() -> None:
    assert extract_vllm_gauges(METRICS) == {
        "running": 5.0,
        "waiting": 4.0,
        "kv_cache_usage": 0.75,
    }
    assert extract_vllm_gauges("") == {
        "running": None,
        "waiting": None,
        "kv_cache_usage": None,
    }


def test_poller_records_peaks_and_survives_failed_polls() -> None:
    state = {"running": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        state["running"] += 1
        if state["running"] == 2:
            return httpx.Response(500)
        return httpx.Response(
            200,
            text=f'vllm:num_requests_running{{engine="0"}} {state["running"]}\n'
            'vllm:kv_cache_usage_perc{engine="0"} 0.25\n',
        )

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as c:
            poller = VLLMGaugePoller("http://test", client=c, interval_seconds=0.01)
            poller.start()
            await asyncio.sleep(0.1)
            return await poller.stop()

    summary = asyncio.run(run())
    assert summary.failed_polls == 1
    assert summary.samples >= 2
    assert summary.peak["running"] == state["running"]
    assert summary.peak["kv_cache_usage"] == 0.25
    assert summary.peak["waiting"] is None


def test_poller_must_start_before_stop() -> None:
    with pytest.raises(RuntimeError):
        asyncio.run(VLLMGaugePoller("http://test").stop())
    with pytest.raises(ValueError):
        VLLMGaugePoller("http://test", interval_seconds=0)
