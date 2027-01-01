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
    VLLMModelConfig,
    VLLMSchedulerConfig,
    VLLMSpeculativeConfig,
    fetch_vllm_model_config,
    fetch_vllm_scheduler_config,
    parse_model_config,
    parse_scheduler_config,
    parse_speculative_config,
    parse_v2_model_runner_setting,
    validate_model_server_config,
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


def _model_payload(**changes: object) -> dict:
    model_config = {
        "model": "Qwen/Qwen2.5-7B-Instruct-AWQ",
        "quantization": "auto_awq",
        "dtype": "torch.bfloat16",
        "max_model_len": 8192,
        "generation_config": "vllm",
        **changes,
    }
    return {"vllm_config": {"model_config": model_config}, "system_env": {"x": 1}}


def test_fetch_and_validate_model_config() -> None:
    async def run(response: httpx.Response) -> VLLMModelConfig:
        transport = httpx.MockTransport(lambda request: response)
        async with httpx.AsyncClient(transport=transport) as client:
            return await fetch_vllm_model_config("http://test", client=client)

    live = asyncio.run(run(httpx.Response(200, json=_model_payload())))
    assert live == VLLMModelConfig(
        "Qwen/Qwen2.5-7B-Instruct-AWQ", "auto_awq", "bfloat16", 8192, "vllm"
    )
    with pytest.raises(ValueError, match="VLLM_SERVER_DEV_MODE=1"):
        asyncio.run(run(httpx.Response(404)))
    expected = dict(
        expected_model="Qwen/Qwen2.5-7B-Instruct-AWQ",
        expected_quantization=("auto_awq", "awq_marlin"),
        expected_dtype="bfloat16",
        expected_max_model_len=8192,
        expected_generation_config="vllm",
    )
    validate_model_server_config(live, **expected)
    for change, message in (
        ({"expected_model": "other"}, "model"),
        ({"expected_quantization": None}, "expected none"),
        ({"expected_quantization": ("gptq",)}, "quantization"),
        ({"expected_dtype": "float16"}, "activation dtype"),
        ({"expected_max_model_len": 4096}, "max_model_len"),
        ({"expected_generation_config": "auto"}, "generation_config"),
    ):
        with pytest.raises(ValueError, match=message):
            validate_model_server_config(live, **{**expected, **change})


def test_unquantized_model_config_and_malformed_payloads() -> None:
    live = parse_model_config(_model_payload(quantization=None))
    assert live.quantization is None
    validate_model_server_config(
        live,
        expected_model=live.model,
        expected_quantization=None,
        expected_dtype="bfloat16",
        expected_max_model_len=8192,
    )
    for payload in ({}, {"vllm_config": {"model_config": {"model": "m"}}}):
        with pytest.raises(ValueError, match="model_config"):
            parse_model_config(payload)


def test_scheduler_reports_async_scheduling_when_present() -> None:
    payload = _payload()
    assert parse_scheduler_config(payload).async_scheduling is None
    payload["vllm_config"]["scheduler_config"]["async_scheduling"] = False
    assert parse_scheduler_config(payload).async_scheduling is False
    payload["vllm_config"]["scheduler_config"]["async_scheduling"] = "no"
    with pytest.raises(ValueError, match="async_scheduling"):
        parse_scheduler_config(payload)


def test_short_prompts_skip_the_chunking_check() -> None:
    live = VLLMSchedulerConfig(True, 2048, 64)
    validate_scheduler_server_config(
        live,
        expected_enabled=True,
        expected_token_budget=2048,
        longest_prompt_tokens=None,
    )
    with pytest.raises(ValueError, match="never split"):
        validate_scheduler_server_config(
            live,
            expected_enabled=True,
            expected_token_budget=2048,
            longest_prompt_tokens=256,
        )


def test_parse_speculative_config() -> None:
    assert (
        parse_speculative_config({"vllm_config": {"speculative_config": None}}) is None
    )
    payload = {
        "vllm_config": {
            "speculative_config": {
                "method": "ngram",
                "num_speculative_tokens": 4,
                "prompt_lookup_max": 4,
                "prompt_lookup_min": 2,
                "model": "ngram",
                "target_model_config": {"model": "big"},
            }
        }
    }
    assert parse_speculative_config(payload) == VLLMSpeculativeConfig("ngram", 4, 4, 2)
    for bad in (
        {},
        {"vllm_config": {"speculative_config": "ngram"}},
        {"vllm_config": {"speculative_config": {"method": "ngram"}}},
    ):
        with pytest.raises(ValueError, match="speculative_config"):
            parse_speculative_config(bad)


@pytest.mark.parametrize(
    ("env", "expected"),
    [
        ({}, None),
        ({"VLLM_USE_V2_MODEL_RUNNER": False}, False),
        ({"VLLM_USE_V2_MODEL_RUNNER": "0"}, False),
        ({"VLLM_USE_V2_MODEL_RUNNER": True}, True),
    ],
)
def test_parse_v2_model_runner_setting(env: dict, expected: bool | None) -> None:
    assert parse_v2_model_runner_setting({"vllm_env": env}) is expected


def test_v2_model_runner_setting_rejects_bad_payloads() -> None:
    with pytest.raises(ValueError, match="vllm_env"):
        parse_v2_model_runner_setting({})
    with pytest.raises(ValueError, match="unexpected value"):
        parse_v2_model_runner_setting({"vllm_env": {"VLLM_USE_V2_MODEL_RUNNER": "x"}})
