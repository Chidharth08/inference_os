"""Live vLLM scheduler and model settings from the development ``/server_info``."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import httpx


@dataclass(frozen=True, slots=True)
class VLLMSchedulerConfig:
    """Scheduler settings that control how prompts are split across steps."""

    enable_chunked_prefill: bool
    max_num_batched_tokens: int
    max_num_seqs: int


@dataclass(frozen=True, slots=True)
class VLLMModelConfig:
    """Model settings that decide which weights and arithmetic the server uses."""

    model: str
    quantization: str | None
    dtype: str
    max_model_len: int
    generation_config: str | None = None


async def fetch_vllm_server_info(
    base_url: str,
    *,
    client: httpx.AsyncClient | None = None,
    timeout_seconds: float = 60.0,
) -> Any:
    """Return the raw ``/server_info`` JSON payload.

    vLLM only serves this endpoint when started with ``VLLM_SERVER_DEV_MODE=1``.
    The payload also contains environment details of the host, so callers keep
    only the parsed fields below and never persist the payload itself.
    """
    close_client = client is None
    if client is None:
        client = httpx.AsyncClient()
    try:
        response = await client.get(
            f"{base_url.rstrip('/')}/server_info",
            params={"config_format": "json"},
            timeout=timeout_seconds,
        )
        if response.status_code == 404:
            raise ValueError(
                "vLLM does not expose /server_info, so the live server settings "
                "cannot be verified; start it with VLLM_SERVER_DEV_MODE=1"
            )
        response.raise_for_status()
        return response.json()
    finally:
        if close_client:
            await client.aclose()


async def fetch_vllm_scheduler_config(
    base_url: str,
    *,
    client: httpx.AsyncClient | None = None,
    timeout_seconds: float = 60.0,
) -> VLLMSchedulerConfig:
    """Read the scheduler settings the running server is really using.

    vLLM's Prometheus metrics do not reveal chunked prefill, so this uses
    ``/server_info``. Only the scheduler fields are kept, so nothing else from
    the machine can end up in committed run artifacts.
    """
    payload = await fetch_vllm_server_info(
        base_url, client=client, timeout_seconds=timeout_seconds
    )
    return parse_scheduler_config(payload)


async def fetch_vllm_model_config(
    base_url: str,
    *,
    client: httpx.AsyncClient | None = None,
    timeout_seconds: float = 60.0,
) -> VLLMModelConfig:
    """Read which weights, quantization and activation dtype the server loaded."""
    payload = await fetch_vllm_server_info(
        base_url, client=client, timeout_seconds=timeout_seconds
    )
    return parse_model_config(payload)


def parse_scheduler_config(payload: Any) -> VLLMSchedulerConfig:
    """Extract validated scheduler settings from a ``/server_info`` response."""
    try:
        scheduler = payload["vllm_config"]["scheduler_config"]
        enabled = scheduler["enable_chunked_prefill"]
        budget = scheduler["max_num_batched_tokens"]
        max_seqs = scheduler["max_num_seqs"]
    except (KeyError, TypeError) as exc:
        raise ValueError("/server_info is missing scheduler_config fields") from exc
    if not isinstance(enabled, bool):
        raise ValueError("enable_chunked_prefill in /server_info is not boolean")
    return VLLMSchedulerConfig(
        enable_chunked_prefill=enabled,
        max_num_batched_tokens=int(budget),
        max_num_seqs=int(max_seqs),
    )


def validate_scheduler_server_config(
    live: VLLMSchedulerConfig,
    *,
    expected_enabled: bool,
    expected_token_budget: int | None,
    longest_prompt_tokens: int,
) -> None:
    """Fail fast when the live server disagrees with the benchmark condition."""
    if live.enable_chunked_prefill != expected_enabled:
        raise ValueError(
            "live vLLM chunked-prefill state does not match the benchmark config: "
            f"expected {expected_enabled}, observed {live.enable_chunked_prefill}"
        )
    if (
        expected_token_budget is not None
        and live.max_num_batched_tokens != expected_token_budget
    ):
        raise ValueError(
            "live vLLM max_num_batched_tokens does not match the benchmark config: "
            f"expected {expected_token_budget}, "
            f"observed {live.max_num_batched_tokens}"
        )
    if expected_enabled and live.max_num_batched_tokens >= longest_prompt_tokens:
        raise ValueError(
            "chunked prefill would never split a prompt: token budget "
            f"{live.max_num_batched_tokens} covers the longest prompt "
            f"({longest_prompt_tokens} tokens)"
        )


def parse_model_config(payload: Any) -> VLLMModelConfig:
    """Extract validated model settings from a ``/server_info`` response.

    vLLM serializes the activation dtype with ``str()``, so ``torch.bfloat16``
    arrives as that text. It is normalized to ``bfloat16``.
    """
    try:
        model_config = payload["vllm_config"]["model_config"]
        model = model_config["model"]
        quantization = model_config["quantization"]
        dtype = model_config["dtype"]
        max_model_len = model_config["max_model_len"]
    except (KeyError, TypeError) as exc:
        raise ValueError("/server_info is missing model_config fields") from exc
    if not isinstance(model, str) or not isinstance(dtype, str):
        raise ValueError("model or dtype in /server_info is not text")
    if quantization is not None and not isinstance(quantization, str):
        raise ValueError("quantization in /server_info is not text")
    generation_config = model_config.get("generation_config")
    return VLLMModelConfig(
        model=model,
        quantization=quantization,
        dtype=dtype.removeprefix("torch."),
        max_model_len=int(max_model_len),
        generation_config=(
            str(generation_config) if generation_config is not None else None
        ),
    )


def validate_model_server_config(
    live: VLLMModelConfig,
    *,
    expected_model: str,
    expected_quantization: tuple[str, ...] | None,
    expected_dtype: str,
    expected_max_model_len: int,
    expected_generation_config: str | None = None,
) -> None:
    """Fail fast when the server loaded different weights or arithmetic.

    ``expected_quantization`` is ``None`` for unquantized weights, or the names
    vLLM may report for the intended method. vLLM can replace the method named
    in a checkpoint with a faster kernel family, so more than one name can be
    correct.
    """
    if live.model != expected_model:
        raise ValueError(
            "live vLLM model does not match the benchmark config: "
            f"expected {expected_model}, observed {live.model}"
        )
    if expected_quantization is None:
        if live.quantization is not None:
            raise ValueError(
                "live vLLM quantization does not match the benchmark config: "
                f"expected none, observed {live.quantization}"
            )
    elif live.quantization not in expected_quantization:
        raise ValueError(
            "live vLLM quantization does not match the benchmark config: "
            f"expected one of {list(expected_quantization)}, "
            f"observed {live.quantization}"
        )
    if live.dtype != expected_dtype:
        raise ValueError(
            "live vLLM activation dtype does not match the benchmark config: "
            f"expected {expected_dtype}, observed {live.dtype}"
        )
    if live.max_model_len != expected_max_model_len:
        raise ValueError(
            "live vLLM max_model_len does not match the benchmark config: "
            f"expected {expected_max_model_len}, observed {live.max_model_len}"
        )
    if (
        expected_generation_config is not None
        and live.generation_config != expected_generation_config
    ):
        raise ValueError(
            "live vLLM generation_config does not match the benchmark config: "
            f"expected {expected_generation_config}, "
            f"observed {live.generation_config}"
        )
