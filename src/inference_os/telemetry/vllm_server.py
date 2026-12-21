"""Live vLLM scheduler settings from the development ``/server_info`` endpoint."""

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


async def fetch_vllm_scheduler_config(
    base_url: str,
    *,
    client: httpx.AsyncClient | None = None,
    timeout_seconds: float = 60.0,
) -> VLLMSchedulerConfig:
    """Read the scheduler settings the running server is really using.

    vLLM's Prometheus metrics do not reveal chunked prefill, so this uses
    ``/server_info``, which vLLM only serves when started with
    ``VLLM_SERVER_DEV_MODE=1``. The full response also contains environment
    details of the host. Only the scheduler fields are kept, so nothing else from
    the machine can end up in committed run artifacts.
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
                "vLLM does not expose /server_info, so the live chunked-prefill "
                "setting cannot be verified; start it with VLLM_SERVER_DEV_MODE=1"
            )
        response.raise_for_status()
        payload = response.json()
    finally:
        if close_client:
            await client.aclose()
    return parse_scheduler_config(payload)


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
