"""vLLM OpenAI-compatible HTTP backend streaming adapter."""

import json
from dataclasses import dataclass
from typing import Any, AsyncGenerator, Optional

import httpx


async def vllm_stream_completion(
    model: str,
    prompt: str,
    max_tokens: int,
    base_url: str = "http://localhost:8000",
    client: Optional[httpx.AsyncClient] = None,
    temperature: float = 0.0,
    request_timeout_seconds: float = 300.0,
    ignore_eos: bool = False,
    stream_info: Optional[dict[str, Any]] = None,
) -> AsyncGenerator[str, None]:
    """Stream text completions from a vLLM OpenAI-compatible server.

    Args:
        model: Name of the model registered on the vLLM server.
        prompt: Input text prompt.
        max_tokens: Maximum tokens to generate.
        base_url: Base URL of the vLLM OpenAI-compatible server.
        client: Optional httpx.AsyncClient instance for testing or connection reuse.
        temperature: Sampling temperature sent to the backend.
        request_timeout_seconds: Maximum seconds to wait for network activity. This
            is deliberately longer than httpx's default for queued requests and
            long prompt prefills.
        ignore_eos: Keep generating until ``max_tokens`` even after the model's
            end-of-sequence token, so every request does the same amount of work.
            Only sent when true, so existing request bodies are unchanged.
        stream_info: When given, the server is asked to append its token usage
            to the stream, and this dict receives ``finish_reason``,
            ``prompt_tokens`` and ``completion_tokens``. One streamed chunk can
            carry several tokens (speculative decoding), so chunks cannot be
            counted as tokens. Omitted, the request body is unchanged.

    Yields:
        Non-empty generated text chunks as SSE data events arrive.
    """
    url = f"{base_url.rstrip('/')}/v1/completions"
    payload = {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "stream": True,
        "temperature": temperature,
    }
    if ignore_eos:
        payload["ignore_eos"] = True
    if stream_info is not None:
        payload["stream_options"] = {"include_usage": True}

    close_client = False
    if client is None:
        client = httpx.AsyncClient()
        close_client = True

    try:
        async with client.stream(
            "POST",
            url,
            json=payload,
            timeout=request_timeout_seconds,
        ) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                line = line.strip()
                if not line or line.startswith(":"):
                    continue
                if line.startswith("data: "):
                    data_content = line[6:].strip()
                    if data_content == "[DONE]":
                        break
                    parsed = json.loads(data_content)
                    if not isinstance(parsed, dict):
                        type_name = type(parsed).__name__
                        raise ValueError(
                            f"Expected JSON object in SSE data, got: {type_name}"
                        )
                    choices = parsed.get("choices")
                    if choices is None or not isinstance(choices, list):
                        raise ValueError(
                            "Malformed vLLM response chunk missing 'choices' list: "
                            f"{data_content}"
                        )
                    if stream_info is not None:
                        _record_stream_info(stream_info, parsed, choices)
                    if choices:
                        first_choice = choices[0]
                        if isinstance(first_choice, dict):
                            text_chunk = first_choice.get("text", "")
                            if text_chunk:
                                yield text_chunk
    finally:
        if close_client:
            await client.aclose()


def _record_stream_info(
    info: dict[str, Any], parsed: dict[str, Any], choices: list[Any]
) -> None:
    """Keep the finish reason and the final usage chunk of a stream."""
    if choices and isinstance(choices[0], dict):
        reason = choices[0].get("finish_reason")
        if reason is not None:
            info["finish_reason"] = reason
    usage = parsed.get("usage")
    if isinstance(usage, dict):
        for key in ("prompt_tokens", "completion_tokens"):
            if usage.get(key) is not None:
                info[key] = int(usage[key])


@dataclass(frozen=True, slots=True)
class CompletionResult:
    """One finished, non-streamed completion and the server's token accounting."""

    text: str
    finish_reason: Optional[str]
    prompt_tokens: Optional[int]
    completion_tokens: Optional[int]


async def vllm_complete(
    model: str,
    prompt: str,
    max_tokens: int,
    base_url: str = "http://localhost:8000",
    client: Optional[httpx.AsyncClient] = None,
    temperature: float = 0.0,
    request_timeout_seconds: float = 300.0,
) -> CompletionResult:
    """Request one complete, non-streamed text completion.

    Used where the answer text matters rather than token timing. The server's
    ``finish_reason`` tells whether the output was cut off at ``max_tokens``.
    """
    payload = {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "stream": False,
        "temperature": temperature,
    }
    close_client = client is None
    if client is None:
        client = httpx.AsyncClient()
    try:
        response = await client.post(
            f"{base_url.rstrip('/')}/v1/completions",
            json=payload,
            timeout=request_timeout_seconds,
        )
        response.raise_for_status()
        parsed = response.json()
    finally:
        if close_client:
            await client.aclose()
    try:
        choice = parsed["choices"][0]
        text = choice["text"]
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError("Malformed vLLM completion response missing choices") from exc
    if not isinstance(text, str):
        raise ValueError("vLLM completion text is not a string")
    usage = parsed.get("usage") or {}
    prompt_tokens = usage.get("prompt_tokens")
    completion_tokens = usage.get("completion_tokens")
    return CompletionResult(
        text=text,
        finish_reason=choice.get("finish_reason"),
        prompt_tokens=int(prompt_tokens) if prompt_tokens is not None else None,
        completion_tokens=(
            int(completion_tokens) if completion_tokens is not None else None
        ),
    )
