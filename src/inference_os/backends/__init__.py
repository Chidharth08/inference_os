"""Serving backend abstraction and adapter modules."""

from inference_os.backends.vllm import (
    CompletionResult,
    vllm_complete,
    vllm_stream_completion,
)

__all__ = ["CompletionResult", "vllm_complete", "vllm_stream_completion"]
