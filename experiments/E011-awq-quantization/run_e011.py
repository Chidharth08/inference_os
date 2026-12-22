"""E011 — BF16 versus 4-bit AWQ weights: memory, speed, capacity and quality."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import sys
import time
import uuid
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import httpx
import yaml

from inference_os.backends.vllm import CompletionResult, vllm_complete
from inference_os.config import BenchmarkConfig
from inference_os.metrics.accuracy import (
    ExtractedAnswer,
    answers_match,
    compare_paired_accuracy,
    extract_final_answer,
    summarize_accuracy,
)
from inference_os.reports.plots import generate_e011_plots
from inference_os.runner.engine import execute_benchmark
from inference_os.telemetry.vllm_metrics import (
    VLLMGaugePoller,
    VLLMGaugeSummary,
    VLLMMetricsSnapshot,
    compute_prefix_cache_delta,
    fetch_vllm_metrics,
    persist_cache_metric_artifacts,
    validate_cache_server_config,
)
from inference_os.telemetry.vllm_server import (
    fetch_vllm_model_config,
    fetch_vllm_scheduler_config,
    validate_model_server_config,
    validate_scheduler_server_config,
)
from inference_os.workloads.gsm8k import (
    GSM8KItem,
    load_gsm8k,
    render_gsm8k_prompt,
)

CONDITIONS = ("bf16", "awq_int4")
# ignore_eos makes every request generate its full length; less than this means
# the server stopped early and the conditions did different amounts of work.
MIN_OUTPUT_FRACTION = 0.9
PILOT_SPEED_REQUESTS = 3
PILOT_CAPACITY_LEVELS = 2
PILOT_QUESTIONS = 32


@dataclass(frozen=True, slots=True)
class E011Config:
    """One E011 condition: which weights to expect and how to measure them."""

    condition: str
    model: str
    expected_quantization: tuple[str, ...] | None
    base_url: str
    seed: int
    request_timeout_seconds: float
    telemetry_interval_seconds: float
    device_index: int
    output_dir: str
    # Server settings that must be identical across conditions.
    dtype: str
    max_model_len: int
    generation_config: str
    enable_chunked_prefill: bool
    max_num_batched_tokens: int
    max_num_seqs: int
    cache_block_size_tokens: int
    # Stage 1: one request at a time.
    speed_warmup_requests: int
    speed_num_requests: int
    decode_prompt_tokens: int
    decode_output_tokens: int
    prefill_prompt_tokens: int
    prefill_output_tokens: int
    # Stage 2: closed-loop concurrency sweep.
    capacity_prompt_tokens: int
    capacity_output_tokens: int
    capacity_concurrency: tuple[int, ...]
    capacity_rounds: int
    capacity_min_requests: int
    capacity_warmup_requests: int
    poll_interval_seconds: float
    # Stage 3: GSM8K answer quality.
    dataset_path: str
    dataset_sha256: str
    instruction: str
    quality_max_tokens: int
    quality_concurrency: int
    quality_limit: int | None = None

    def capacity_requests(self, concurrency: int) -> int:
        return max(concurrency * self.capacity_rounds, self.capacity_min_requests)


def _section(data: dict[str, Any], key: str, allowed: set[str]) -> dict[str, Any]:
    section = data.get(key)
    if not isinstance(section, dict):
        raise ValueError(f"E011 config needs a '{key}' mapping")
    unknown = set(section) - allowed
    if unknown:
        raise ValueError(f"unknown keys in E011 '{key}': {sorted(unknown)}")
    missing = allowed - set(section)
    if missing:
        raise ValueError(f"missing keys in E011 '{key}': {sorted(missing)}")
    return section


def _shape(section: dict[str, Any], key: str) -> tuple[int, int]:
    item = section.get(key)
    if not isinstance(item, dict) or set(item) != {
        "prompt_tokens",
        "max_output_tokens",
    }:
        raise ValueError(
            f"E011 speed.{key} needs exactly prompt_tokens and max_output_tokens"
        )
    return int(item["prompt_tokens"]), int(item["max_output_tokens"])


def load_e011_config(path: Path | str) -> E011Config:
    """Load and validate one E011 condition. Unknown keys are refused."""
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("E011 config must be a mapping")
    top = {
        "experiment_id",
        "condition",
        "model",
        "expected_quantization",
        "base_url",
        "seed",
        "request_timeout_seconds",
        "telemetry_interval_seconds",
        "device_index",
        "output_dir",
        "server",
        "speed",
        "capacity",
        "quality",
    }
    unknown = set(data) - top
    if unknown:
        raise ValueError(f"unknown keys in E011 config: {sorted(unknown)}")
    if data.get("experiment_id") != "E011":
        raise ValueError("E011 requires experiment_id E011")
    server = _section(
        data,
        "server",
        {
            "dtype",
            "max_model_len",
            "generation_config",
            "enable_chunked_prefill",
            "max_num_batched_tokens",
            "max_num_seqs",
            "cache_block_size_tokens",
        },
    )
    speed = _section(
        data, "speed", {"warmup_requests", "num_requests", "decode", "prefill"}
    )
    capacity = _section(
        data,
        "capacity",
        {
            "prompt_tokens",
            "max_output_tokens",
            "concurrency",
            "rounds",
            "min_requests",
            "warmup_requests",
            "poll_interval_seconds",
        },
    )
    quality = _section(
        data,
        "quality",
        {"dataset_path", "dataset_sha256", "instruction", "max_tokens", "concurrency"},
    )
    raw_quant = data.get("expected_quantization")
    if raw_quant is not None and (
        not isinstance(raw_quant, list) or not raw_quant or not all(raw_quant)
    ):
        raise ValueError("expected_quantization must be null or a non-empty list")
    decode = _shape(speed, "decode")
    prefill = _shape(speed, "prefill")
    concurrency = tuple(int(item) for item in capacity["concurrency"])
    config = E011Config(
        condition=str(data.get("condition")),
        model=str(data.get("model") or ""),
        expected_quantization=(
            tuple(str(item) for item in raw_quant) if raw_quant else None
        ),
        base_url=str(data.get("base_url", "http://localhost:8000")),
        seed=int(data.get("seed", 42)),
        request_timeout_seconds=float(data.get("request_timeout_seconds", 900.0)),
        telemetry_interval_seconds=float(data.get("telemetry_interval_seconds", 0.1)),
        device_index=int(data.get("device_index", 0)),
        output_dir=str(data.get("output_dir", "runs")),
        dtype=str(server["dtype"]),
        max_model_len=int(server["max_model_len"]),
        generation_config=str(server["generation_config"]),
        enable_chunked_prefill=bool(server["enable_chunked_prefill"]),
        max_num_batched_tokens=int(server["max_num_batched_tokens"]),
        max_num_seqs=int(server["max_num_seqs"]),
        cache_block_size_tokens=int(server["cache_block_size_tokens"]),
        speed_warmup_requests=int(speed["warmup_requests"]),
        speed_num_requests=int(speed["num_requests"]),
        decode_prompt_tokens=decode[0],
        decode_output_tokens=decode[1],
        prefill_prompt_tokens=prefill[0],
        prefill_output_tokens=prefill[1],
        capacity_prompt_tokens=int(capacity["prompt_tokens"]),
        capacity_output_tokens=int(capacity["max_output_tokens"]),
        capacity_concurrency=concurrency,
        capacity_rounds=int(capacity["rounds"]),
        capacity_min_requests=int(capacity["min_requests"]),
        capacity_warmup_requests=int(capacity["warmup_requests"]),
        poll_interval_seconds=float(capacity["poll_interval_seconds"]),
        dataset_path=str(quality["dataset_path"]),
        dataset_sha256=str(quality["dataset_sha256"]),
        instruction=str(quality["instruction"]),
        quality_max_tokens=int(quality["max_tokens"]),
        quality_concurrency=int(quality["concurrency"]),
    )
    _validate(config)
    return config


def _validate(config: E011Config) -> None:
    if config.condition not in CONDITIONS:
        raise ValueError(f"condition must be one of {list(CONDITIONS)}")
    if not config.model.strip():
        raise ValueError("model cannot be empty")
    if (config.condition == "bf16") != (config.expected_quantization is None):
        raise ValueError(
            "bf16 must expect no quantization and awq_int4 must name the "
            "quantization methods vLLM may report"
        )
    if not config.capacity_concurrency or any(
        later <= earlier
        for earlier, later in zip(
            config.capacity_concurrency, config.capacity_concurrency[1:]
        )
    ):
        raise ValueError("capacity concurrency must be a strictly increasing list")
    if config.capacity_concurrency[0] <= 0:
        raise ValueError("capacity concurrency must be positive")
    if max(config.capacity_concurrency) > config.max_num_seqs:
        raise ValueError("capacity concurrency cannot exceed server max_num_seqs")
    if config.quality_concurrency <= 0 or config.quality_max_tokens <= 0:
        raise ValueError("quality concurrency and max_tokens must be positive")
    longest = max(
        config.decode_prompt_tokens + config.decode_output_tokens,
        config.prefill_prompt_tokens + config.prefill_output_tokens,
        config.capacity_prompt_tokens + config.capacity_output_tokens,
    )
    if longest > config.max_model_len:
        raise ValueError("a request plan exceeds max_model_len")
    if min(config.capacity_rounds, config.capacity_min_requests) <= 0:
        raise ValueError("capacity rounds and min_requests must be positive")
    if config.poll_interval_seconds <= 0:
        raise ValueError("poll_interval_seconds must be positive")


def pilot_config(config: E011Config) -> E011Config:
    """A few requests per stage, to check the whole pipeline on the GPU."""
    return replace(
        config,
        speed_warmup_requests=1,
        speed_num_requests=PILOT_SPEED_REQUESTS,
        capacity_concurrency=config.capacity_concurrency[:PILOT_CAPACITY_LEVELS],
        capacity_rounds=1,
        capacity_min_requests=2,
        capacity_warmup_requests=1,
        quality_limit=PILOT_QUESTIONS,
    )


def _benchmark_config(
    config: E011Config,
    *,
    prompt_tokens: int,
    max_output_tokens: int,
    num_requests: int,
    warmup_requests: int,
    concurrency: int,
    output_dir: Path,
) -> BenchmarkConfig:
    return BenchmarkConfig(
        model=config.model,
        base_url=config.base_url,
        prompt_tokens=prompt_tokens,
        max_output_tokens=max_output_tokens,
        num_requests=num_requests,
        warmup_requests=warmup_requests,
        seed=config.seed,
        temperature=0.0,
        request_timeout_seconds=config.request_timeout_seconds,
        telemetry_interval_seconds=config.telemetry_interval_seconds,
        device_index=config.device_index,
        experiment_id="E011",
        output_dir=str(output_dir),
        enable_prefix_caching=False,
        chunked_prefill=(
            config.max_num_batched_tokens if config.enable_chunked_prefill else None
        ),
        enable_chunked_prefill=config.enable_chunked_prefill,
        concurrency=concurrency,
        ignore_eos=True,
    )


async def execute_e011_condition(
    config: E011Config,
    *,
    output_root: Path,
    pilot: bool = False,
    tokenizer: Any | None = None,
    client: httpx.AsyncClient | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Verify the live server, then run the speed, capacity and quality stages."""
    # Verify everything that is cheap to check before spending GPU time.
    items = load_gsm8k(config.dataset_path, expected_sha256=config.dataset_sha256)
    if config.quality_limit is not None:
        items = items[: config.quality_limit]
    preflight = await fetch_vllm_metrics(config.base_url, client=client)
    cache_config = validate_cache_server_config(
        preflight,
        expected_enabled=False,
        expected_block_size=config.cache_block_size_tokens,
    )
    scheduler = await fetch_vllm_scheduler_config(config.base_url, client=client)
    validate_scheduler_server_config(
        scheduler,
        expected_enabled=config.enable_chunked_prefill,
        expected_token_budget=config.max_num_batched_tokens,
        longest_prompt_tokens=max(
            config.prefill_prompt_tokens, config.capacity_prompt_tokens
        ),
    )
    if scheduler.max_num_seqs != config.max_num_seqs:
        raise ValueError(
            "live vLLM max_num_seqs does not match the benchmark config: "
            f"expected {config.max_num_seqs}, observed {scheduler.max_num_seqs}"
        )
    model_config = await fetch_vllm_model_config(config.base_url, client=client)
    validate_model_server_config(
        model_config,
        expected_model=config.model,
        expected_quantization=config.expected_quantization,
        expected_dtype=config.dtype,
        expected_max_model_len=config.max_model_len,
        expected_generation_config=config.generation_config,
    )

    if tokenizer is None:
        from inference_os.workloads.hf_tokenizer import HFTokenizer

        tokenizer = HFTokenizer.from_pretrained(config.model)
    prepared = prepare_quality_prompts(config, items, tokenizer)

    condition_dir = _new_dir(output_root, f"E011_{config.condition}")

    async def closed_loop(
        name: str, prompt: int, output: int, requests: int, warmup: int, users: int
    ) -> dict[str, Any]:
        return await _execute_closed_loop_point(
            _benchmark_config(
                config,
                prompt_tokens=prompt,
                max_output_tokens=output,
                num_requests=requests,
                warmup_requests=warmup,
                concurrency=users,
                output_dir=condition_dir / name,
            ),
            preflight=preflight,
            tokenizer=tokenizer,
            client=client,
            poll_interval_seconds=config.poll_interval_seconds,
        )

    speed = {
        "decode": await closed_loop(
            "speed_decode",
            config.decode_prompt_tokens,
            config.decode_output_tokens,
            config.speed_num_requests,
            config.speed_warmup_requests,
            1,
        ),
        "prefill": await closed_loop(
            "speed_prefill",
            config.prefill_prompt_tokens,
            config.prefill_output_tokens,
            config.speed_num_requests,
            config.speed_warmup_requests,
            1,
        ),
    }
    capacity = [
        await closed_loop(
            f"capacity_c{users}",
            config.capacity_prompt_tokens,
            config.capacity_output_tokens,
            config.capacity_requests(users),
            config.capacity_warmup_requests,
            users,
        )
        for users in config.capacity_concurrency
    ]
    quality = await _execute_quality(
        config, items, prepared=prepared, client=client, condition_dir=condition_dir
    )

    labels = cache_config.labels or {}
    blocks = int(labels["num_gpu_blocks"]) if "num_gpu_blocks" in labels else None
    kv_tokens = _int_label(labels, "kv_cache_size_tokens")
    if kv_tokens is None and blocks is not None:
        kv_tokens = blocks * cache_config.block_size
    request_tokens = config.capacity_prompt_tokens + config.capacity_output_tokens
    points = [*speed.values(), *capacity]
    condition = {
        "experiment_id": "E011",
        "condition": config.condition,
        "pilot": pilot,
        "success": all(point["success"] for point in points)
        and quality["failed_requests"] == 0,
        "mechanism_checks": {
            "server_config_verified": True,
            "kv_cache_not_pinned": labels.get("num_gpu_blocks_override")
            in {None, "", "None"},
            "no_prefix_cache_hits": all(
                point["prefix_cache_hit_tokens"] in {None, 0} for point in points
            ),
            "outputs_reach_requested_length": all(
                (point["mean_output_fraction"] or 0.0) >= MIN_OUTPUT_FRACTION
                for point in points
            ),
            "gauges_sampled": all(point["gauges"]["samples"] > 0 for point in capacity),
            "prompt_tokens_match_server": quality["prompt_tokens_match_server"],
        },
        "model": config.model,
        "config": asdict(config),
        "server_model_config": asdict(model_config),
        "server_scheduler_config": asdict(scheduler),
        "server_cache_config": asdict(cache_config),
        "memory": {
            "num_gpu_blocks": blocks,
            "block_size": cache_config.block_size,
            "kv_cache_tokens": kv_tokens,
            "capacity_request_tokens": request_tokens,
            "max_concurrent_capacity_requests": (
                kv_tokens // request_tokens if kv_tokens else None
            ),
        },
        "speed": speed,
        "capacity": capacity,
        "quality": quality,
    }
    condition["mechanism_valid"] = all(condition["mechanism_checks"].values())
    _write_json(condition_dir / "e011_condition.json", condition)
    return condition_dir, condition


async def _execute_closed_loop_point(
    config: BenchmarkConfig,
    *,
    preflight: VLLMMetricsSnapshot,
    tokenizer: Any,
    client: httpx.AsyncClient | None,
    poll_interval_seconds: float,
) -> dict[str, Any]:
    """Run one closed-loop point and record the server's queue and KV peaks."""
    state: dict[str, Any] = {}

    async def measured_start() -> None:
        state["before"] = await fetch_vllm_metrics(config.base_url, client=client)
        poller = VLLMGaugePoller(
            config.base_url, client=client, interval_seconds=poll_interval_seconds
        )
        poller.start()
        state["poller"] = poller

    try:
        run_dir, result, gpu = await execute_benchmark(
            config,
            tokenizer=tokenizer,
            client=client,
            after_warmup_hook=measured_start,
        )
    finally:
        gauges: VLLMGaugeSummary | None = (
            await state["poller"].stop() if "poller" in state else None
        )
    if gauges is None or "before" not in state:
        raise RuntimeError("E011 did not capture the measured-window start")
    after = await fetch_vllm_metrics(config.base_url, client=client)
    cache = compute_prefix_cache_delta(state["before"], after)
    persist_cache_metric_artifacts(
        run_dir, preflight=preflight, before=state["before"], after=after, delta=cache
    )
    measured = result.measured_requests
    outputs = [item.output_tokens for item in measured if item.success]
    point = {
        "run_dir": str(run_dir),
        "concurrency": config.concurrency,
        "prompt_tokens": config.prompt_tokens,
        "max_output_tokens": config.max_output_tokens,
        "num_requests": config.num_requests,
        "success": result.summary.failed_requests == 0,
        "benchmark": asdict(result.summary),
        "gauges": asdict(gauges),
        "preemptions": cache.preemptions,
        "prefix_cache_hit_tokens": cache.prefix_cache_hit_tokens,
        "mean_output_fraction": (
            sum(outputs) / len(outputs) / config.max_output_tokens if outputs else None
        ),
        "input_tokens": sorted({item.input_tokens for item in measured}),
        "gpu": asdict(gpu) if gpu is not None else None,
    }
    summary_path = run_dir / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["e011"] = {
        key: point[key] for key in ("gauges", "preemptions", "mean_output_fraction")
    }
    _write_json(summary_path, summary)
    return point


@dataclass(frozen=True, slots=True)
class QualityPrompts:
    """Every GSM8K prompt, rendered and tokenized before any GPU work starts."""

    prompts: list[str]
    token_ids: list[list[int]]
    fingerprint: str


def prepare_quality_prompts(
    config: E011Config, items: Sequence[GSM8KItem], tokenizer: Any
) -> QualityPrompts:
    """Render the chat prompts up front, so a template problem fails in seconds."""
    prompts = [
        render_gsm8k_prompt(tokenizer, item.question, config.instruction)
        for item in items
    ]
    token_ids = [tokenizer.encode(prompt) for prompt in prompts]
    longest = max(len(ids) for ids in token_ids)
    if longest + config.quality_max_tokens > config.max_model_len:
        raise ValueError(
            f"a GSM8K prompt of {longest} tokens plus max_tokens exceeds max_model_len"
        )
    # Identical across conditions only if tokenizer, chat template, instruction
    # and questions are all identical.
    fingerprint = hashlib.sha256(json.dumps(token_ids).encode("utf-8")).hexdigest()
    return QualityPrompts(prompts, token_ids, fingerprint)


async def _execute_quality(
    config: E011Config,
    items: Sequence[GSM8KItem],
    *,
    prepared: QualityPrompts,
    client: httpx.AsyncClient | None,
    condition_dir: Path,
) -> dict[str, Any]:
    """Answer every GSM8K question greedily and score the final numbers."""
    prompts, token_ids = prepared.prompts, prepared.token_ids
    fingerprint = prepared.fingerprint
    limit = asyncio.Semaphore(config.quality_concurrency)

    async def answer(prompt: str) -> tuple[CompletionResult | None, str | None]:
        async with limit:
            try:
                result = await vllm_complete(
                    config.model,
                    prompt,
                    config.quality_max_tokens,
                    base_url=config.base_url,
                    client=client,
                    temperature=0.0,
                    request_timeout_seconds=config.request_timeout_seconds,
                )
            except (httpx.HTTPError, ValueError) as exc:
                return None, str(exc) or exc.__class__.__name__
            return result, None

    started = time.perf_counter()
    answers = await asyncio.gather(*(answer(prompt) for prompt in prompts))
    wall_seconds = time.perf_counter() - started

    rows = []
    for item, ids, (result, error) in zip(items, token_ids, answers):
        extracted = (
            extract_final_answer(result.text)
            if result is not None
            else ExtractedAnswer(value=None, method=None)
        )
        rows.append(
            {
                "index": item.index,
                "gold": item.gold,
                "prediction": extracted.value,
                "extraction": extracted.method,
                "correct": answers_match(extracted.value, item.gold),
                "finish_reason": result.finish_reason if result else None,
                "prompt_tokens": len(ids),
                "server_prompt_tokens": result.prompt_tokens if result else None,
                "completion_tokens": result.completion_tokens if result else None,
                "error": error,
                "output": result.text if result else None,
            }
        )
    quality_dir = condition_dir / "quality"
    quality_dir.mkdir()
    with (quality_dir / "gsm8k_results.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")

    completion = [row["completion_tokens"] or 0 for row in rows]
    reported = [row for row in rows if row["server_prompt_tokens"] is not None]
    return {
        "results_file": "quality/gsm8k_results.jsonl",
        "dataset_path": config.dataset_path,
        "dataset_sha256": config.dataset_sha256,
        "question_count": len(rows),
        "instruction": config.instruction,
        "max_tokens": config.quality_max_tokens,
        "concurrency": config.quality_concurrency,
        "prompt_token_fingerprint": fingerprint,
        "accuracy": asdict(summarize_accuracy([row["correct"] for row in rows])),
        "failed_requests": sum(row["error"] is not None for row in rows),
        "truncated": sum(row["finish_reason"] == "length" for row in rows),
        "unanswered": sum(row["prediction"] is None for row in rows),
        "boxed_answers": sum(row["extraction"] == "boxed" for row in rows),
        "mean_completion_tokens": sum(completion) / len(rows),
        "wall_seconds": wall_seconds,
        "output_token_throughput": sum(completion) / wall_seconds
        if wall_seconds > 0
        else None,
        "prompt_tokens_match_server": bool(reported)
        and all(
            row["server_prompt_tokens"] == row["prompt_tokens"] for row in reported
        ),
    }


def summarize_e011_runs(
    run_dirs: Sequence[Path | str], *, output_root: Path
) -> tuple[Path, dict[str, Any]]:
    """Pair the BF16 and AWQ conditions after checking they are comparable."""
    by_name: dict[str, dict[str, Any]] = {}
    dirs: dict[str, Path] = {}
    for raw in run_dirs:
        path = Path(raw) / "e011_condition.json"
        if not path.is_file():
            raise ValueError(f"missing E011 condition artifact: {path}")
        item = json.loads(path.read_text(encoding="utf-8"))
        if item.get("experiment_id") != "E011":
            raise ValueError(f"unexpected experiment in {path}")
        by_name[str(item["condition"])] = item
        dirs[str(item["condition"])] = Path(raw)
    if set(by_name) != set(CONDITIONS) or len(run_dirs) != len(CONDITIONS):
        raise ValueError(
            "E011 requires exactly one bf16 and one awq_int4 condition; "
            f"observed={sorted(by_name)}"
        )
    bf16, awq = by_name["bf16"], by_name["awq_int4"]
    comparability = _comparability_checks(bf16, awq)
    if not comparability["same_workload_plan"]:
        raise ValueError("E011 conditions must share the same request plan")

    baseline_rows = _load_rows(dirs["bf16"], bf16)
    candidate_rows = _load_rows(dirs["awq_int4"], awq)
    if [row["index"] for row in baseline_rows] != [
        row["index"] for row in candidate_rows
    ]:
        raise ValueError("E011 quality results do not cover the same questions")
    paired = compare_paired_accuracy(
        [row["correct"] for row in baseline_rows],
        [row["correct"] for row in candidate_rows],
    )
    count = len(baseline_rows)
    pairs = list(zip(baseline_rows, candidate_rows))

    valid = all(comparability.values()) and all(
        item["success"] and item["mechanism_valid"] for item in (bf16, awq)
    )
    summary = {
        "experiment_id": "E011",
        "status": "SUCCESS" if valid else "INVALID",
        "pilot": bf16["pilot"] or awq["pilot"],
        "comparability_checks": comparability,
        "models": {"bf16": bf16["model"], "awq_int4": awq["model"]},
        "server_quantization": {
            name: item["server_model_config"]["quantization"]
            for name, item in by_name.items()
        },
        "memory": {
            **{name: item["memory"] for name, item in by_name.items()},
            "kv_cache_tokens_ratio": _ratio(
                awq["memory"]["kv_cache_tokens"], bf16["memory"]["kv_cache_tokens"]
            ),
        },
        "speed": _speed_summary(bf16, awq),
        "capacity": [
            _capacity_pair(base_point, awq_point)
            for base_point, awq_point in zip(bf16["capacity"], awq["capacity"])
        ],
        "capacity_highlights": {
            name: _capacity_highlights(item["capacity"])
            for name, item in by_name.items()
        },
        "quality": {
            "bf16": _quality_overview(bf16["quality"]),
            "awq_int4": _quality_overview(awq["quality"]),
            "paired": asdict(paired),
            "same_final_answer": sum(
                a["prediction"] == b["prediction"] for a, b in pairs
            )
            / count,
            "identical_output": sum(a["output"] == b["output"] for a, b in pairs)
            / count,
        },
    }
    out = _new_dir(output_root, "E011_comparison")
    _write_json(out / "e011_summary.json", summary)
    generate_e011_plots(summary, out / "plots")
    return out, summary


def _load_rows(run_dir: Path, condition: dict[str, Any]) -> list[dict[str, Any]]:
    path = run_dir / condition["quality"]["results_file"]
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _comparability_checks(bf16: dict[str, Any], awq: dict[str, Any]) -> dict[str, bool]:
    """Check that the weights are the only meaningful difference."""

    def plan(item: dict[str, Any]) -> list[Any]:
        points = [item["speed"]["decode"], item["speed"]["prefill"], *item["capacity"]]
        return [
            [
                point["concurrency"],
                point["prompt_tokens"],
                point["max_output_tokens"],
                point["num_requests"],
            ]
            for point in points
        ] + [[item["quality"]["dataset_sha256"], item["quality"]["question_count"]]]

    def inputs(item: dict[str, Any]) -> list[Any]:
        points = [item["speed"]["decode"], item["speed"]["prefill"], *item["capacity"]]
        return [point["input_tokens"] for point in points] + [
            item["quality"]["prompt_token_fingerprint"]
        ]

    def same(*keys: str) -> bool:
        left: Any = bf16
        right: Any = awq
        for key in keys:
            left, right = left[key], right[key]
        return left is not None and left == right

    awq_names = awq["config"]["expected_quantization"] or []
    return {
        "same_workload_plan": plan(bf16) == plan(awq),
        # Same tokenizer, chat template and prompts, token for token.
        "same_prompt_tokens": inputs(bf16) == inputs(awq),
        "same_activation_dtype": same("server_model_config", "dtype"),
        "same_max_model_len": same("server_model_config", "max_model_len"),
        "same_generation_config": same("server_model_config", "generation_config"),
        "same_scheduler": bf16["server_scheduler_config"]
        == awq["server_scheduler_config"],
        "same_gpu_memory_utilization": same(
            "server_cache_config", "gpu_memory_utilization"
        ),
        "same_block_size": same("server_cache_config", "block_size"),
        "same_quality_sampling": bf16["quality"]["instruction"]
        == awq["quality"]["instruction"]
        and bf16["quality"]["max_tokens"] == awq["quality"]["max_tokens"],
        "quantization_as_expected": bf16["server_model_config"]["quantization"] is None
        and awq["server_model_config"]["quantization"] in awq_names,
    }


def _stat(point: dict[str, Any], metric: str, quantile: str) -> float | None:
    stats = point["benchmark"].get(metric)
    return float(stats[quantile]) if stats else None


def _speed_summary(bf16: dict[str, Any], awq: dict[str, Any]) -> dict[str, Any]:
    def values(item: dict[str, Any]) -> dict[str, float | None]:
        decode, prefill = item["speed"]["decode"], item["speed"]["prefill"]
        tpot = _stat(decode, "tpot_stats", "p50")
        return {
            "decode_tpot_p50": tpot,
            "decode_tpot_p95": _stat(decode, "tpot_stats", "p95"),
            "decode_tokens_per_second": 1.0 / tpot if tpot else None,
            "prefill_ttft_p50": _stat(prefill, "ttft_stats", "p50"),
            "prefill_ttft_p95": _stat(prefill, "ttft_stats", "p95"),
        }

    base, cand = values(bf16), values(awq)
    return {
        "bf16": base,
        "awq_int4": cand,
        "changes_percent": {
            key: _relative_change(base[key], cand[key]) for key in base
        },
    }


def _capacity_values(point: dict[str, Any]) -> dict[str, float | None]:
    bench, gauges = point["benchmark"], point["gauges"]
    return {
        "request_throughput": bench["request_throughput"],
        "output_token_throughput": bench["output_token_throughput"],
        "ttft_p50": _stat(point, "ttft_stats", "p50"),
        "ttft_p95": _stat(point, "ttft_stats", "p95"),
        "tpot_p50": _stat(point, "tpot_stats", "p50"),
        "e2e_p50": _stat(point, "e2e_latency_stats", "p50"),
        "peak_running": gauges["peak"]["running"],
        "peak_waiting": gauges["peak"]["waiting"],
        "peak_kv_cache_usage": gauges["peak"]["kv_cache_usage"],
        "preemptions": point["preemptions"],
    }


def _capacity_pair(bf16: dict[str, Any], awq: dict[str, Any]) -> dict[str, Any]:
    base, cand = _capacity_values(bf16), _capacity_values(awq)
    return {
        "concurrency": bf16["concurrency"],
        "bf16": base,
        "awq_int4": cand,
        "changes_percent": {
            key: _relative_change(base[key], cand[key])
            for key in (
                "output_token_throughput",
                "ttft_p50",
                "ttft_p95",
                "tpot_p50",
                "e2e_p50",
            )
        },
    }


def _capacity_highlights(points: Sequence[dict[str, Any]]) -> dict[str, Any]:
    values = [(point["concurrency"], _capacity_values(point)) for point in points]
    best_users, best = max(values, key=lambda item: item[1]["output_token_throughput"])
    running = [item["peak_running"] for _, item in values if item["peak_running"]]
    return {
        "peak_output_token_throughput": best["output_token_throughput"],
        "peak_throughput_concurrency": best_users,
        # A KV-limited server stops admitting requests, so running plateaus.
        "max_observed_running": max(running) if running else None,
        "total_preemptions": sum(item["preemptions"] or 0 for _, item in values),
    }


def _quality_overview(quality: dict[str, Any]) -> dict[str, Any]:
    return {
        **quality["accuracy"],
        "truncated": quality["truncated"],
        "unanswered": quality["unanswered"],
        "boxed_answers": quality["boxed_answers"],
        "mean_completion_tokens": quality["mean_completion_tokens"],
    }


def _int_label(labels: dict[str, str], key: str) -> int | None:
    try:
        return int(labels[key])
    except (KeyError, ValueError):
        return None


def _ratio(numerator: float | None, denominator: float | None) -> float | None:
    return float(numerator) / float(denominator) if numerator and denominator else None


def _relative_change(baseline: float | None, candidate: float | None) -> float | None:
    if baseline is None or candidate is None or not baseline:
        return None
    return ((float(candidate) - float(baseline)) / float(baseline)) * 100.0


def _new_dir(root: Path, prefix: str) -> Path:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    path = root / f"{prefix}_{timestamp}_{uuid.uuid4().hex[:8]}"
    path.mkdir(parents=True, exist_ok=False)
    return path


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _ms(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 1000:.0f} ms"


def _num(value: float | None, fmt: str = "{:.0f}") -> str:
    return "n/a" if value is None else fmt.format(value)


def print_condition(condition: dict[str, Any]) -> None:
    memory, speed = condition["memory"], condition["speed"]
    quality = condition["quality"]
    print("=" * 96)
    print(
        f" E011 CONDITION: {condition['condition']} "
        f"(server quantization: {condition['server_model_config']['quantization']})"
    )
    print("=" * 96)
    print(
        f" KV cache: {_num(memory['kv_cache_tokens'])} tokens "
        f"= {_num(memory['max_concurrent_capacity_requests'])} requests of "
        f"{memory['capacity_request_tokens']} tokens"
    )
    print(
        f" Decode TPOT P50: {_ms(_stat(speed['decode'], 'tpot_stats', 'p50'))}   "
        f"Prefill TTFT P50: {_ms(_stat(speed['prefill'], 'ttft_stats', 'p50'))}"
    )
    print("-" * 96)
    print(
        f"{'Users':>5} | {'Output tok/s':>12} | {'TTFT P50':>9} | {'TTFT P95':>9} | "
        f"{'TPOT P50':>8} | {'Running':>7} | {'Waiting':>7} | {'KV peak':>7} | "
        f"{'Preempt':>7}"
    )
    for point in condition["capacity"]:
        values = _capacity_values(point)
        kv = values["peak_kv_cache_usage"]
        print(
            f"{point['concurrency']:>5} | "
            f"{values['output_token_throughput']:>12.0f} | "
            f"{_ms(values['ttft_p50']):>9} | {_ms(values['ttft_p95']):>9} | "
            f"{_ms(values['tpot_p50']):>8} | {_num(values['peak_running']):>7} | "
            f"{_num(values['peak_waiting']):>7} | "
            f"{'n/a' if kv is None else f'{kv:.0%}':>7} | "
            f"{_num(values['preemptions']):>7}"
        )
    print("-" * 96)
    accuracy = quality["accuracy"]
    print(
        f" GSM8K: {accuracy['correct']}/{accuracy['count']} = "
        f"{accuracy['accuracy']:.1%} (95% CI {accuracy['ci_low']:.1%}-"
        f"{accuracy['ci_high']:.1%}); truncated {quality['truncated']}, "
        f"unanswered {quality['unanswered']}"
    )
    print("=" * 96)
    print(f" Success: {condition['success']}")
    print(f" Mechanism valid: {condition['mechanism_valid']}")
    for name, passed in condition["mechanism_checks"].items():
        print(f"   {name}: {'ok' if passed else 'FAILED'}")


def print_summary(summary: dict[str, Any]) -> None:
    print(f"E011 summary status: {summary['status']}")
    for name, passed in summary["comparability_checks"].items():
        print(f"  {name}: {'ok' if passed else 'FAILED'}")
    memory = summary["memory"]
    print(
        f"KV cache tokens: BF16 {_num(memory['bf16']['kv_cache_tokens'])}, "
        f"AWQ {_num(memory['awq_int4']['kv_cache_tokens'])} "
        f"(x{_num(memory['kv_cache_tokens_ratio'], '{:.2f}')})"
    )
    print("Single-request speed, AWQ relative to BF16:")
    for name, value in summary["speed"]["changes_percent"].items():
        print(f"  {name}: {'n/a' if value is None else f'{value:+.1f}%'}")
    for name, item in summary["capacity_highlights"].items():
        print(
            f"{name}: peak {item['peak_output_token_throughput']:.0f} output tok/s at "
            f"{item['peak_throughput_concurrency']} users, max running "
            f"{_num(item['max_observed_running'])}, preemptions "
            f"{item['total_preemptions']:.0f}"
        )
    quality = summary["quality"]
    paired = quality["paired"]
    p_value = paired["mcnemar_p_value"]
    p_text = "p<0.001" if p_value < 0.001 else f"p={p_value:.3f}"
    print(
        f"GSM8K accuracy: BF16 {quality['bf16']['accuracy']:.1%}, "
        f"AWQ {quality['awq_int4']['accuracy']:.1%}; difference "
        f"{paired['difference'] * 100:+.1f} points (95% CI "
        f"{paired['difference_ci_low'] * 100:+.1f} to "
        f"{paired['difference_ci_high'] * 100:+.1f}); only BF16 right "
        f"{paired['baseline_only']}, only AWQ right {paired['candidate_only']}, "
        f"McNemar {p_text}"
    )


def create_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="E011 — BF16 versus 4-bit AWQ weights",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--config", help="Run one isolated E011 condition")
    mode.add_argument(
        "--summarize",
        nargs=2,
        metavar="RUN_DIR",
        help="Combine one bf16 and one awq_int4 condition",
    )
    parser.add_argument(
        "--pilot",
        action="store_true",
        help=(
            f"{PILOT_SPEED_REQUESTS} requests per speed test, the first "
            f"{PILOT_CAPACITY_LEVELS} concurrency levels and {PILOT_QUESTIONS} "
            "GSM8K questions"
        ),
    )
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--output-dir", default=None)
    return parser


async def main_async(args: argparse.Namespace) -> int:
    if args.summarize:
        try:
            out, summary = summarize_e011_runs(
                args.summarize, output_root=Path(args.output_dir or "runs")
            )
        except (OSError, ValueError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        print_summary(summary)
        print(f"Artifacts: {out}")
        return 0 if summary["status"] == "SUCCESS" else 2

    try:
        config = load_e011_config(args.config)
        if args.base_url:
            config = replace(config, base_url=args.base_url)
        if args.pilot:
            config = pilot_config(config)
        condition_dir, condition = await execute_e011_condition(
            config,
            output_root=Path(args.output_dir or config.output_dir),
            pilot=args.pilot,
        )
    except (OSError, ValueError, httpx.HTTPError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print_condition(condition)
    print(f"Artifacts: {condition_dir}")
    return 0 if condition["success"] and condition["mechanism_valid"] else 2


def main() -> None:
    sys.exit(asyncio.run(main_async(create_parser().parse_args())))


if __name__ == "__main__":
    main()
