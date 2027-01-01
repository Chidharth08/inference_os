"""E012 — n-gram speculative decoding OFF versus ON: when does guessing pay off?"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import statistics
import sys
import uuid
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, AsyncGenerator, Callable, Sequence

import httpx
import yaml

from inference_os.backends.vllm import vllm_stream_completion
from inference_os.metrics.accuracy import (
    answers_match,
    compare_paired_accuracy,
    extract_final_answer,
)
from inference_os.reports.plots import generate_e012_plots
from inference_os.runner.benchmark import run_benchmark
from inference_os.telemetry.environment import capture_environment
from inference_os.telemetry.gpu import GPUTelemetrySampler
from inference_os.telemetry.vllm_metrics import (
    VLLMGaugePoller,
    compute_prefix_cache_delta,
    compute_spec_decode_delta,
    fetch_vllm_metrics,
    validate_cache_server_config,
)
from inference_os.telemetry.vllm_server import (
    fetch_vllm_server_info,
    parse_model_config,
    parse_scheduler_config,
    parse_speculative_config,
    parse_v2_model_runner_setting,
    validate_model_server_config,
    validate_scheduler_server_config,
)
from inference_os.workloads.code_edit import (
    generate_code_edit_tasks,
    render_code_edit_prompt,
    score_code_edit,
)
from inference_os.workloads.gsm8k import load_gsm8k, render_gsm8k_prompt

CONDITIONS = ("spec_off", "ngram")
WORKLOADS = ("code_edit", "gsm8k")
PILOT_LEVELS = 2


@dataclass(frozen=True, slots=True)
class SpeculativeSettings:
    """The n-gram proposer: guess up to k tokens by matching recent tokens."""

    method: str
    num_speculative_tokens: int
    prompt_lookup_max: int
    prompt_lookup_min: int


@dataclass(frozen=True, slots=True)
class E012Config:
    """One E012 condition. Only ``speculative`` may differ between the two."""

    condition: str
    model: str
    speculative: SpeculativeSettings | None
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
    async_scheduling: bool
    v2_model_runner: bool
    # Workloads.
    code_functions_per_file: int
    code_max_tokens: int
    dataset_path: str
    dataset_sha256: str
    instruction: str
    gsm8k_max_tokens: int
    # Closed-loop sweep.
    concurrency: tuple[int, ...]
    rounds: int
    min_requests: int
    warmup_requests: int
    poll_interval_seconds: float

    def requests(self, concurrency: int) -> int:
        return max(concurrency * self.rounds, self.min_requests)

    @property
    def measured_pool(self) -> int:
        """Every level uses the first prompts of one pool, so levels share prompts."""
        return self.requests(self.concurrency[-1])

    @property
    def pool_size(self) -> int:
        # Warm-up prompts come after the measured ones and are never measured.
        return self.measured_pool + self.warmup_requests


def _section(data: dict[str, Any], key: str, allowed: set[str]) -> dict[str, Any]:
    section = data.get(key)
    if not isinstance(section, dict):
        raise ValueError(f"E012 config needs a '{key}' mapping")
    unknown = set(section) - allowed
    if unknown:
        raise ValueError(f"unknown keys in E012 '{key}': {sorted(unknown)}")
    missing = allowed - set(section)
    if missing:
        raise ValueError(f"missing keys in E012 '{key}': {sorted(missing)}")
    return section


def load_e012_config(path: Path | str) -> E012Config:
    """Load and validate one E012 condition. Unknown keys are refused."""
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("E012 config must be a mapping")
    top = {
        "experiment_id",
        "condition",
        "model",
        "speculative",
        "base_url",
        "seed",
        "request_timeout_seconds",
        "telemetry_interval_seconds",
        "device_index",
        "output_dir",
        "server",
        "workloads",
        "load",
    }
    unknown = set(data) - top
    if unknown:
        raise ValueError(f"unknown keys in E012 config: {sorted(unknown)}")
    if data.get("experiment_id") != "E012":
        raise ValueError("E012 requires experiment_id E012")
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
            "async_scheduling",
            "v2_model_runner",
        },
    )
    workloads = _section(data, "workloads", set(WORKLOADS))
    code = _section(workloads, "code_edit", {"functions_per_file", "max_tokens"})
    gsm8k = _section(
        workloads,
        "gsm8k",
        {"dataset_path", "dataset_sha256", "instruction", "max_tokens"},
    )
    load = _section(
        data,
        "load",
        {
            "concurrency",
            "rounds",
            "min_requests",
            "warmup_requests",
            "poll_interval_seconds",
        },
    )
    raw_spec = data.get("speculative")
    speculative = None
    if raw_spec is not None:
        spec = _section(
            data,
            "speculative",
            {
                "method",
                "num_speculative_tokens",
                "prompt_lookup_max",
                "prompt_lookup_min",
            },
        )
        speculative = SpeculativeSettings(
            method=str(spec["method"]),
            num_speculative_tokens=int(spec["num_speculative_tokens"]),
            prompt_lookup_max=int(spec["prompt_lookup_max"]),
            prompt_lookup_min=int(spec["prompt_lookup_min"]),
        )
    config = E012Config(
        condition=str(data.get("condition")),
        model=str(data.get("model") or ""),
        speculative=speculative,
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
        async_scheduling=bool(server["async_scheduling"]),
        v2_model_runner=bool(server["v2_model_runner"]),
        code_functions_per_file=int(code["functions_per_file"]),
        code_max_tokens=int(code["max_tokens"]),
        dataset_path=str(gsm8k["dataset_path"]),
        dataset_sha256=str(gsm8k["dataset_sha256"]),
        instruction=str(gsm8k["instruction"]),
        gsm8k_max_tokens=int(gsm8k["max_tokens"]),
        concurrency=tuple(int(item) for item in load["concurrency"]),
        rounds=int(load["rounds"]),
        min_requests=int(load["min_requests"]),
        warmup_requests=int(load["warmup_requests"]),
        poll_interval_seconds=float(load["poll_interval_seconds"]),
    )
    _validate(config)
    return config


def _validate(config: E012Config) -> None:
    if config.condition not in CONDITIONS:
        raise ValueError(f"condition must be one of {list(CONDITIONS)}")
    if not config.model.strip():
        raise ValueError("model cannot be empty")
    if (config.condition == "spec_off") != (config.speculative is None):
        raise ValueError(
            "spec_off must have speculative: null and ngram must configure it"
        )
    spec = config.speculative
    if spec is not None:
        if spec.method != "ngram":
            raise ValueError("E012 tests the ngram method only")
        if spec.num_speculative_tokens <= 0:
            raise ValueError("num_speculative_tokens must be positive")
        if not 1 <= spec.prompt_lookup_min <= spec.prompt_lookup_max:
            raise ValueError("need 1 <= prompt_lookup_min <= prompt_lookup_max")
    if config.async_scheduling:
        # vLLM 0.30 cannot overlap scheduling with CPU n-gram drafting, so both
        # conditions must run without it to differ only in speculation.
        raise ValueError("E012 requires async_scheduling: false in both conditions")
    levels = config.concurrency
    if not levels or levels[0] <= 0 or any(b <= a for a, b in zip(levels, levels[1:])):
        raise ValueError("concurrency must be a strictly increasing positive list")
    if levels[-1] > config.max_num_seqs:
        raise ValueError("concurrency cannot exceed server max_num_seqs")
    if min(config.rounds, config.min_requests) <= 0 or config.warmup_requests < 0:
        raise ValueError("rounds and min_requests must be positive")
    if min(config.code_max_tokens, config.gsm8k_max_tokens) <= 0:
        raise ValueError("max_tokens must be positive")
    if config.poll_interval_seconds <= 0:
        raise ValueError("poll_interval_seconds must be positive")


def pilot_config(config: E012Config) -> E012Config:
    """The first two levels with two requests each, to check the pipeline."""
    return replace(
        config,
        concurrency=config.concurrency[:PILOT_LEVELS],
        rounds=1,
        min_requests=2,
        warmup_requests=1,
    )


@dataclass(frozen=True, slots=True)
class Workload:
    """One workload's prompts, realized and tokenized before any GPU work."""

    name: str
    prompts: list[str]
    prompt_tokens: list[int]
    max_tokens: int
    fingerprint: str
    score: Callable[[int, str], bool]


def prepare_workloads(config: E012Config, tokenizer: Any) -> dict[str, Workload]:
    """Render every prompt up front, so a template problem fails in seconds."""
    tasks = generate_code_edit_tasks(
        config.pool_size,
        seed=config.seed,
        functions_per_file=config.code_functions_per_file,
    )
    items = load_gsm8k(config.dataset_path, expected_sha256=config.dataset_sha256)
    if len(items) < config.pool_size:
        raise ValueError(
            f"GSM8K has {len(items)} questions; E012 needs {config.pool_size}"
        )
    items = items[: config.pool_size]

    def build(
        name: str,
        prompts: list[str],
        max_tokens: int,
        score: Callable[[int, str], bool],
    ) -> Workload:
        token_ids = [tokenizer.encode(prompt) for prompt in prompts]
        longest = max(len(ids) for ids in token_ids)
        if longest + max_tokens > config.max_model_len:
            raise ValueError(
                f"a {name} prompt of {longest} tokens plus max_tokens exceeds "
                "max_model_len"
            )
        fingerprint = hashlib.sha256(json.dumps(token_ids).encode("utf-8")).hexdigest()
        return Workload(
            name,
            prompts,
            [len(ids) for ids in token_ids],
            max_tokens,
            fingerprint,
            score,
        )

    return {
        "code_edit": build(
            "code_edit",
            [render_code_edit_prompt(tokenizer, task) for task in tasks],
            config.code_max_tokens,
            lambda index, text: score_code_edit(tasks[index], text),
        ),
        "gsm8k": build(
            "gsm8k",
            [
                render_gsm8k_prompt(tokenizer, item.question, config.instruction)
                for item in items
            ],
            config.gsm8k_max_tokens,
            lambda index, text: answers_match(
                extract_final_answer(text).value, items[index].gold
            ),
        ),
    }


async def verify_server(
    config: E012Config, *, client: httpx.AsyncClient | None
) -> dict[str, Any]:
    """Refuse a server that differs from the condition in anything that matters."""
    preflight = await fetch_vllm_metrics(config.base_url, client=client)
    cache_config = validate_cache_server_config(
        preflight,
        expected_enabled=False,
        expected_block_size=config.cache_block_size_tokens,
    )
    payload = await fetch_vllm_server_info(config.base_url, client=client)
    scheduler = parse_scheduler_config(payload)
    validate_scheduler_server_config(
        scheduler,
        expected_enabled=config.enable_chunked_prefill,
        expected_token_budget=config.max_num_batched_tokens,
        longest_prompt_tokens=None,
    )
    if scheduler.max_num_seqs != config.max_num_seqs:
        raise ValueError(
            "live vLLM max_num_seqs does not match the benchmark config: "
            f"expected {config.max_num_seqs}, observed {scheduler.max_num_seqs}"
        )
    if scheduler.async_scheduling is not config.async_scheduling:
        raise ValueError(
            "live vLLM async_scheduling does not match the benchmark config: "
            f"expected {config.async_scheduling}, observed "
            f"{scheduler.async_scheduling}; start vLLM with --no-async-scheduling"
        )
    model_config = parse_model_config(payload)
    validate_model_server_config(
        model_config,
        expected_model=config.model,
        expected_quantization=None,
        expected_dtype=config.dtype,
        expected_max_model_len=config.max_model_len,
        expected_generation_config=config.generation_config,
    )
    runner = parse_v2_model_runner_setting(payload)
    if runner is not config.v2_model_runner:
        raise ValueError(
            "live vLLM model-runner setting does not match the benchmark config: "
            f"expected VLLM_USE_V2_MODEL_RUNNER={int(config.v2_model_runner)}, "
            f"observed {runner}"
        )
    live_spec = parse_speculative_config(payload)
    expected = config.speculative
    if expected is None:
        if live_spec is not None:
            raise ValueError(
                f"spec_off server has speculative decoding on: {live_spec.method}"
            )
    elif live_spec is None or (
        live_spec.method,
        live_spec.num_speculative_tokens,
        live_spec.prompt_lookup_max,
        live_spec.prompt_lookup_min,
    ) != (
        expected.method,
        expected.num_speculative_tokens,
        expected.prompt_lookup_max,
        expected.prompt_lookup_min,
    ):
        raise ValueError(
            "live vLLM speculative config does not match the benchmark config: "
            f"expected {expected}, observed {live_spec}"
        )
    return {
        "preflight": preflight,
        "cache_config": cache_config,
        "scheduler": scheduler,
        "model_config": model_config,
        "speculative": live_spec,
        "v2_model_runner": runner,
    }


async def execute_e012_condition(
    config: E012Config,
    *,
    output_root: Path,
    pilot: bool = False,
    tokenizer: Any | None = None,
    client: httpx.AsyncClient | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Verify the server, then sweep concurrency for both workloads."""
    if tokenizer is None:
        from inference_os.workloads.hf_tokenizer import HFTokenizer

        tokenizer = HFTokenizer.from_pretrained(config.model)
    workloads = prepare_workloads(config, tokenizer)
    server = await verify_server(config, client=client)

    condition_dir = _new_dir(output_root, f"E012_{config.condition}")
    results: dict[str, Any] = {}
    for name in WORKLOADS:
        workload = workloads[name]
        points = []
        for users in config.concurrency:
            point = await _execute_point(
                config,
                workload,
                users,
                client=client,
                point_dir=condition_dir / f"{name}_c{users}",
            )
            points.append(point)
            print(_progress_line(name, point), flush=True)
        results[name] = {
            "prompt_token_fingerprint": workload.fingerprint,
            "max_tokens": workload.max_tokens,
            "mean_prompt_tokens": statistics.fmean(
                workload.prompt_tokens[: config.measured_pool]
            ),
            "points": points,
        }

    points = [point for item in results.values() for point in item["points"]]
    if config.speculative is None:
        speculation_seen = all(not point["spec_decode"]["drafts"] for point in points)
    else:
        speculation_seen = all(
            (point["spec_decode"]["drafts"] or 0) > 0 for point in points
        )
    labels = server["cache_config"].labels or {}
    blocks = int(labels["num_gpu_blocks"]) if "num_gpu_blocks" in labels else None
    spec = server["speculative"]
    condition = {
        "experiment_id": "E012",
        "condition": config.condition,
        "pilot": pilot,
        "success": all(point["success"] for point in points),
        "mechanism_checks": {
            "server_config_verified": True,
            "speculation_as_configured": speculation_seen,
            "no_prefix_cache_hits": all(
                point["prefix_cache_hit_tokens"] in {None, 0} for point in points
            ),
            "server_usage_reported": all(
                point["server_usage_reported"] for point in points
            ),
            "prompt_tokens_match_server": all(
                point["prompt_tokens_match_server"] for point in points
            ),
            "gauges_sampled": all(point["gauges"]["samples"] > 0 for point in points),
        },
        "model": config.model,
        "config": asdict(config),
        "server_model_config": asdict(server["model_config"]),
        "server_scheduler_config": asdict(server["scheduler"]),
        "server_cache_config": asdict(server["cache_config"]),
        "server_speculative_config": asdict(spec) if spec is not None else None,
        "v2_model_runner": server["v2_model_runner"],
        "memory": {
            "num_gpu_blocks": blocks,
            "kv_cache_tokens": (
                blocks * server["cache_config"].block_size if blocks else None
            ),
        },
        "environment": capture_environment().to_dict(),
        "workloads": results,
    }
    condition["mechanism_valid"] = all(condition["mechanism_checks"].values())
    _write_json(condition_dir / "e012_condition.json", condition)
    return condition_dir, condition


async def _execute_point(
    config: E012Config,
    workload: Workload,
    users: int,
    *,
    client: httpx.AsyncClient | None,
    point_dir: Path,
) -> dict[str, Any]:
    """Run one closed-loop level and record outputs, timing and server counters."""
    count = config.requests(users)
    streams: dict[int, tuple[dict[str, Any], list[str]]] = {}

    async def factory(
        request_id: str, index: int, is_warmup: bool
    ) -> tuple[AsyncGenerator[str, None], int, Callable[[], int]]:
        prompt_index = config.measured_pool + index if is_warmup else index
        info: dict[str, Any] = {}
        chunks: list[str] = []
        if not is_warmup:
            streams[index] = (info, chunks)

        async def stream() -> AsyncGenerator[str, None]:
            async for chunk in vllm_stream_completion(
                model=config.model,
                prompt=workload.prompts[prompt_index],
                max_tokens=workload.max_tokens,
                base_url=config.base_url,
                client=client,
                temperature=0.0,
                request_timeout_seconds=config.request_timeout_seconds,
                stream_info=info,
            ):
                chunks.append(chunk)
                yield chunk

        def output_tokens() -> int:
            # The server's count. A streamed chunk can hold several tokens.
            return int(info["completion_tokens"])

        return stream(), workload.prompt_tokens[prompt_index], output_tokens

    state: dict[str, Any] = {}

    async def measured_start() -> None:
        state["before"] = await fetch_vllm_metrics(config.base_url, client=client)
        poller = VLLMGaugePoller(
            config.base_url,
            client=client,
            interval_seconds=config.poll_interval_seconds,
        )
        poller.start()
        state["poller"] = poller

    sampler = GPUTelemetrySampler(
        interval_seconds=config.telemetry_interval_seconds,
        device_index=config.device_index,
    )
    try:
        async with sampler:
            result = await run_benchmark(
                request_factory=factory,
                num_requests=count,
                concurrency=users,
                warmup_requests=config.warmup_requests,
                after_warmup_hook=measured_start,
            )
    finally:
        gauges = await state["poller"].stop() if "poller" in state else None
    if gauges is None or "before" not in state:
        raise RuntimeError("E012 did not capture the measured-window start")
    after = await fetch_vllm_metrics(config.base_url, client=client)
    cache = compute_prefix_cache_delta(state["before"], after)
    spec = compute_spec_decode_delta(state["before"], after)

    rows = []
    for index, measurement in enumerate(result.measured_requests):
        info, chunks = streams.get(index, ({}, []))
        text = "".join(chunks)
        rows.append(
            {
                "index": index,
                "success": measurement.success,
                "error": measurement.error_message,
                "prompt_tokens": workload.prompt_tokens[index],
                "server_prompt_tokens": info.get("prompt_tokens"),
                "completion_tokens": info.get("completion_tokens"),
                "finish_reason": info.get("finish_reason"),
                "ttft_seconds": measurement.ttft_seconds,
                "tpot_seconds": measurement.tpot_seconds,
                "e2e_seconds": measurement.e2e_latency_seconds,
                "correct": measurement.success and workload.score(index, text),
                "output": text,
            }
        )
    point_dir.mkdir(parents=True, exist_ok=False)
    with (point_dir / "requests.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    (point_dir / "metrics_before.prom").write_text(
        state["before"].raw_text, encoding="utf-8"
    )
    (point_dir / "metrics_after.prom").write_text(after.raw_text, encoding="utf-8")

    reported = [row for row in rows if row["server_prompt_tokens"] is not None]
    gpu = sampler.get_summary()
    point = {
        "workload": workload.name,
        "concurrency": users,
        "num_requests": count,
        "max_tokens": workload.max_tokens,
        "requests_file": f"{point_dir.name}/requests.jsonl",
        "success": result.summary.failed_requests == 0,
        "benchmark": asdict(result.summary),
        "gauges": asdict(gauges),
        "preemptions": cache.preemptions,
        "prefix_cache_hit_tokens": cache.prefix_cache_hit_tokens,
        "spec_decode": spec.to_dict(),
        "correct": sum(bool(row["correct"]) for row in rows),
        "truncated": sum(row["finish_reason"] == "length" for row in rows),
        "mean_completion_tokens": statistics.fmean(
            [row["completion_tokens"] or 0 for row in rows]
        ),
        "server_usage_reported": all(
            row["completion_tokens"] is not None for row in rows
        ),
        "prompt_tokens_match_server": bool(reported)
        and all(
            row["server_prompt_tokens"] == row["prompt_tokens"] for row in reported
        ),
        "gpu": asdict(gpu) if gpu is not None else None,
    }
    _write_json(point_dir / "point.json", point)
    return point


def _progress_line(name: str, point: dict[str, Any]) -> str:
    tpot = _stat(point, "tpot_stats", "p50")
    rate = point["spec_decode"]["acceptance_rate"]
    return (
        f"  {name} c={point['concurrency']}: TPOT P50 {_ms(tpot)}, "
        f"{point['benchmark']['output_token_throughput']:.0f} output tok/s, "
        f"acceptance {'n/a' if rate is None else f'{rate:.0%}'}, "
        f"correct {point['correct']}/{point['num_requests']}"
    )


def summarize_e012_runs(
    run_dirs: Sequence[Path | str], *, output_root: Path
) -> tuple[Path, dict[str, Any]]:
    """Pair spec_off and ngram after checking they differ only in speculation."""
    by_name: dict[str, dict[str, Any]] = {}
    dirs: dict[str, Path] = {}
    for raw in run_dirs:
        path = Path(raw) / "e012_condition.json"
        if not path.is_file():
            raise ValueError(f"missing E012 condition artifact: {path}")
        item = json.loads(path.read_text(encoding="utf-8"))
        if item.get("experiment_id") != "E012":
            raise ValueError(f"unexpected experiment in {path}")
        by_name[str(item["condition"])] = item
        dirs[str(item["condition"])] = Path(raw)
    if set(by_name) != set(CONDITIONS) or len(run_dirs) != len(CONDITIONS):
        raise ValueError(
            "E012 requires exactly one spec_off and one ngram condition; "
            f"observed={sorted(by_name)}"
        )
    off, ngram = by_name["spec_off"], by_name["ngram"]
    checks = _comparability_checks(off, ngram)
    if not checks["same_workload_plan"]:
        raise ValueError("E012 conditions must share the same request plan")
    valid = all(checks.values()) and all(
        item["success"] and item["mechanism_valid"] for item in (off, ngram)
    )

    workloads: dict[str, Any] = {}
    for name in WORKLOADS:
        rows = {
            key: [
                _load_rows(dirs[key], point)
                for point in by_name[key]["workloads"][name]["points"]
            ]
            for key in CONDITIONS
        }
        pairs = [
            _pair(base, cand, base_rows, cand_rows)
            for base, cand, base_rows, cand_rows in zip(
                off["workloads"][name]["points"],
                ngram["workloads"][name]["points"],
                rows["spec_off"],
                rows["ngram"],
            )
        ]
        top_off, top_ngram = rows["spec_off"][-1], rows["ngram"][-1]
        paired = compare_paired_accuracy(
            [bool(row["correct"]) for row in top_off],
            [bool(row["correct"]) for row in top_ngram],
        )
        workloads[name] = {
            "mean_prompt_tokens": off["workloads"][name]["mean_prompt_tokens"],
            "points": pairs,
            # Same prompts at the lowest and highest level of one condition:
            # how much batching alone changes greedy outputs.
            "batching_noise_identical": {
                key: _identical_share(rows[key][0], rows[key][-1]) for key in CONDITIONS
            },
            "quality_at_top_level": {
                "concurrency": pairs[-1]["concurrency"],
                "spec_off_correct_rate": (paired.both_correct + paired.baseline_only)
                / paired.count,
                "ngram_correct_rate": (paired.both_correct + paired.candidate_only)
                / paired.count,
                "paired": asdict(paired),
            },
        }
    summary = {
        "experiment_id": "E012",
        "status": "SUCCESS" if valid else "INVALID",
        "pilot": off["pilot"] or ngram["pilot"],
        "comparability_checks": checks,
        "speculative_config": ngram["server_speculative_config"],
        "memory": {key: by_name[key]["memory"] for key in CONDITIONS},
        "workloads": workloads,
    }
    out = _new_dir(output_root, "E012_comparison")
    _write_json(out / "e012_summary.json", summary)
    generate_e012_plots(summary, out / "plots")
    return out, summary


def _load_rows(run_dir: Path, point: dict[str, Any]) -> list[dict[str, Any]]:
    path = run_dir / point["requests_file"]
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _comparability_checks(
    off: dict[str, Any], ngram: dict[str, Any]
) -> dict[str, bool]:
    """Check that speculation is the only difference between the conditions."""

    def plan(item: dict[str, Any]) -> list[Any]:
        return [
            [name, point["concurrency"], point["num_requests"], point["max_tokens"]]
            for name in WORKLOADS
            for point in item["workloads"][name]["points"]
        ]

    def same(*keys: str) -> bool:
        left: Any = off
        right: Any = ngram
        for key in keys:
            left, right = left[key], right[key]
        return left is not None and left == right

    expected = ngram["config"]["speculative"]
    live = ngram["server_speculative_config"] or {}
    return {
        "same_workload_plan": plan(off) == plan(ngram),
        "same_prompt_tokens": all(
            off["workloads"][name]["prompt_token_fingerprint"]
            == ngram["workloads"][name]["prompt_token_fingerprint"]
            for name in WORKLOADS
        ),
        "same_model": same("server_model_config"),
        "same_scheduler": same("server_scheduler_config"),
        "same_model_runner": off["v2_model_runner"] is False
        and ngram["v2_model_runner"] is False,
        "same_gpu_memory_utilization": same(
            "server_cache_config", "gpu_memory_utilization"
        ),
        "same_block_size": same("server_cache_config", "block_size"),
        "speculation_as_expected": off["server_speculative_config"] is None
        and expected is not None
        and all(live.get(key) == value for key, value in expected.items()),
    }


def _stat(point: dict[str, Any], metric: str, quantile: str) -> float | None:
    stats = point["benchmark"].get(metric)
    return float(stats[quantile]) if stats else None


def _point_values(point: dict[str, Any]) -> dict[str, float | None]:
    bench = point["benchmark"]
    return {
        "output_token_throughput": bench["output_token_throughput"],
        "request_throughput": bench["request_throughput"],
        "ttft_p50": _stat(point, "ttft_stats", "p50"),
        "tpot_p50": _stat(point, "tpot_stats", "p50"),
        "tpot_p95": _stat(point, "tpot_stats", "p95"),
        "e2e_p50": _stat(point, "e2e_latency_stats", "p50"),
        "peak_running": point["gauges"]["peak"]["running"],
        "preemptions": point["preemptions"],
        "correct_rate": point["correct"] / point["num_requests"],
        "truncated": point["truncated"],
        "mean_completion_tokens": point["mean_completion_tokens"],
        "gpu_utilization_mean": (point.get("gpu") or {}).get("avg_utilization_gpu_pct"),
    }


def _pair(
    off: dict[str, Any],
    ngram: dict[str, Any],
    off_rows: list[dict[str, Any]],
    ngram_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    base, cand = _point_values(off), _point_values(ngram)
    ratios = [
        b["tpot_seconds"] / c["tpot_seconds"]
        for b, c in zip(off_rows, ngram_rows)
        if b["tpot_seconds"] and c["tpot_seconds"]
    ]
    return {
        "concurrency": off["concurrency"],
        "num_requests": off["num_requests"],
        "spec_off": base,
        "ngram": cand,
        # Above 1 means n-gram speculation made each token faster.
        "tpot_speedup": _ratio(base["tpot_p50"], cand["tpot_p50"]),
        "paired_tpot_speedup_median": statistics.median(ratios) if ratios else None,
        "e2e_speedup": _ratio(base["e2e_p50"], cand["e2e_p50"]),
        "throughput_change_percent": _relative_change(
            base["output_token_throughput"], cand["output_token_throughput"]
        ),
        "identical_outputs": _identical_share(off_rows, ngram_rows),
        "acceptance": ngram["spec_decode"],
    }


def _identical_share(
    left: Sequence[dict[str, Any]], right: Sequence[dict[str, Any]]
) -> float | None:
    """Share of the shared prompts whose outputs match character for character."""
    pairs = list(zip(left, right))
    if not pairs:
        return None
    return sum(a["output"] == b["output"] for a, b in pairs) / len(pairs)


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
    return "n/a" if value is None else f"{value * 1000:.1f} ms"


def _x(value: float | None) -> str:
    return "n/a" if value is None else f"x{value:.2f}"


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.0%}"


def print_condition(condition: dict[str, Any]) -> None:
    spec = condition["server_speculative_config"]
    mode = (
        "off"
        if spec is None
        else f"{spec['method']}, k={spec['num_speculative_tokens']}"
    )
    print("=" * 96)
    print(f" E012 CONDITION: {condition['condition']} (speculation: {mode})")
    print("=" * 96)
    for name, item in condition["workloads"].items():
        print(f" {name} (mean prompt {item['mean_prompt_tokens']:.0f} tokens)")
        print(
            f"{'Users':>5} | {'TPOT P50':>9} | {'E2E P50':>8} | {'Output tok/s':>12} | "
            f"{'Accepted':>8} | {'Per draft':>9} | {'Correct':>9} | {'Truncated':>9}"
        )
        for point in item["points"]:
            values = _point_values(point)
            spec_stats = point["spec_decode"]
            per_draft = spec_stats["mean_accepted_per_draft"]
            e2e = values["e2e_p50"]
            print(
                f"{point['concurrency']:>5} | {_ms(values['tpot_p50']):>9} | "
                f"{'n/a' if e2e is None else f'{e2e:.1f} s':>8} | "
                f"{values['output_token_throughput']:>12.0f} | "
                f"{_pct(spec_stats['acceptance_rate']):>8} | "
                f"{'n/a' if per_draft is None else f'{per_draft:.2f}':>9} | "
                f"{point['correct']:>4}/{point['num_requests']:<4} | "
                f"{point['truncated']:>9}"
            )
        print("-" * 96)
    print(f" Success: {condition['success']}")
    print(f" Mechanism valid: {condition['mechanism_valid']}")
    for name, passed in condition["mechanism_checks"].items():
        print(f"   {name}: {'ok' if passed else 'FAILED'}")


def print_summary(summary: dict[str, Any]) -> None:
    print(f"E012 summary status: {summary['status']}")
    for name, passed in summary["comparability_checks"].items():
        print(f"  {name}: {'ok' if passed else 'FAILED'}")
    for name, item in summary["workloads"].items():
        print(f"{name}:")
        print(
            f"{'Users':>5} | {'TPOT off':>9} | {'TPOT ngram':>10} | {'Speedup':>7} | "
            f"{'Paired':>7} | {'Tok/s':>7} | {'Accepted':>8} | {'Identical':>9}"
        )
        for pair in item["points"]:
            change = pair["throughput_change_percent"]
            print(
                f"{pair['concurrency']:>5} | {_ms(pair['spec_off']['tpot_p50']):>9} | "
                f"{_ms(pair['ngram']['tpot_p50']):>10} | "
                f"{_x(pair['tpot_speedup']):>7} | "
                f"{_x(pair['paired_tpot_speedup_median']):>7} | "
                f"{'n/a' if change is None else f'{change:+.0f}%':>7} | "
                f"{_pct(pair['acceptance']['acceptance_rate']):>8} | "
                f"{_pct(pair['identical_outputs']):>9}"
            )
        noise = item["batching_noise_identical"]
        quality = item["quality_at_top_level"]
        paired = quality["paired"]
        print(
            f"  batching noise (lowest vs highest level, same prompts): identical "
            f"{_pct(noise['spec_off'])} off, {_pct(noise['ngram'])} ngram"
        )
        print(
            f"  correct at c={quality['concurrency']}: off "
            f"{quality['spec_off_correct_rate']:.1%}, ngram "
            f"{quality['ngram_correct_rate']:.1%} (only off {paired['baseline_only']}, "
            f"only ngram {paired['candidate_only']}, McNemar "
            f"p={paired['mcnemar_p_value']:.3f})"
        )


def create_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="E012 — n-gram speculative decoding OFF versus ON",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--config", help="Run one isolated E012 condition")
    mode.add_argument(
        "--summarize",
        nargs=2,
        metavar="RUN_DIR",
        help="Combine one spec_off and one ngram condition",
    )
    parser.add_argument(
        "--pilot",
        action="store_true",
        help=f"The first {PILOT_LEVELS} levels with 2 requests each",
    )
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--output-dir", default=None)
    return parser


async def main_async(args: argparse.Namespace) -> int:
    if args.summarize:
        try:
            out, summary = summarize_e012_runs(
                args.summarize, output_root=Path(args.output_dir or "runs")
            )
        except (OSError, ValueError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        print_summary(summary)
        print(f"Artifacts: {out}")
        return 0 if summary["status"] == "SUCCESS" else 2

    try:
        config = load_e012_config(args.config)
        if args.base_url:
            config = replace(config, base_url=args.base_url)
        if args.pilot:
            config = pilot_config(config)
        condition_dir, condition = await execute_e012_condition(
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
