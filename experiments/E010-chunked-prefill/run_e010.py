"""E010 — chunked prefill OFF versus ON under mixed short/long traffic."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import uuid
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import httpx

from inference_os.config import OpenLoopSweepConfig, load_config
from inference_os.metrics.buckets import summarize_length_buckets
from inference_os.metrics.itl import summarize_itl
from inference_os.metrics.request import RequestMeasurement
from inference_os.reports.plots import generate_e010_plots
from inference_os.results.persistence import load_benchmark_run
from inference_os.runner.load_engine import execute_open_loop_benchmark
from inference_os.telemetry.vllm_metrics import (
    VLLMMetricsSnapshot,
    compute_histogram_count_above_delta,
    compute_prefix_cache_delta,
    fetch_vllm_metrics,
    persist_cache_metric_artifacts,
    validate_cache_server_config,
)
from inference_os.telemetry.vllm_server import (
    fetch_vllm_scheduler_config,
    validate_scheduler_server_config,
)
from inference_os.workloads.base import Tokenizer

CONDITIONS = ("chunked_off", "chunked_on")
# On the RTX 3090 a 4,096-token prefill takes about 1.07 s and a 512-token chunk
# about 0.15 s, so 0.5 s separates a frozen response from a normal chunked step.
# It is also an exact boundary of vLLM's own ITL histogram, so the client and the
# server count the same event.
STALL_THRESHOLD_SECONDS = 0.5
SERVER_ITL_METRIC = "vllm:inter_token_latency_seconds"
# Below this, vLLM merged tokens into shared chunks and gaps are not token gaps.
MIN_CHUNKS_PER_OUTPUT_TOKEN = 0.9
PILOT_REQUESTS_PER_RATE = 8


def create_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="E010 — Chunked Prefill OFF versus ON",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--config", help="Run one isolated E010 condition")
    mode.add_argument(
        "--summarize",
        nargs=2,
        metavar="RUN_DIR",
        help="Combine one chunked-OFF and one chunked-ON condition",
    )
    parser.add_argument(
        "--pilot",
        action="store_true",
        help=f"Run {PILOT_REQUESTS_PER_RATE} requests per rate",
    )
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--output-dir", default=None)
    return parser


def load_e010_config(path: Path | str) -> OpenLoopSweepConfig:
    loaded = load_config(path)
    if not isinstance(loaded, OpenLoopSweepConfig):
        raise ValueError("E010 requires an open-loop config with request_rates")
    base = loaded.base_config
    if loaded.experiment_id != "E010" or base.workload is None:
        raise ValueError("E010 requires experiment_id E010 and a workload")
    if len(base.workload.input_tokens.values) < 2:
        raise ValueError("E010 requires both short and long prompts")
    if base.enable_prefix_caching:
        raise ValueError("E010 requires prefix caching disabled")
    if not base.record_chunk_times:
        raise ValueError("E010 requires record_chunk_times enabled")
    if base.enable_chunked_prefill != (base.chunked_prefill is not None):
        raise ValueError(
            "E010 requires a chunked_prefill token budget exactly when "
            "enable_chunked_prefill is true"
        )
    return loaded


def condition_name(sweep: OpenLoopSweepConfig) -> str:
    return "chunked_on" if sweep.base_config.enable_chunked_prefill else "chunked_off"


async def execute_e010_condition(
    sweep: OpenLoopSweepConfig,
    *,
    output_root: Path,
    pilot: bool = False,
    tokenizer: Tokenizer | None = None,
    client: httpx.AsyncClient | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Run every offered rate against one verified server configuration."""
    base = sweep.base_config
    assert base.workload is not None
    prompt_lengths = base.workload.input_tokens.values

    # Verify the live server before spending any GPU time.
    preflight = await fetch_vllm_metrics(base.base_url, client=client)
    cache_config = validate_cache_server_config(
        preflight,
        expected_enabled=False,
        expected_block_size=base.workload.prompt_reuse.cache_block_size_tokens,
    )
    scheduler_config = await fetch_vllm_scheduler_config(base.base_url, client=client)
    validate_scheduler_server_config(
        scheduler_config,
        expected_enabled=base.enable_chunked_prefill,
        expected_token_budget=base.chunked_prefill,
        longest_prompt_tokens=max(prompt_lengths),
    )

    if tokenizer is None:
        from inference_os.workloads.hf_tokenizer import HFTokenizer

        tokenizer = HFTokenizer.from_pretrained(base.model)

    name = condition_name(sweep)
    condition_dir = _new_dir(output_root, f"E010_{name}")
    points = [
        await _execute_rate(
            sweep,
            rate=rate,
            condition_dir=condition_dir,
            preflight=preflight,
            tokenizer=tokenizer,
            client=client,
        )
        for rate in sweep.request_rates
    ]
    condition = {
        "experiment_id": "E010",
        "condition": name,
        "pilot": pilot,
        "success": all(point["success"] for point in points),
        "mechanism_valid": all(
            all(point["mechanism_checks"].values()) for point in points
        ),
        "model": base.model,
        "token_budget": scheduler_config.max_num_batched_tokens,
        "server_scheduler_config": asdict(scheduler_config),
        "server_cache_config": asdict(cache_config),
        "prompt_lengths": sorted(set(prompt_lengths)),
        "requests_per_rate": sweep.requests_per_rate,
        "slo_definition": asdict(sweep.slo),
        "points": points,
    }
    _write_json(condition_dir / "e010_condition.json", condition)
    return condition_dir, condition


async def _execute_rate(
    sweep: OpenLoopSweepConfig,
    *,
    rate: float,
    condition_dir: Path,
    preflight: VLLMMetricsSnapshot,
    tokenizer: Tokenizer,
    client: httpx.AsyncClient | None,
) -> dict[str, Any]:
    """Run one offered rate and separate short-request from long-request results."""
    base = sweep.base_config
    before_box: list[VLLMMetricsSnapshot] = []

    async def measured_start() -> None:
        before_box.append(await fetch_vllm_metrics(base.base_url, client=client))

    run_dir, result, slo, gpu = await execute_open_loop_benchmark(
        replace(
            base,
            num_requests=_request_count(sweep, rate),
            output_dir=str(condition_dir / f"rate_{rate:g}"),
        ),
        request_rate=rate,
        duration_seconds=sweep.duration_for_rate(rate),
        max_in_flight=sweep.max_in_flight,
        max_drain_seconds=sweep.max_drain_seconds,
        slo=sweep.slo,
        tokenizer=tokenizer,
        client=client,
        after_warmup_hook=measured_start,
    )
    if len(before_box) != 1:
        raise RuntimeError("E010 did not capture measured-window start")
    after = await fetch_vllm_metrics(base.base_url, client=client)
    cache = compute_prefix_cache_delta(before_box[0], after)
    persist_cache_metric_artifacts(
        run_dir, preflight=preflight, before=before_box[0], after=after, delta=cache
    )

    loaded = load_benchmark_run(run_dir)
    classes = _summarize_classes(result.measured_requests, loaded)
    itl = summarize_itl(
        result.measured_requests, stall_threshold_seconds=STALL_THRESHOLD_SECONDS
    )
    point = {
        "offered_rate": rate,
        "run_dir": str(run_dir),
        "success": result.summary.failed_requests == 0,
        "mechanism_checks": {
            "server_config_verified": True,
            "no_prefix_cache_hits": cache.prefix_cache_hit_tokens in {None, 0},
            "chunks_are_single_tokens": (itl.chunks_per_output_token or 0.0)
            >= MIN_CHUNKS_PER_OUTPUT_TOKEN,
        },
        "benchmark": asdict(result.summary),
        "itl": asdict(itl),
        "server_stall_count": compute_histogram_count_above_delta(
            before_box[0], after, SERVER_ITL_METRIC, STALL_THRESHOLD_SECONDS
        ),
        "classes": classes,
        "workload_plan": [
            [item["target_input_tokens"], item["max_output_tokens"]]
            for item in loaded["workload"]
            if not item["is_warmup"]
        ],
        "load": loaded["summary"]["load"],
        "slo": asdict(slo),
        "gpu": asdict(gpu) if gpu is not None else None,
        "preemptions": cache.preemptions,
    }
    summary_path = run_dir / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["e010"] = {
        key: point[key]
        for key in ("mechanism_checks", "itl", "server_stall_count", "classes")
    }
    _write_json(summary_path, summary)
    return point


def summarize_e010_runs(
    run_dirs: Sequence[Path | str], *, output_root: Path
) -> tuple[Path, dict[str, Any]]:
    """Pair the two conditions after checking that they are comparable."""
    by_name: dict[str, dict[str, Any]] = {}
    for raw in run_dirs:
        path = Path(raw) / "e010_condition.json"
        if not path.is_file():
            raise ValueError(f"missing E010 condition artifact: {path}")
        item = json.loads(path.read_text(encoding="utf-8"))
        if item.get("experiment_id") != "E010":
            raise ValueError(f"unexpected experiment in {path}")
        by_name[str(item["condition"])] = item
    if set(by_name) != set(CONDITIONS) or len(run_dirs) != len(CONDITIONS):
        raise ValueError(
            "E010 requires exactly one chunked_off and one chunked_on condition; "
            f"observed={sorted(by_name)}"
        )
    off, on = by_name["chunked_off"], by_name["chunked_on"]
    comparability = _comparability_checks(off, on)
    if not comparability["same_workload_plan"]:
        raise ValueError("E010 conditions must share the same rates and request plan")

    valid = all(comparability.values()) and all(
        item["success"] and item["mechanism_valid"] for item in (off, on)
    )
    summary = {
        "experiment_id": "E010",
        "status": "SUCCESS" if valid else "INVALID",
        "pilot": off["pilot"] or on["pilot"],
        "comparability_checks": comparability,
        "stall_threshold_seconds": STALL_THRESHOLD_SECONDS,
        "token_budgets": {
            "chunked_off": off["token_budget"],
            "chunked_on": on["token_budget"],
        },
        "slo_definition": off["slo_definition"],
        "rates": [
            _paired_rate_summary(off_point, on_point)
            for off_point, on_point in zip(off["points"], on["points"])
        ],
    }
    out = _new_dir(output_root, "E010_comparison")
    _write_json(out / "e010_summary.json", summary)
    generate_e010_plots(summary["rates"], out / "plots")
    return out, summary


def _comparability_checks(off: dict[str, Any], on: dict[str, Any]) -> dict[str, bool]:
    """Check that chunked prefill is the only meaningful difference."""

    def plan(item: dict[str, Any]) -> list[Any]:
        return [
            [point["offered_rate"], point["workload_plan"]] for point in item["points"]
        ]

    def kv_blocks(item: dict[str, Any]) -> str | None:
        labels = item["server_cache_config"].get("labels") or {}
        return labels.get("num_gpu_blocks")

    return {
        "same_workload_plan": plan(off) == plan(on),
        "same_model": off["model"] == on["model"],
        "same_slo": off["slo_definition"] == on["slo_definition"],
        "same_max_num_seqs": off["server_scheduler_config"]["max_num_seqs"]
        == on["server_scheduler_config"]["max_num_seqs"],
        # Disabling chunking raises the token budget, which can shrink the KV pool.
        "same_kv_capacity": kv_blocks(off) is not None
        and kv_blocks(off) == kv_blocks(on),
    }


def _paired_rate_summary(off: dict[str, Any], on: dict[str, Any]) -> dict[str, Any]:
    def change(*keys: str) -> float | None:
        baseline: Any = off
        candidate: Any = on
        for key in keys:
            baseline = (baseline or {}).get(key)
            candidate = (candidate or {}).get(key)
        if baseline is None or candidate is None:
            return None
        return _relative_change(baseline, candidate)

    return {
        "offered_rate": off["offered_rate"],
        "chunked_off": off,
        "chunked_on": on,
        "changes_percent": {
            "short_worst_gap_p50": change(
                "classes", "short", "itl", "worst_gap_stats", "p50"
            ),
            "short_worst_gap_p95": change(
                "classes", "short", "itl", "worst_gap_stats", "p95"
            ),
            "pooled_itl_p95": change("itl", "gap_stats", "p95"),
            "stall_count": change("itl", "stall_count"),
            "short_ttft_p50": change("classes", "short", "ttft_stats", "p50"),
            "long_ttft_p50": change("classes", "long", "ttft_stats", "p50"),
            "short_tpot_p50": change("classes", "short", "tpot_stats", "p50"),
            "request_throughput": change("benchmark", "request_throughput"),
            "goodput": change("slo", "goodput"),
        },
    }


def _summarize_classes(
    measurements: Sequence[RequestMeasurement], loaded: dict[str, Any]
) -> dict[str, Any]:
    """Split results into the longest prompts ("long") and all others ("short")."""
    lengths = {
        str(item["request_id"]): int(item["target_input_tokens"])
        for item in loaded["workload"]
        if not item["is_warmup"]
    }
    longest = max(lengths.values())
    # Relabel exact lengths so several short lengths still form one class.
    labelled = [
        {**item, "target_input_tokens": int(item["target_input_tokens"] == longest)}
        for item in loaded["workload"]
    ]
    buckets = {
        bucket["token_length"]: bucket
        for bucket in summarize_length_buckets(
            loaded["requests"], labelled, bucket_field="target_input_tokens"
        )
    }
    classes = {}
    for label, key in (("short", 0), ("long", 1)):
        if key not in buckets:
            continue
        members = [
            item
            for item in measurements
            if (lengths[item.request_id] == longest) == bool(key)
        ]
        classes[label] = {
            **{k: v for k, v in buckets[key].items() if k != "token_length"},
            "itl": asdict(
                summarize_itl(members, stall_threshold_seconds=STALL_THRESHOLD_SECONDS)
            ),
        }
    return classes


def _request_count(sweep: OpenLoopSweepConfig, rate: float) -> int:
    if sweep.requests_per_rate is not None:
        return sweep.requests_per_rate
    return max(1, round(rate * sweep.duration_for_rate(rate)))


def _relative_change(baseline: float, candidate: float) -> float | None:
    return (
        ((float(candidate) - float(baseline)) / float(baseline)) * 100.0
        if baseline
        else None
    )


def _new_dir(root: Path, prefix: str) -> Path:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    path = root / f"{prefix}_{timestamp}_{uuid.uuid4().hex[:8]}"
    path.mkdir(parents=True, exist_ok=False)
    return path


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _milliseconds(stats: dict[str, Any] | None, quantile: str) -> str:
    return f"{stats[quantile] * 1000:.0f} ms" if stats else "n/a"


def print_condition(condition: dict[str, Any]) -> None:
    print("=" * 104)
    print(
        f" E010 CONDITION: {condition['condition']} "
        f"(token budget {condition['token_budget']})"
    )
    print("=" * 104)
    print(
        f"{'Rate':>6} | {'Short worst gap P50':>19} | {'P95':>8} | "
        f"{'Stalls':>6} | {'Server':>6} | {'Short TTFT P50':>14} | "
        f"{'Long TTFT P50':>13} | {'Req/s':>5}"
    )
    print("-" * 104)
    for point in condition["points"]:
        short = point["classes"]["short"]
        long = point["classes"].get("long") or {}
        worst = short["itl"]["worst_gap_stats"]
        print(
            f"{point['offered_rate']:>6g} | {_milliseconds(worst, 'p50'):>19} | "
            f"{_milliseconds(worst, 'p95'):>8} | "
            f"{point['itl']['stall_count']:>6} | "
            f"{point['server_stall_count'] or 0:>6g} | "
            f"{_milliseconds(short['ttft_stats'], 'p50'):>14} | "
            f"{_milliseconds(long.get('ttft_stats'), 'p50'):>13} | "
            f"{point['benchmark']['request_throughput']:>5.2f}"
        )
    print("=" * 104)
    print(f" Success: {condition['success']}")
    print(f" Mechanism valid: {condition['mechanism_valid']}")


def print_summary(summary: dict[str, Any]) -> None:
    print(f"E010 summary status: {summary['status']}")
    for name, passed in summary["comparability_checks"].items():
        print(f"  {name}: {'ok' if passed else 'FAILED'}")
    for item in summary["rates"]:
        print(f"Rate {item['offered_rate']:g} req/s, ON relative to OFF:")
        for name, value in item["changes_percent"].items():
            print(f"  {name}: {'n/a' if value is None else f'{value:+.1f}%'}")


async def main_async(args: argparse.Namespace) -> int:
    if args.summarize:
        try:
            out, summary = summarize_e010_runs(
                args.summarize, output_root=Path(args.output_dir or "runs")
            )
        except (OSError, ValueError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        print_summary(summary)
        print(f"Artifacts: {out}")
        return 0 if summary["status"] == "SUCCESS" else 2

    try:
        sweep = load_e010_config(args.config)
        if args.base_url:
            sweep = replace(
                sweep, base_config=replace(sweep.base_config, base_url=args.base_url)
            )
        if args.pilot:
            sweep = replace(
                sweep,
                requests_per_rate=PILOT_REQUESTS_PER_RATE,
                duration_seconds=None,
            )
        condition_dir, condition = await execute_e010_condition(
            sweep,
            output_root=Path(args.output_dir or sweep.base_config.output_dir),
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
