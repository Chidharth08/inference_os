"""E011B — BF16 versus 4-bit AWQ when generation, not prefill, is the bottleneck."""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import json
import sys
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from types import ModuleType
from typing import Any, Sequence

import httpx
import yaml

from inference_os.config import BenchmarkConfig
from inference_os.reports.plots import generate_e011b_plots
from inference_os.telemetry.vllm_metrics import (
    fetch_vllm_metrics,
    validate_cache_server_config,
)
from inference_os.telemetry.vllm_server import (
    fetch_vllm_model_config,
    fetch_vllm_scheduler_config,
    validate_model_server_config,
    validate_scheduler_server_config,
)


def _load_e011() -> ModuleType:
    """Reuse E011's measured-point machinery instead of copying it."""
    if "run_e011" in sys.modules:
        return sys.modules["run_e011"]
    path = Path(__file__).resolve().parents[1] / "E011-awq-quantization/run_e011.py"
    spec = importlib.util.spec_from_file_location("run_e011", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["run_e011"] = module
    spec.loader.exec_module(module)
    return module


e011 = _load_e011()

CONDITIONS = e011.CONDITIONS
PILOT_LEVELS = 2


@dataclass(frozen=True, slots=True)
class E011BConfig:
    """One E011B condition: short prompts, long fixed-length outputs."""

    condition: str
    model: str
    expected_quantization: tuple[str, ...] | None
    base_url: str
    seed: int
    request_timeout_seconds: float
    telemetry_interval_seconds: float
    device_index: int
    output_dir: str
    dtype: str
    max_model_len: int
    generation_config: str
    enable_chunked_prefill: bool
    max_num_batched_tokens: int
    max_num_seqs: int
    cache_block_size_tokens: int
    prompt_tokens: int
    output_tokens: int
    concurrency: tuple[int, ...]
    rounds: int
    min_requests: int
    warmup_requests: int
    poll_interval_seconds: float

    def requests(self, concurrency: int) -> int:
        return max(concurrency * self.rounds, self.min_requests)

    @property
    def request_tokens(self) -> int:
        return self.prompt_tokens + self.output_tokens


_SERVER_KEYS = {
    "dtype",
    "max_model_len",
    "generation_config",
    "enable_chunked_prefill",
    "max_num_batched_tokens",
    "max_num_seqs",
    "cache_block_size_tokens",
}
_LOAD_KEYS = {
    "prompt_tokens",
    "max_output_tokens",
    "concurrency",
    "rounds",
    "min_requests",
    "warmup_requests",
    "poll_interval_seconds",
}


def load_e011b_config(path: Path | str) -> E011BConfig:
    """Load and validate one E011B condition. Unknown keys are refused."""
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("E011B config must be a mapping")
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
        "load",
    }
    unknown = set(data) - top
    if unknown:
        raise ValueError(f"unknown keys in E011B config: {sorted(unknown)}")
    if data.get("experiment_id") != "E011B":
        raise ValueError("E011B requires experiment_id E011B")
    server = e011._section(data, "server", _SERVER_KEYS)
    load = e011._section(data, "load", _LOAD_KEYS)
    raw_quant = data.get("expected_quantization")
    if raw_quant is not None and (
        not isinstance(raw_quant, list) or not raw_quant or not all(raw_quant)
    ):
        raise ValueError("expected_quantization must be null or a non-empty list")
    config = E011BConfig(
        condition=str(data.get("condition")),
        model=str(data.get("model") or ""),
        expected_quantization=(
            tuple(str(item) for item in raw_quant) if raw_quant else None
        ),
        base_url=str(data.get("base_url", "http://localhost:8000")),
        seed=int(data.get("seed", 42)),
        request_timeout_seconds=float(data.get("request_timeout_seconds", 1800.0)),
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
        prompt_tokens=int(load["prompt_tokens"]),
        output_tokens=int(load["max_output_tokens"]),
        concurrency=tuple(int(item) for item in load["concurrency"]),
        rounds=int(load["rounds"]),
        min_requests=int(load["min_requests"]),
        warmup_requests=int(load["warmup_requests"]),
        poll_interval_seconds=float(load["poll_interval_seconds"]),
    )
    _validate(config)
    return config


def _validate(config: E011BConfig) -> None:
    if config.condition not in CONDITIONS:
        raise ValueError(f"condition must be one of {list(CONDITIONS)}")
    if not config.model.strip():
        raise ValueError("model cannot be empty")
    if (config.condition == "bf16") != (config.expected_quantization is None):
        raise ValueError(
            "bf16 must expect no quantization and awq_int4 must name the "
            "quantization methods vLLM may report"
        )
    levels = config.concurrency
    if not levels or levels[0] <= 0 or any(b <= a for a, b in zip(levels, levels[1:])):
        raise ValueError("concurrency must be a strictly increasing positive list")
    if levels[-1] > config.max_num_seqs:
        raise ValueError("concurrency cannot exceed server max_num_seqs")
    if config.request_tokens > config.max_model_len:
        raise ValueError("a request exceeds max_model_len")
    if config.output_tokens <= config.prompt_tokens:
        raise ValueError("E011B needs outputs longer than prompts")
    if min(config.rounds, config.min_requests) <= 0:
        raise ValueError("rounds and min_requests must be positive")
    if config.poll_interval_seconds <= 0:
        raise ValueError("poll_interval_seconds must be positive")


def pilot_config(config: E011BConfig) -> E011BConfig:
    """The first two levels with a few short requests, to check the pipeline."""
    return replace(
        config,
        concurrency=config.concurrency[:PILOT_LEVELS],
        rounds=1,
        min_requests=2,
        warmup_requests=1,
        output_tokens=min(config.output_tokens, 256),
    )


def _benchmark_config(
    config: E011BConfig, *, users: int, output_dir: Path
) -> BenchmarkConfig:
    return BenchmarkConfig(
        model=config.model,
        base_url=config.base_url,
        prompt_tokens=config.prompt_tokens,
        max_output_tokens=config.output_tokens,
        num_requests=config.requests(users),
        warmup_requests=config.warmup_requests,
        seed=config.seed,
        temperature=0.0,
        request_timeout_seconds=config.request_timeout_seconds,
        telemetry_interval_seconds=config.telemetry_interval_seconds,
        device_index=config.device_index,
        experiment_id="E011B",
        output_dir=str(output_dir),
        enable_prefix_caching=False,
        chunked_prefill=(
            config.max_num_batched_tokens if config.enable_chunked_prefill else None
        ),
        enable_chunked_prefill=config.enable_chunked_prefill,
        concurrency=users,
        ignore_eos=True,
    )


async def execute_e011b_condition(
    config: E011BConfig,
    *,
    output_root: Path,
    pilot: bool = False,
    tokenizer: Any | None = None,
    client: httpx.AsyncClient | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Verify the live server, then run the decode-heavy concurrency sweep."""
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
        # Prompts are short on purpose; chunking is not what E011B studies.
        longest_prompt_tokens=None,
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

    condition_dir = e011._new_dir(output_root, f"E011B_{config.condition}")
    points = []
    for users in config.concurrency:
        point = await e011._execute_closed_loop_point(
            _benchmark_config(
                config, users=users, output_dir=condition_dir / f"decode_c{users}"
            ),
            preflight=preflight,
            tokenizer=tokenizer,
            client=client,
            poll_interval_seconds=config.poll_interval_seconds,
        )
        points.append(point)
        values = e011._capacity_values(point)
        print(
            f"  c={users}: {values['output_token_throughput']:.0f} output tok/s, "
            f"peak running {e011._num(values['peak_running'])}, "
            f"preemptions {e011._num(values['preemptions'])}",
            flush=True,
        )

    labels = cache_config.labels or {}
    blocks = int(labels["num_gpu_blocks"]) if "num_gpu_blocks" in labels else None
    kv_tokens = e011._int_label(labels, "kv_cache_size_tokens")
    if kv_tokens is None and blocks is not None:
        kv_tokens = blocks * cache_config.block_size
    block_size = cache_config.block_size
    blocks_per_request = -(-config.request_tokens // block_size)
    condition = {
        "experiment_id": "E011B",
        "condition": config.condition,
        "pilot": pilot,
        "success": all(point["success"] for point in points),
        "mechanism_checks": {
            "server_config_verified": True,
            "kv_cache_not_pinned": labels.get("num_gpu_blocks_override")
            in {None, "", "None"},
            "no_prefix_cache_hits": all(
                point["prefix_cache_hit_tokens"] in {None, 0} for point in points
            ),
            "outputs_reach_requested_length": all(
                (point["mean_output_fraction"] or 0.0) >= e011.MIN_OUTPUT_FRACTION
                for point in points
            ),
            "gauges_sampled": all(point["gauges"]["samples"] > 0 for point in points),
        },
        "model": config.model,
        "config": asdict(config),
        "server_model_config": asdict(model_config),
        "server_scheduler_config": asdict(scheduler),
        "server_cache_config": asdict(cache_config),
        "memory": {
            "num_gpu_blocks": blocks,
            "block_size": block_size,
            "kv_cache_tokens": kv_tokens,
            "request_tokens": config.request_tokens,
            "blocks_per_request": blocks_per_request,
            # vLLM stores KV in whole blocks, so count blocks, not tokens.
            "max_concurrent_requests": (
                blocks // blocks_per_request if blocks is not None else None
            ),
        },
        "points": points,
    }
    condition["mechanism_valid"] = all(condition["mechanism_checks"].values())
    e011._write_json(condition_dir / "e011b_condition.json", condition)
    return condition_dir, condition


def summarize_e011b_runs(
    run_dirs: Sequence[Path | str], *, output_root: Path
) -> tuple[Path, dict[str, Any]]:
    """Pair the BF16 and AWQ sweeps after checking they are comparable."""
    by_name: dict[str, dict[str, Any]] = {}
    for raw in run_dirs:
        path = Path(raw) / "e011b_condition.json"
        if not path.is_file():
            raise ValueError(f"missing E011B condition artifact: {path}")
        item = json.loads(path.read_text(encoding="utf-8"))
        if item.get("experiment_id") != "E011B":
            raise ValueError(f"unexpected experiment in {path}")
        by_name[str(item["condition"])] = item
    if set(by_name) != set(CONDITIONS) or len(run_dirs) != len(CONDITIONS):
        raise ValueError(
            "E011B requires exactly one bf16 and one awq_int4 condition; "
            f"observed={sorted(by_name)}"
        )
    bf16, awq = by_name["bf16"], by_name["awq_int4"]
    checks = _comparability_checks(bf16, awq)
    if not checks["same_workload_plan"]:
        raise ValueError("E011B conditions must share the same request plan")
    valid = all(checks.values()) and all(
        item["success"] and item["mechanism_valid"] for item in (bf16, awq)
    )
    pairs = [e011._capacity_pair(a, b) for a, b in zip(bf16["points"], awq["points"])]
    for pair, base_point, awq_point in zip(pairs, bf16["points"], awq["points"]):
        for key, point in (("bf16", base_point), ("awq_int4", awq_point)):
            pair[key]["gpu_utilization_mean"] = (point.get("gpu") or {}).get(
                "avg_utilization_gpu_pct"
            )
    summary = {
        "experiment_id": "E011B",
        "status": "SUCCESS" if valid else "INVALID",
        "pilot": bf16["pilot"] or awq["pilot"],
        "comparability_checks": checks,
        "models": {"bf16": bf16["model"], "awq_int4": awq["model"]},
        "workload": {
            "prompt_tokens": bf16["config"]["prompt_tokens"],
            "output_tokens": bf16["config"]["output_tokens"],
        },
        "memory": {
            "bf16": bf16["memory"],
            "awq_int4": awq["memory"],
            "kv_cache_tokens_ratio": e011._ratio(
                awq["memory"]["kv_cache_tokens"], bf16["memory"]["kv_cache_tokens"]
            ),
        },
        "points": pairs,
        "highlights": {
            name: e011._capacity_highlights(item["points"])
            for name, item in by_name.items()
        },
    }
    out = e011._new_dir(output_root, "E011B_comparison")
    e011._write_json(out / "e011b_summary.json", summary)
    generate_e011b_plots(summary, out / "plots")
    return out, summary


def _comparability_checks(bf16: dict[str, Any], awq: dict[str, Any]) -> dict[str, bool]:
    """Check that the weights are the only meaningful difference."""

    def plan(item: dict[str, Any]) -> list[Any]:
        return [
            [
                p["concurrency"],
                p["prompt_tokens"],
                p["max_output_tokens"],
                p["num_requests"],
            ]
            for p in item["points"]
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
        "same_prompt_tokens": [p["input_tokens"] for p in bf16["points"]]
        == [p["input_tokens"] for p in awq["points"]],
        "same_activation_dtype": same("server_model_config", "dtype"),
        "same_max_model_len": same("server_model_config", "max_model_len"),
        "same_generation_config": same("server_model_config", "generation_config"),
        "same_scheduler": bf16["server_scheduler_config"]
        == awq["server_scheduler_config"],
        "same_gpu_memory_utilization": same(
            "server_cache_config", "gpu_memory_utilization"
        ),
        "same_block_size": same("server_cache_config", "block_size"),
        "quantization_as_expected": bf16["server_model_config"]["quantization"] is None
        and awq["server_model_config"]["quantization"] in awq_names,
    }


def print_condition(condition: dict[str, Any]) -> None:
    memory = condition["memory"]
    print("=" * 96)
    print(
        f" E011B CONDITION: {condition['condition']} "
        f"(server quantization: {condition['server_model_config']['quantization']})"
    )
    print("=" * 96)
    print(
        f" KV cache: {e011._num(memory['num_gpu_blocks'])} blocks = "
        f"{e011._num(memory['max_concurrent_requests'])} requests of "
        f"{memory['request_tokens']} tokens"
    )
    print("-" * 96)
    print(
        f"{'Users':>5} | {'Output tok/s':>12} | {'TPOT P50':>8} | {'TTFT P95':>9} | "
        f"{'E2E P50':>8} | {'Running':>7} | {'Waiting':>7} | {'KV peak':>7} | "
        f"{'Preempt':>7}"
    )
    for point in condition["points"]:
        values = e011._capacity_values(point)
        kv = values["peak_kv_cache_usage"]
        e2e = values["e2e_p50"]
        print(
            f"{point['concurrency']:>5} | {values['output_token_throughput']:>12.0f} | "
            f"{e011._ms(values['tpot_p50']):>8} | {e011._ms(values['ttft_p95']):>9} | "
            f"{'n/a' if e2e is None else f'{e2e:.1f} s':>8} | "
            f"{e011._num(values['peak_running']):>7} | "
            f"{e011._num(values['peak_waiting']):>7} | "
            f"{'n/a' if kv is None else f'{kv:.0%}':>7} | "
            f"{e011._num(values['preemptions']):>7}"
        )
    print("=" * 96)
    print(f" Success: {condition['success']}")
    print(f" Mechanism valid: {condition['mechanism_valid']}")
    for name, passed in condition["mechanism_checks"].items():
        print(f"   {name}: {'ok' if passed else 'FAILED'}")


def print_summary(summary: dict[str, Any]) -> None:
    print(f"E011B summary status: {summary['status']}")
    for name, passed in summary["comparability_checks"].items():
        print(f"  {name}: {'ok' if passed else 'FAILED'}")
    memory = summary["memory"]
    print(
        f"Requests that fit in the KV cache: BF16 "
        f"{e011._num(memory['bf16']['max_concurrent_requests'])}, AWQ "
        f"{e011._num(memory['awq_int4']['max_concurrent_requests'])}"
    )
    print(f"{'Users':>5} | {'BF16 tok/s':>10} | {'AWQ tok/s':>9} | {'Change':>7}")
    for pair in summary["points"]:
        change = pair["changes_percent"]["output_token_throughput"]
        print(
            f"{pair['concurrency']:>5} | "
            f"{pair['bf16']['output_token_throughput']:>10.0f} | "
            f"{pair['awq_int4']['output_token_throughput']:>9.0f} | "
            f"{'n/a' if change is None else f'{change:+.1f}%':>7}"
        )
    for name, item in summary["highlights"].items():
        print(
            f"{name}: peak {item['peak_output_token_throughput']:.0f} output tok/s at "
            f"{item['peak_throughput_concurrency']} users, max running "
            f"{e011._num(item['max_observed_running'])}, preemptions "
            f"{item['total_preemptions']:.0f}"
        )


def create_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="E011B — BF16 versus 4-bit AWQ under a generation-heavy load",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--config", help="Run one isolated E011B condition")
    mode.add_argument(
        "--summarize",
        nargs=2,
        metavar="RUN_DIR",
        help="Combine one bf16 and one awq_int4 condition",
    )
    parser.add_argument(
        "--pilot",
        action="store_true",
        help=f"The first {PILOT_LEVELS} levels, one round each, 256 output tokens",
    )
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--output-dir", default=None)
    return parser


async def main_async(args: argparse.Namespace) -> int:
    if args.summarize:
        try:
            out, summary = summarize_e011b_runs(
                args.summarize, output_root=Path(args.output_dir or "runs")
            )
        except (OSError, ValueError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        print_summary(summary)
        print(f"Artifacts: {out}")
        return 0 if summary["status"] == "SUCCESS" else 2

    try:
        config = load_e011b_config(args.config)
        if args.base_url:
            config = replace(config, base_url=args.base_url)
        if args.pilot:
            config = pilot_config(config)
        condition_dir, condition = await execute_e011b_condition(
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
