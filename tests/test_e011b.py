"""Offline end-to-end tests for E011B using E011's fake KV-limited vLLM."""

from __future__ import annotations

import asyncio
import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import httpx
import pytest
import yaml

from tests.test_e011 import ChatWordTokenizer, FakeQuantVLLM


def _load_runner() -> ModuleType:
    path = Path("experiments/E011B-awq-decode-capacity/run_e011b.py")
    spec = importlib.util.spec_from_file_location("run_e011b", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["run_e011b"] = module
    spec.loader.exec_module(module)
    return module


def _small_config(root: Path, condition: str, **changes: Any) -> Path:
    """16-token prompts, 48-token outputs: 4 KV blocks per request."""
    data = yaml.safe_load(
        Path(f"configs/e011b_{condition}.yaml").read_text(encoding="utf-8")
    )
    data["server"]["max_num_batched_tokens"] = 32
    data["load"].update(
        prompt_tokens=16,
        max_output_tokens=48,
        concurrency=[2, 4, 8],
        rounds=1,
        min_requests=2,
        warmup_requests=1,
        poll_interval_seconds=0.02,
    )
    for key, value in changes.items():
        data[key] = value
    path = root / f"e011b_{condition}.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def _server(condition: str, **overrides: Any) -> FakeQuantVLLM:
    # BF16 fits three 4-block requests at once; AWQ fits twelve.
    settings: dict[str, Any] = {
        "bf16": dict(model="Qwen/Qwen2.5-7B-Instruct", quantization=None, kv_blocks=12),
        "awq_int4": dict(
            model="Qwen/Qwen2.5-7B-Instruct-AWQ", quantization="auto_awq", kv_blocks=48
        ),
    }[condition]
    settings.update(max_num_seqs=256, step_seconds=0.004)
    settings.update(overrides)
    return FakeQuantVLLM(respond=lambda prompt: ("", "stop"), **settings)


def _run(
    runner: ModuleType, config_path: Path, server: FakeQuantVLLM, root: Path
) -> tuple[Path, dict[str, Any]]:
    async def run() -> tuple[Path, dict[str, Any]]:
        transport = httpx.MockTransport(server.handle)
        async with httpx.AsyncClient(transport=transport) as client:
            return await runner.execute_e011b_condition(
                runner.load_e011b_config(config_path),
                output_root=root / "runs",
                tokenizer=ChatWordTokenizer(),
                client=client,
            )

    return asyncio.run(run())


def test_e011b_configs_differ_only_in_weights() -> None:
    bf16 = yaml.safe_load(Path("configs/e011b_bf16.yaml").read_text(encoding="utf-8"))
    awq = yaml.safe_load(
        Path("configs/e011b_awq_int4.yaml").read_text(encoding="utf-8")
    )
    for key in ("condition", "model", "expected_quantization"):
        bf16.pop(key)
        awq.pop(key)
    assert bf16 == awq
    # Same server as E011 apart from the request-count limit.
    e011 = yaml.safe_load(Path("configs/e011_bf16.yaml").read_text(encoding="utf-8"))
    assert {**e011["server"], "max_num_seqs": 256} == bf16["server"]
    runner = _load_runner()
    config = runner.load_e011b_config("configs/e011b_bf16.yaml")
    assert config.request_tokens == 1024
    assert [config.requests(users) for users in config.concurrency] == [
        32,
        64,
        128,
        256,
        384,
    ]


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"experiment_id": "E011"}, "experiment_id E011B"),
        ({"expected_quantization": ["auto_awq"]}, "bf16 must expect"),
        ({"surprise": 1}, "unknown keys"),
    ],
)
def test_e011b_config_guards(tmp_path: Path, change: dict, message: str) -> None:
    runner = _load_runner()
    with pytest.raises(ValueError, match=message):
        runner.load_e011b_config(_small_config(tmp_path, "bf16", **change))


def test_e011b_rejects_bad_plans(tmp_path: Path) -> None:
    runner = _load_runner()
    path = _small_config(tmp_path, "bf16")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    for load, message in (
        ({"concurrency": [8, 4]}, "strictly increasing"),
        ({"concurrency": [2, 512]}, "max_num_seqs"),
        ({"max_output_tokens": 8}, "longer than prompts"),
    ):
        changed = {**data, "load": {**data["load"], **load}}
        path.write_text(yaml.safe_dump(changed), encoding="utf-8")
        with pytest.raises(ValueError, match=message):
            runner.load_e011b_config(path)


def test_e011b_measures_and_compares_conditions(tmp_path: Path) -> None:
    runner = _load_runner()
    results = {
        condition: _run(
            runner, _small_config(tmp_path, condition), _server(condition), tmp_path
        )
        for condition in ("bf16", "awq_int4")
    }
    for _, condition in results.values():
        assert condition["success"] is True
        assert condition["mechanism_valid"] is True, condition["mechanism_checks"]
        assert [p["concurrency"] for p in condition["points"]] == [2, 4, 8]
    bf16, awq = results["bf16"][1], results["awq_int4"][1]
    assert bf16["memory"]["max_concurrent_requests"] == 3
    assert awq["memory"]["max_concurrent_requests"] == 12
    # At 8 users the BF16 cache holds only three requests; AWQ runs all eight.
    assert bf16["points"][-1]["gauges"]["peak"]["running"] <= 3
    assert awq["points"][-1]["gauges"]["peak"]["running"] == 8

    out, summary = runner.summarize_e011b_runs(
        [results["awq_int4"][0], results["bf16"][0]], output_root=tmp_path / "runs"
    )
    assert summary["status"] == "SUCCESS", summary["comparability_checks"]
    top = summary["points"][-1]
    assert top["changes_percent"]["output_token_throughput"] > 50
    assert summary["highlights"]["bf16"]["max_observed_running"] <= 3
    assert summary["workload"] == {"prompt_tokens": 16, "output_tokens": 48}
    assert [path.name for path in (out / "plots").iterdir()] == [
        "decode_capacity_vs_concurrency.png"
    ]


def test_e011b_refuses_wrong_weights_and_limits(tmp_path: Path) -> None:
    runner = _load_runner()
    with pytest.raises(ValueError, match="quantization does not match"):
        _run(
            runner,
            _small_config(tmp_path, "awq_int4"),
            _server("awq_int4", quantization=None),
            tmp_path,
        )
    with pytest.raises(ValueError, match="max_num_seqs"):
        _run(
            runner,
            _small_config(tmp_path, "bf16"),
            _server("bf16", max_num_seqs=64),
            tmp_path,
        )


def test_e011b_flags_a_pinned_kv_cache(tmp_path: Path) -> None:
    runner = _load_runner()
    _, condition = _run(
        runner,
        _small_config(tmp_path, "bf16"),
        _server("bf16", pinned_blocks=12),
        tmp_path,
    )
    assert condition["mechanism_checks"]["kv_cache_not_pinned"] is False
    assert condition["mechanism_valid"] is False


def test_e011b_pilot_is_small() -> None:
    runner = _load_runner()
    pilot = runner.pilot_config(runner.load_e011b_config("configs/e011b_awq_int4.yaml"))
    assert pilot.concurrency == (16, 32)
    assert pilot.output_tokens == 256
    assert [pilot.requests(users) for users in pilot.concurrency] == [16, 32]
