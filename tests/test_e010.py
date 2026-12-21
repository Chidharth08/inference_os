"""Offline end-to-end tests for E010 using a step-by-step fake vLLM engine."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import ModuleType
from typing import Any, AsyncGenerator

import httpx
import pytest

from inference_os.config import OpenLoopSweepConfig
from inference_os.workloads.spec import TokenLengthDistribution


class WordTokenizer:
    def __init__(self) -> None:
        self._vocab: dict[str, int] = {}
        self._words: dict[int, str] = {}

    def encode(self, text: str) -> list[int]:
        result = []
        for word in text.split():
            token_id = self._vocab.setdefault(word, len(self._vocab) + 1)
            self._words[token_id] = word
            result.append(token_id)
        return result

    def decode(self, token_ids: list[int]) -> str:
        return " ".join(self._words[item] for item in token_ids)

    def count_tokens(self, text: str) -> int:
        return len(self.encode(text))


@dataclass
class _Job:
    prefill_left: int
    output_left: int
    tokens: asyncio.Queue = field(default_factory=asyncio.Queue)
    last_token_at: float | None = None


async def _wait(seconds: float) -> None:
    """Sleep for at least ``seconds``.

    On Windows a busy event loop skips asyncio.sleep calls shorter than its 15.6 ms
    clock tick, which would make fake engine steps take no time at all.
    """
    deadline = time.perf_counter() + seconds
    while (remaining := deadline - time.perf_counter()) > 0:
        await asyncio.sleep(remaining)


class FakeVLLM:
    """Minimal continuous-batching engine: each step costs time per token.

    Decodes take one token each. Prefill then uses the rest of the token budget
    when chunked, or runs whole prompts in a single step when not.
    """

    EDGES = (0.025, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1.0)

    def __init__(
        self,
        *,
        chunked: bool,
        budget: int,
        seconds_per_token: float,
        step_seconds: float,
        kv_blocks: int = 2800,
    ) -> None:
        self.chunked = chunked
        self.budget = budget
        self.seconds_per_token = seconds_per_token
        self.step_seconds = step_seconds
        self.kv_blocks = kv_blocks
        self.jobs: list[_Job] = []
        self.gaps: list[float] = []
        self._engine: asyncio.Task[None] | None = None

    async def _run_engine(self) -> None:
        while self.jobs:
            decoding = [job for job in self.jobs if job.prefill_left == 0]
            scheduled = len(decoding)
            finished_prefill = []
            for job in self.jobs:
                if job.prefill_left == 0:
                    continue
                room = max(0, self.budget - scheduled)
                step = min(job.prefill_left, room) if self.chunked else job.prefill_left
                job.prefill_left -= step
                scheduled += step
                if job.prefill_left == 0:
                    finished_prefill.append(job)
            await _wait(self.step_seconds + scheduled * self.seconds_per_token)
            now = time.perf_counter()
            for job in [*decoding, *finished_prefill]:
                if job.last_token_at is not None:
                    self.gaps.append(now - job.last_token_at)
                job.last_token_at = now
                job.output_left -= 1
                job.tokens.put_nowait("word ")
                if job.output_left == 0:
                    job.tokens.put_nowait(None)
                    self.jobs.remove(job)

    async def _completion(self, job: _Job) -> AsyncGenerator[bytes, None]:
        while (token := await job.tokens.get()) is not None:
            yield f"data: {json.dumps({'choices': [{'text': token}]})}\n\n".encode()
        yield b"data: [DONE]\n\n"

    def _metrics(self) -> str:
        name = "vllm:inter_token_latency_seconds_bucket"
        lines = [
            'vllm:cache_config_info{block_size="16",enable_prefix_caching="False",'
            f'num_gpu_blocks="{self.kv_blocks}"}} 1',
            "vllm:num_preemptions_total 0",
        ]
        for edge in self.EDGES:
            count = sum(gap <= edge for gap in self.gaps)
            lines.append(f'{name}{{le="{edge}"}} {count}')
        lines.append(f'{name}{{le="+Inf"}} {len(self.gaps)}')
        return "\n".join(lines) + "\n"

    async def handle(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/metrics":
            return httpx.Response(200, text=self._metrics())
        if request.url.path == "/server_info":
            scheduler = {
                "enable_chunked_prefill": self.chunked,
                "max_num_batched_tokens": self.budget,
                "max_num_seqs": 64,
            }
            return httpx.Response(
                200, json={"vllm_config": {"scheduler_config": scheduler}}
            )
        body = json.loads(request.content)
        job = _Job(len(body["prompt"].split()), int(body["max_tokens"]))
        self.jobs.append(job)
        if self._engine is None or self._engine.done():
            self._engine = asyncio.create_task(self._run_engine())
        return httpx.Response(200, content=self._completion(job))


def _load_runner() -> ModuleType:
    path = Path("experiments/E010-chunked-prefill/run_e010.py")
    spec = importlib.util.spec_from_file_location("run_e010", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _small_sweep(runner: ModuleType, mode: str) -> OpenLoopSweepConfig:
    """Shrink the canonical config: 800-token prompts cost 800 ms to prefill."""
    sweep = runner.load_e010_config(f"configs/e010_chunked_{mode}.yaml")
    base = sweep.base_config
    assert base.workload is not None
    even = (1.0,) * 4
    return replace(
        sweep,
        request_rates=(8.0,),
        requests_per_rate=8,
        base_config=replace(
            base,
            warmup_requests=1,
            chunked_prefill=40 if mode == "on" else None,
            workload=replace(
                base.workload,
                input_tokens=TokenLengthDistribution((8, 8, 8, 800), even),
                max_output_tokens=TokenLengthDistribution((20, 20, 20, 4), even),
            ),
        ),
    )


def _run_condition(
    runner: ModuleType, mode: str, root: Path, *, server_chunked: bool | None = None
) -> tuple[Path, dict[str, Any]]:
    chunked = (mode == "on") if server_chunked is None else server_chunked
    server = FakeVLLM(
        chunked=chunked,
        budget=40 if chunked else 32768,
        seconds_per_token=0.001,
        step_seconds=0.005,
    )

    async def run() -> tuple[Path, dict[str, Any]]:
        transport = httpx.MockTransport(server.handle)
        async with httpx.AsyncClient(transport=transport) as client:
            return await runner.execute_e010_condition(
                _small_sweep(runner, mode),
                output_root=root,
                tokenizer=WordTokenizer(),
                client=client,
            )

    return asyncio.run(run())


def test_e010_configs_differ_only_in_chunked_prefill() -> None:
    runner = _load_runner()
    off = runner.load_e010_config("configs/e010_chunked_off.yaml").to_dict()
    on = runner.load_e010_config("configs/e010_chunked_on.yaml").to_dict()
    differing = {key for key in off if off[key] != on[key]}
    assert differing == {"enable_chunked_prefill", "chunked_prefill"}
    assert on["chunked_prefill"] == 512
    assert off["record_chunk_times"] is True


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"enable_prefix_caching": True}, "prefix caching"),
        ({"record_chunk_times": False}, "record_chunk_times"),
        ({"chunked_prefill": None}, "token budget"),
    ],
)
def test_e010_config_guards(tmp_path: Path, change: dict, message: str) -> None:
    runner = _load_runner()
    data = runner.load_e010_config("configs/e010_chunked_on.yaml").to_dict()
    path = tmp_path / "config.json"
    path.write_text(json.dumps({**data, **change}), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        runner.load_e010_config(path)


def test_e010_rejects_server_in_the_wrong_mode(tmp_path: Path) -> None:
    runner = _load_runner()
    with pytest.raises(ValueError, match="chunked-prefill state"):
        _run_condition(runner, "on", tmp_path, server_chunked=False)
    assert list(tmp_path.iterdir()) == []


def test_e010_measures_stalls_and_compares_conditions(tmp_path: Path) -> None:
    runner = _load_runner()
    off_dir, off = _run_condition(runner, "off", tmp_path)
    on_dir, on = _run_condition(runner, "on", tmp_path)
    for condition in (off, on):
        assert condition["success"] is True
        assert condition["mechanism_valid"] is True
        assert condition["points"][0]["classes"]["short"]["request_count"] == 6
        assert condition["points"][0]["classes"]["long"]["request_count"] == 2

    # Unchunked: an 800 ms prefill freezes responses that are already streaming.
    off_point, on_point = off["points"][0], on["points"][0]
    assert off_point["classes"]["short"]["itl"]["worst_gap_stats"]["max"] > 0.7
    assert off_point["itl"]["stall_count"] >= 1
    assert off_point["server_stall_count"] >= 1
    # Chunked: the same prefill work is split into steps of at most 40 tokens.
    assert on_point["itl"]["stall_count"] == 0
    assert on_point["server_stall_count"] == 0

    run_dir = Path(off_point["run_dir"])
    assert (run_dir / "cache_metrics_after.prom").is_file()
    first = json.loads((run_dir / "requests.jsonl").read_text().splitlines()[1])
    assert len(first["chunk_times_ns"]) == first["output_tokens"]
    assert "e010" in json.loads((run_dir / "summary.json").read_text())

    out, summary = runner.summarize_e010_runs([on_dir, off_dir], output_root=tmp_path)
    assert summary["status"] == "SUCCESS"
    assert summary["rates"][0]["changes_percent"]["short_worst_gap_p95"] < 0
    assert {path.name for path in (out / "plots").iterdir()} == {
        "worst_token_gap_vs_offered_rate.png",
        "token_gap_distribution.png",
        "ttft_by_prompt_class.png",
        "throughput_and_goodput_vs_offered_rate.png",
    }

    # A different KV-cache size would confound the comparison.
    artifact = on_dir / "e010_condition.json"
    edited = json.loads(artifact.read_text())
    edited["server_cache_config"]["labels"]["num_gpu_blocks"] = "3100"
    artifact.write_text(json.dumps(edited), encoding="utf-8")
    _, unfair = runner.summarize_e010_runs([off_dir, on_dir], output_root=tmp_path)
    assert unfair["status"] == "INVALID"
    assert unfair["comparability_checks"]["same_kv_capacity"] is False

    edited["points"][0]["workload_plan"].pop()
    artifact.write_text(json.dumps(edited), encoding="utf-8")
    with pytest.raises(ValueError, match="same rates and request plan"):
        runner.summarize_e010_runs([off_dir, on_dir], output_root=tmp_path)
    with pytest.raises(ValueError, match="exactly one chunked_off"):
        runner.summarize_e010_runs([off_dir, off_dir], output_root=tmp_path)
