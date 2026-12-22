"""Offline end-to-end tests for E011 using a fake vLLM engine with a KV budget."""

from __future__ import annotations

import asyncio
import collections
import importlib.util
import json
import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any, AsyncGenerator, Callable

import httpx
import pytest
import yaml

from inference_os.workloads.gsm8k import file_sha256


class ChatWordTokenizer:
    """One token per whitespace-separated word, with a tiny chat template."""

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

    def apply_chat_template(self, messages: list[dict[str, str]]) -> str:
        turns = " ".join(
            f"<{m['role']}> {m['content']} </{m['role']}>" for m in messages
        )
        return f"{turns} <assistant>"


async def _wait(seconds: float) -> None:
    """Sleep at least ``seconds``; Windows skips very short asyncio sleeps."""
    deadline = time.perf_counter() + seconds
    while (remaining := deadline - time.perf_counter()) > 0:
        await asyncio.sleep(remaining)


@dataclass
class _Job:
    prompt_tokens: int
    output_left: int
    blocks: int
    prefill_left: int = field(init=False)
    tokens: asyncio.Queue = field(default_factory=asyncio.Queue)

    def __post_init__(self) -> None:
        self.prefill_left = self.prompt_tokens


class FakeQuantVLLM:
    """Continuous batching limited by KV blocks, like vLLM's scheduler.

    A request is admitted only when the KV cache has room for its whole prompt
    and output; otherwise it waits. Each step decodes one token per running
    request and spends the rest of the token budget on prefill.
    """

    BLOCK = 16

    def __init__(
        self,
        *,
        model: str,
        quantization: str | None,
        kv_blocks: int,
        responses: dict[str, tuple[str, str]] | None = None,
        respond: Callable[[str], tuple[str, str]] | None = None,
        count_tokens: Callable[[str], int] = lambda text: len(text.split()),
        budget: int = 32,
        max_num_seqs: int = 64,
        step_seconds: float = 0.01,
        seconds_per_token: float = 0.0001,
        pinned_blocks: int | None = None,
        dtype: str = "torch.bfloat16",
    ) -> None:
        self.model = model
        self.quantization = quantization
        self.kv_blocks = kv_blocks
        self.responses = responses or {}
        self.respond = respond
        self.count_tokens = count_tokens
        self.budget = budget
        self.max_num_seqs = max_num_seqs
        self.step_seconds = step_seconds
        self.seconds_per_token = seconds_per_token
        self.pinned_blocks = pinned_blocks
        self.dtype = dtype
        self.waiting: collections.deque[_Job] = collections.deque()
        self.running: list[_Job] = []
        self.used_blocks = 0
        self.peak_running = 0
        self.stream_payloads: list[dict[str, Any]] = []
        self._engine: asyncio.Task[None] | None = None

    def _admit(self) -> None:
        while (
            self.waiting
            and len(self.running) < self.max_num_seqs
            and self.used_blocks + self.waiting[0].blocks <= self.kv_blocks
        ):
            job = self.waiting.popleft()
            self.used_blocks += job.blocks
            self.running.append(job)
        self.peak_running = max(self.peak_running, len(self.running))

    async def _run_engine(self) -> None:
        while self.waiting or self.running:
            self._admit()
            decoding = [job for job in self.running if job.prefill_left == 0]
            scheduled = len(decoding)
            finished_prefill = []
            for job in self.running:
                if job.prefill_left == 0:
                    continue
                step = min(job.prefill_left, max(0, self.budget - scheduled))
                job.prefill_left -= step
                scheduled += step
                if job.prefill_left == 0:
                    finished_prefill.append(job)
            await _wait(self.step_seconds + scheduled * self.seconds_per_token)
            for job in [*decoding, *finished_prefill]:
                job.output_left -= 1
                job.tokens.put_nowait("word ")
                if job.output_left == 0:
                    job.tokens.put_nowait(None)
                    self.running.remove(job)
                    self.used_blocks -= job.blocks

    async def _stream(self, job: _Job) -> AsyncGenerator[bytes, None]:
        while (token := await job.tokens.get()) is not None:
            yield f"data: {json.dumps({'choices': [{'text': token}]})}\n\n".encode()
        yield b"data: [DONE]\n\n"

    def _metrics(self) -> str:
        blocks = self.pinned_blocks or self.kv_blocks
        labels = (
            f'block_size="{self.BLOCK}",enable_prefix_caching="False",'
            f'gpu_memory_utilization="0.9",num_gpu_blocks="{blocks}",'
            f'num_gpu_blocks_override="{self.pinned_blocks}",'
            f'kv_cache_size_tokens="{blocks * self.BLOCK}"'
        )
        model = f'model_name="{self.model}",engine="0"'
        return "\n".join(
            [
                f"vllm:cache_config_info{{{labels}}} 1",
                "vllm:num_preemptions_total 0",
                f"vllm:num_requests_running{{{model}}} {len(self.running)}",
                f"vllm:num_requests_waiting{{{model}}} {len(self.waiting)}",
                f"vllm:kv_cache_usage_perc{{{model}}} "
                f"{self.used_blocks / self.kv_blocks}",
            ]
        )

    def _server_info(self) -> dict[str, Any]:
        return {
            "vllm_config": {
                "scheduler_config": {
                    "enable_chunked_prefill": True,
                    "max_num_batched_tokens": self.budget,
                    "max_num_seqs": self.max_num_seqs,
                },
                "model_config": {
                    "model": self.model,
                    "quantization": self.quantization,
                    "dtype": self.dtype,
                    "max_model_len": 8192,
                    "generation_config": "vllm",
                },
            }
        }

    def _answer(self, prompt: str) -> tuple[str, str]:
        if self.respond is not None:
            return self.respond(prompt)
        for question, response in self.responses.items():
            if question in prompt:
                return response
        raise AssertionError("fake vLLM received an unknown question")

    async def handle(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/metrics":
            return httpx.Response(200, text=self._metrics())
        if request.url.path == "/server_info":
            return httpx.Response(200, json=self._server_info())
        body = json.loads(request.content)
        if body["model"] != self.model:
            return httpx.Response(404, json={"error": "model not served"})
        prompt_tokens = self.count_tokens(body["prompt"])
        if not body["stream"]:
            text, finish = self._answer(body["prompt"])
            return httpx.Response(
                200,
                json={
                    "choices": [{"text": text, "finish_reason": finish}],
                    "usage": {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": len(text.split()),
                    },
                },
            )
        self.stream_payloads.append(body)
        output = int(body["max_tokens"])
        blocks = math.ceil((prompt_tokens + output) / self.BLOCK)
        job = _Job(prompt_tokens, output, blocks)
        self.waiting.append(job)
        if self._engine is None or self._engine.done():
            self._engine = asyncio.create_task(self._run_engine())
        return httpx.Response(200, content=self._stream(job))


QUESTIONS = [
    ("Tom has 3 apples and buys 4 more. How many apples?", "7"),
    ("A box holds 12 eggs. How many eggs are in 3 boxes?", "36"),
    ("Sara reads 10 pages a day. How many pages in 5 days?", "50"),
    ("A bus has 40 seats and 15 are empty. How many are taken?", "25"),
    ("Pens cost 2 dollars each. What do 9 pens cost?", "18"),
    ("A rope is 1,500 cm long. How many cm is half of it?", "750"),
]
# BF16 misses question 5. AWQ misses questions 2 (cut off) and 4.
WRONG = {"bf16": {5: "wrong"}, "awq_int4": {2: "truncated", 4: "wrong"}}


def _responses(condition: str) -> dict[str, tuple[str, str]]:
    responses = {}
    for index, (question, gold) in enumerate(QUESTIONS):
        kind = WRONG[condition].get(index)
        if kind == "truncated":
            responses[question] = ("Let me work it out step by step", "length")
        elif kind == "wrong":
            responses[question] = (f"So it is \\boxed{{{int(gold) + 1}}}.", "stop")
        else:
            responses[question] = (f"So the total is \\boxed{{{gold}}}.", "stop")
    return responses


def _load_runner() -> ModuleType:
    path = Path("experiments/E011-awq-quantization/run_e011.py")
    spec = importlib.util.spec_from_file_location("run_e011", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # Dataclasses look up their defining module while the class is created.
    sys.modules["run_e011"] = module
    spec.loader.exec_module(module)
    return module


def _write_dataset(root: Path) -> Path:
    path = root / "gsm8k.jsonl"
    path.write_text(
        "".join(
            json.dumps({"question": q, "answer": f"Work.\n#### {gold}"}) + "\n"
            for q, gold in QUESTIONS
        ),
        encoding="utf-8",
    )
    return path


def _small_config(root: Path, condition: str, **changes: Any) -> Path:
    """Shrink the canonical config: 64-token prompts and three load levels."""
    data = yaml.safe_load(
        Path(f"configs/e011_{condition}.yaml").read_text(encoding="utf-8")
    )
    dataset = _write_dataset(root)
    data["server"]["max_num_batched_tokens"] = 32
    data["speed"].update(
        warmup_requests=1,
        num_requests=2,
        decode={"prompt_tokens": 8, "max_output_tokens": 6},
        prefill={"prompt_tokens": 64, "max_output_tokens": 2},
    )
    data["capacity"].update(
        prompt_tokens=64,
        max_output_tokens=8,
        concurrency=[1, 4, 8],
        rounds=1,
        min_requests=2,
        warmup_requests=1,
        poll_interval_seconds=0.02,
    )
    data["quality"].update(
        dataset_path=str(dataset), dataset_sha256=file_sha256(dataset)
    )
    for key, value in changes.items():
        data[key] = value
    path = root / f"e011_{condition}.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def _server(condition: str, **overrides: Any) -> FakeQuantVLLM:
    # Each capacity request needs 5 blocks (64 + 8 tokens), so BF16 fits two at
    # once and AWQ fits eight.
    settings: dict[str, Any] = {
        "bf16": dict(model="Qwen/Qwen2.5-7B-Instruct", quantization=None, kv_blocks=10),
        "awq_int4": dict(
            model="Qwen/Qwen2.5-7B-Instruct-AWQ", quantization="auto_awq", kv_blocks=40
        ),
    }[condition]
    settings.update(overrides)
    return FakeQuantVLLM(responses=_responses(condition), **settings)


def _run(
    runner: ModuleType, config_path: Path, server: FakeQuantVLLM, root: Path
) -> tuple[Path, dict[str, Any]]:
    async def run() -> tuple[Path, dict[str, Any]]:
        transport = httpx.MockTransport(server.handle)
        async with httpx.AsyncClient(transport=transport) as client:
            return await runner.execute_e011_condition(
                runner.load_e011_config(config_path),
                output_root=root / "runs",
                tokenizer=ChatWordTokenizer(),
                client=client,
            )

    return asyncio.run(run())


def test_e011_configs_differ_only_in_weights() -> None:
    runner = _load_runner()
    bf16 = runner.load_e011_config("configs/e011_bf16.yaml")
    awq = runner.load_e011_config("configs/e011_awq_int4.yaml")
    differing = {
        key for key, value in vars_of(bf16).items() if vars_of(awq)[key] != value
    }
    assert differing == {"condition", "model", "expected_quantization"}
    assert awq.expected_quantization == ("auto_awq", "awq_marlin", "awq")
    assert bf16.capacity_concurrency == (1, 8, 16, 24, 32, 48, 64)
    assert bf16.instruction.endswith("within \\boxed{}.")
    # The committed dataset is the one the configs name.
    assert file_sha256(bf16.dataset_path) == bf16.dataset_sha256
    pilot = runner.pilot_config(bf16)
    assert pilot.capacity_concurrency == (1, 8) and pilot.quality_limit == 32


def vars_of(config: Any) -> dict[str, Any]:
    return {name: getattr(config, name) for name in config.__slots__}


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"expected_quantization": ["awq"]}, "bf16 must expect no quantization"),
        ({"surprise": 1}, "unknown keys"),
        ({"experiment_id": "E010"}, "experiment_id E011"),
    ],
)
def test_e011_config_guards(tmp_path: Path, change: dict, message: str) -> None:
    runner = _load_runner()
    with pytest.raises(ValueError, match=message):
        runner.load_e011_config(_small_config(tmp_path, "bf16", **change))


def test_e011_rejects_bad_capacity_plans(tmp_path: Path) -> None:
    runner = _load_runner()
    path = _small_config(tmp_path, "bf16")
    data = yaml.safe_load(path.read_text())
    for plan, message in (([4, 1], "strictly increasing"), ([1, 128], "max_num_seqs")):
        data["capacity"]["concurrency"] = plan
        path.write_text(yaml.safe_dump(data))
        with pytest.raises(ValueError, match=message):
            runner.load_e011_config(path)


def test_e011_rejects_wrong_weights_and_changed_dataset(tmp_path: Path) -> None:
    runner = _load_runner()
    config = _small_config(tmp_path, "awq_int4")
    # AWQ config against a server that loaded AWQ weights without quantization.
    unquantized = _server("awq_int4", quantization=None)
    with pytest.raises(ValueError, match="quantization"):
        _run(runner, config, unquantized, tmp_path)
    with pytest.raises(ValueError, match="activation dtype"):
        _run(runner, config, _server("awq_int4", dtype="torch.float16"), tmp_path)
    assert not (tmp_path / "runs").exists()

    (tmp_path / "gsm8k.jsonl").write_text("{}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="sha256"):
        asyncio.run(
            runner.execute_e011_condition(
                runner.load_e011_config(config), output_root=tmp_path / "runs"
            )
        )


def test_e011_measures_and_compares_conditions(tmp_path: Path) -> None:
    runner = _load_runner()
    servers = {name: _server(name) for name in ("bf16", "awq_int4")}
    results = {
        name: _run(runner, _small_config(tmp_path, name), server, tmp_path)
        for name, server in servers.items()
    }
    for name, (_, condition) in results.items():
        assert condition["success"] is True, name
        assert condition["mechanism_valid"] is True, condition["mechanism_checks"]
        assert [p["concurrency"] for p in condition["capacity"]] == [1, 4, 8]
        assert [p["num_requests"] for p in condition["capacity"]] == [2, 4, 8]
    # Every timed request asked the server to ignore end-of-sequence.
    assert all(p["ignore_eos"] is True for p in servers["bf16"].stream_payloads)

    bf16, awq = results["bf16"][1], results["awq_int4"][1]
    assert bf16["memory"]["kv_cache_tokens"] == 160
    assert awq["memory"]["kv_cache_tokens"] == 640
    assert bf16["memory"]["max_concurrent_capacity_requests"] == 2
    # The KV budget caps how many requests run at once, and the poller sees it.
    assert bf16["capacity"][-1]["gauges"]["peak"]["running"] == 2
    assert bf16["capacity"][-1]["gauges"]["peak"]["waiting"] > 0
    assert awq["capacity"][-1]["gauges"]["peak"]["running"] > 2
    assert bf16["quality"]["accuracy"]["correct"] == 5
    assert awq["quality"]["truncated"] == 1 and awq["quality"]["unanswered"] == 1

    run_dir = Path(bf16["capacity"][0]["run_dir"])
    assert (run_dir / "cache_metrics_after.prom").is_file()
    assert "e011" in json.loads((run_dir / "summary.json").read_text())
    rows = (results["bf16"][0] / "quality" / "gsm8k_results.jsonl").read_text()
    assert json.loads(rows.splitlines()[5])["prediction"] == "751"

    out, summary = runner.summarize_e011_runs(
        [results["awq_int4"][0], results["bf16"][0]], output_root=tmp_path
    )
    assert summary["status"] == "SUCCESS", summary["comparability_checks"]
    assert summary["memory"]["kv_cache_tokens_ratio"] == 4.0
    paired = summary["quality"]["paired"]
    assert (paired["both_correct"], paired["baseline_only"]) == (3, 2)
    assert (paired["candidate_only"], paired["both_wrong"]) == (1, 0)
    assert summary["capacity_highlights"]["bf16"]["max_observed_running"] == 2
    assert {path.name for path in (out / "plots").iterdir()} == {
        "kv_cache_capacity.png",
        "single_request_speed.png",
        "capacity_vs_concurrency.png",
        "gsm8k_accuracy.png",
    }

    # A different scheduler would confound the comparison.
    artifact = results["awq_int4"][0] / "e011_condition.json"
    edited = json.loads(artifact.read_text())
    edited["server_scheduler_config"]["max_num_batched_tokens"] = 4096
    artifact.write_text(json.dumps(edited), encoding="utf-8")
    _, unfair = runner.summarize_e011_runs(
        [results["bf16"][0], results["awq_int4"][0]], output_root=tmp_path
    )
    assert unfair["status"] == "INVALID"
    assert unfair["comparability_checks"]["same_scheduler"] is False

    edited["capacity"].pop()
    artifact.write_text(json.dumps(edited), encoding="utf-8")
    with pytest.raises(ValueError, match="same request plan"):
        runner.summarize_e011_runs(
            [results["bf16"][0], results["awq_int4"][0]], output_root=tmp_path
        )
    with pytest.raises(ValueError, match="exactly one bf16"):
        runner.summarize_e011_runs(
            [results["bf16"][0], results["bf16"][0]], output_root=tmp_path
        )


def test_e011_flags_a_pinned_kv_cache(tmp_path: Path) -> None:
    runner = _load_runner()
    server = _server("bf16", pinned_blocks=10)
    _, condition = _run(runner, _small_config(tmp_path, "bf16"), server, tmp_path)
    assert condition["mechanism_checks"]["kv_cache_not_pinned"] is False
    assert condition["mechanism_valid"] is False


def test_e011_renders_quality_prompts_before_any_stage(tmp_path: Path) -> None:
    """A broken chat template must fail before GPU time is spent on stages 1-2."""
    runner = _load_runner()
    server = _server("bf16")

    class NoTemplate(ChatWordTokenizer):
        def apply_chat_template(self, messages: list[dict[str, str]]) -> str:
            raise ImportError("apply_chat_template requires jinja2")

    async def run() -> None:
        transport = httpx.MockTransport(server.handle)
        async with httpx.AsyncClient(transport=transport) as client:
            await runner.execute_e011_condition(
                runner.load_e011_config(_small_config(tmp_path, "bf16")),
                output_root=tmp_path / "runs",
                tokenizer=NoTemplate(),
                client=client,
            )

    with pytest.raises(ImportError, match="jinja2"):
        asyncio.run(run())
    assert not (tmp_path / "runs").exists()
    assert server.stream_payloads == []
