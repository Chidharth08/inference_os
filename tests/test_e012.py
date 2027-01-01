"""Offline end-to-end tests for E012 with a fake vLLM that speculates."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import re
import sys
from pathlib import Path
from types import ModuleType
from typing import Any, AsyncGenerator, Callable

import httpx
import pytest
import yaml

from inference_os.workloads.code_edit import generate_code_edit_tasks
from inference_os.workloads.gsm8k import file_sha256
from tests.test_e011 import QUESTIONS, ChatWordTokenizer, _wait

MODEL = "Qwen/Qwen2.5-7B-Instruct"
SPEC = {
    "method": "ngram",
    "num_speculative_tokens": 4,
    "prompt_lookup_max": 4,
    "prompt_lookup_min": 2,
}


def _pieces(text: str) -> list[str]:
    """Split text into 'tokens' that join back into exactly the same text."""
    return re.findall(r"\S+\s*|\s+", text)


class FakeSpecVLLM:
    """Streams real answers; with speculation on, it guesses from the prompt.

    A guess of up to k tokens is accepted for as long as the next tokens also
    appear in the prompt, like an n-gram lookup on copied text. Each step costs
    more when more requests are active and when each checks k extra tokens, so
    speculation pays less under load, as on a GPU.
    """

    def __init__(
        self,
        *,
        answers: dict[str, str],
        speculative: dict[str, Any] | None,
        async_scheduling: bool = False,
        v2_runner: Any = False,
        step_seconds: float = 0.004,
        seconds_per_token: float = 0.0001,
        count_tokens: Callable[[str], int] = lambda text: len(text.split()),
    ) -> None:
        self.answers = answers
        self.count_tokens = count_tokens
        self.speculative = speculative
        self.async_scheduling = async_scheduling
        self.v2_runner = v2_runner
        self.step_seconds = step_seconds
        self.seconds_per_token = seconds_per_token
        self.active = 0
        self.counters = {"drafts": 0, "draft": 0, "accepted": 0, "generated": 0}
        k = speculative["num_speculative_tokens"] if speculative else 0
        self.per_position = [0] * k
        self.payloads: list[dict[str, Any]] = []

    def _answer(self, prompt: str) -> str:
        for key, answer in self.answers.items():
            if key in prompt:
                return answer
        raise AssertionError("fake vLLM received an unknown prompt")

    async def _stream(
        self, prompt: str, body: dict[str, Any]
    ) -> AsyncGenerator[bytes, None]:
        pieces = _pieces(self._answer(prompt))[: int(body["max_tokens"])]
        k = self.speculative["num_speculative_tokens"] if self.speculative else 0
        self.active += 1
        try:
            position = 0
            while position < len(pieces):
                accepted = 0
                if k and position + 1 < len(pieces) and pieces[position] in prompt:
                    self.counters["drafts"] += 1
                    self.counters["draft"] += k
                    for guess in pieces[position + 1 : position + 1 + k]:
                        if guess not in prompt:
                            break
                        self.per_position[accepted] += 1
                        accepted += 1
                    self.counters["accepted"] += accepted
                await _wait(
                    self.step_seconds
                    + self.seconds_per_token * self.active * (1 + k) * (1 + k)
                )
                emitted = pieces[position : position + 1 + accepted]
                position += len(emitted)
                self.counters["generated"] += len(emitted)
                done = position >= len(pieces)
                choice = {
                    "text": "".join(emitted),
                    "finish_reason": "stop" if done else None,
                }
                yield f"data: {json.dumps({'choices': [choice]})}\n\n".encode()
        finally:
            self.active -= 1
        usage = {
            "prompt_tokens": self.count_tokens(prompt),
            "completion_tokens": len(pieces),
        }
        if body.get("stream_options", {}).get("include_usage"):
            yield f"data: {json.dumps({'choices': [], 'usage': usage})}\n\n".encode()
        yield b"data: [DONE]\n\n"

    def _metrics(self) -> str:
        labels = (
            'block_size="16",enable_prefix_caching="False",'
            'gpu_memory_utilization="0.9",num_gpu_blocks="6500",'
            'num_gpu_blocks_override="None"'
        )
        model = f'model_name="{MODEL}",engine="0"'
        lines = [
            f"vllm:cache_config_info{{{labels}}} 1",
            "vllm:num_preemptions_total 0",
            f"vllm:num_requests_running{{{model}}} {self.active}",
            f"vllm:num_requests_waiting{{{model}}} 0",
            f"vllm:kv_cache_usage_perc{{{model}}} 0.1",
            f"vllm:generation_tokens_total{{{model}}} {self.counters['generated']}",
        ]
        if self.speculative:
            lines += [
                f"vllm:spec_decode_num_drafts_total{{{model}}} "
                f"{self.counters['drafts']}",
                f"vllm:spec_decode_num_draft_tokens_total{{{model}}} "
                f"{self.counters['draft']}",
                f"vllm:spec_decode_num_accepted_tokens_total{{{model}}} "
                f"{self.counters['accepted']}",
            ] + [
                f"vllm:spec_decode_num_accepted_tokens_per_pos_total{{{model},"
                f'position="{index}"}} {value}'
                for index, value in enumerate(self.per_position)
            ]
        return "\n".join(lines)

    def _server_info(self) -> dict[str, Any]:
        speculative = None
        if self.speculative:
            # vLLM dumps the whole dataclass; the runner reads four fields.
            speculative = {**self.speculative, "model": "ngram", "enforce_eager": None}
        env = {"VLLM_SERVER_DEV_MODE": True}
        if self.v2_runner is not None:
            env["VLLM_USE_V2_MODEL_RUNNER"] = self.v2_runner
        return {
            "vllm_config": {
                "scheduler_config": {
                    "enable_chunked_prefill": True,
                    "max_num_batched_tokens": 2048,
                    "max_num_seqs": 64,
                    "async_scheduling": self.async_scheduling,
                },
                "model_config": {
                    "model": MODEL,
                    "quantization": None,
                    "dtype": "torch.bfloat16",
                    "max_model_len": 8192,
                    "generation_config": "vllm",
                },
                "speculative_config": speculative,
            },
            "vllm_env": env,
        }

    async def handle(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/metrics":
            return httpx.Response(200, text=self._metrics())
        if request.url.path == "/server_info":
            return httpx.Response(200, json=self._server_info())
        body = json.loads(request.content)
        self.payloads.append(body)
        return httpx.Response(200, content=self._stream(body["prompt"], body))


def _load_runner() -> ModuleType:
    path = Path("experiments/E012-speculative-decoding/run_e012.py")
    spec = importlib.util.spec_from_file_location("run_e012", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["run_e012"] = module
    spec.loader.exec_module(module)
    return module


def _small_config(root: Path, condition: str, **changes: Any) -> Path:
    """Three small levels and short modules over a six-question dataset."""
    data = yaml.safe_load(
        Path(f"configs/e012_{condition}.yaml").read_text(encoding="utf-8")
    )
    dataset = root / "gsm8k.jsonl"
    dataset.write_text(
        "".join(
            json.dumps({"question": q, "answer": f"Work.\n#### {gold}"}) + "\n"
            for q, gold in QUESTIONS
        ),
        encoding="utf-8",
    )
    data["workloads"]["code_edit"]["functions_per_file"] = 5
    data["workloads"]["gsm8k"].update(
        dataset_path=str(dataset), dataset_sha256=file_sha256(dataset)
    )
    data["load"].update(
        concurrency=[1, 2, 4],
        rounds=1,
        min_requests=2,
        warmup_requests=1,
        poll_interval_seconds=0.02,
    )
    for key, value in changes.items():
        data[key] = value
    path = root / f"e012_{condition}.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def _answers(seed: int = 42, count: int = 5) -> dict[str, str]:
    """The correct answer to every prompt the small config can send."""
    answers = {
        task.source: f"```python\n{task.expected}```"
        for task in generate_code_edit_tasks(count, seed=seed, functions_per_file=5)
    }
    for question, gold in QUESTIONS:
        answers[question] = (
            f"First we find the amount. Then we check the total. "
            f"The result is {gold}. So the answer is \\boxed{{{gold}}}."
        )
    return answers


def _server(condition: str, **overrides: Any) -> FakeSpecVLLM:
    settings: dict[str, Any] = {
        "answers": _answers(),
        "speculative": SPEC if condition == "ngram" else None,
    }
    settings.update(overrides)
    return FakeSpecVLLM(**settings)


def _run(
    runner: ModuleType, config_path: Path, server: FakeSpecVLLM, root: Path
) -> tuple[Path, dict[str, Any]]:
    async def run() -> tuple[Path, dict[str, Any]]:
        transport = httpx.MockTransport(server.handle)
        async with httpx.AsyncClient(transport=transport) as client:
            return await runner.execute_e012_condition(
                runner.load_e012_config(config_path),
                output_root=root / "runs",
                tokenizer=ChatWordTokenizer(),
                client=client,
            )

    return asyncio.run(run())


def test_e012_configs_differ_only_in_speculation() -> None:
    off = yaml.safe_load(Path("configs/e012_spec_off.yaml").read_text(encoding="utf-8"))
    on = yaml.safe_load(Path("configs/e012_ngram.yaml").read_text(encoding="utf-8"))
    assert off.pop("condition") == "spec_off" and on.pop("condition") == "ngram"
    assert off.pop("speculative") is None
    assert on.pop("speculative") == SPEC
    assert off == on
    runner = _load_runner()
    config = runner.load_e012_config("configs/e012_ngram.yaml")
    assert [config.requests(users) for users in config.concurrency] == [16, 16, 32, 128]
    assert config.pool_size == 130
    assert config.async_scheduling is False and config.v2_model_runner is False


@pytest.mark.parametrize(
    ("condition", "change", "message"),
    [
        ("ngram", {"experiment_id": "E011"}, "experiment_id E012"),
        ("ngram", {"speculative": None}, "spec_off must have"),
        ("spec_off", {"speculative": SPEC}, "spec_off must have"),
        ("ngram", {"speculative": {**SPEC, "method": "eagle"}}, "ngram method only"),
        (
            "ngram",
            {"speculative": {**SPEC, "prompt_lookup_min": 5}},
            "prompt_lookup_min",
        ),
        ("ngram", {"speculative": {**SPEC, "extra": 1}}, "unknown keys"),
        ("ngram", {"surprise": True}, "unknown keys"),
    ],
)
def test_e012_config_guards(
    tmp_path: Path, condition: str, change: dict, message: str
) -> None:
    runner = _load_runner()
    with pytest.raises(ValueError, match=message):
        runner.load_e012_config(_small_config(tmp_path, condition, **change))


def test_e012_refuses_async_scheduling_and_oversized_levels(tmp_path: Path) -> None:
    runner = _load_runner()
    data = yaml.safe_load(Path("configs/e012_ngram.yaml").read_text(encoding="utf-8"))
    data["server"]["async_scheduling"] = True
    path = tmp_path / "async.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(ValueError, match="async_scheduling: false"):
        runner.load_e012_config(path)
    data["server"]["async_scheduling"] = False
    data["load"]["concurrency"] = [1, 128]
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(ValueError, match="max_num_seqs"):
        runner.load_e012_config(path)


def test_e012_measures_and_compares_conditions(tmp_path: Path) -> None:
    runner = _load_runner()
    results = {}
    servers = {}
    for condition in ("spec_off", "ngram"):
        servers[condition] = _server(condition)
        results[condition] = _run(
            runner, _small_config(tmp_path, condition), servers[condition], tmp_path
        )

    off_dir, off = results["spec_off"]
    ngram_dir, ngram = results["ngram"]
    for condition in (off, ngram):
        assert condition["success"] is True
        assert condition["mechanism_valid"] is True, condition["mechanism_checks"]
        for item in condition["workloads"].values():
            assert [p["concurrency"] for p in item["points"]] == [1, 2, 4]
            # Every answer in the fake is correct, so scoring must agree.
            assert all(p["correct"] == p["num_requests"] for p in item["points"])
    assert ngram["server_speculative_config"] == SPEC
    assert off["server_speculative_config"] is None
    assert ngram["server_scheduler_config"]["async_scheduling"] is False
    assert ngram["v2_model_runner"] is False

    # Every request asked for the server's usage; chunks are not tokens.
    payloads = servers["ngram"].payloads
    assert all(body["stream_options"] == {"include_usage": True} for body in payloads)
    point = ngram["workloads"]["code_edit"]["points"][0]
    rows = [
        json.loads(line)
        for line in (ngram_dir / point["requests_file"]).read_text().splitlines()
    ]
    assert all(row["completion_tokens"] == len(_pieces(row["output"])) for row in rows)
    assert all(row["finish_reason"] == "stop" for row in rows)

    # Copied code is guessed far better than new reasoning text.
    code_rate = point["spec_decode"]["acceptance_rate"]
    gsm8k_rate = ngram["workloads"]["gsm8k"]["points"][0]["spec_decode"][
        "acceptance_rate"
    ]
    assert code_rate > 0.5 > gsm8k_rate
    assert off["workloads"]["code_edit"]["points"][0]["spec_decode"]["drafts"] is None

    out, summary = runner.summarize_e012_runs(
        [ngram_dir, off_dir], output_root=tmp_path / "runs"
    )
    assert summary["status"] == "SUCCESS", summary["comparability_checks"]
    code = summary["workloads"]["code_edit"]
    assert code["points"][0]["tpot_speedup"] > 1.2
    assert all(pair["identical_outputs"] == 1.0 for pair in code["points"])
    assert code["batching_noise_identical"] == {"spec_off": 1.0, "ngram": 1.0}
    quality = summary["workloads"]["gsm8k"]["quality_at_top_level"]
    assert quality["spec_off_correct_rate"] == quality["ngram_correct_rate"] == 1.0
    plots = sorted(path.name for path in (out / "plots").iterdir())
    assert plots == [
        "acceptance.png",
        "speedup_vs_concurrency.png",
        "throughput_vs_concurrency.png",
        "tpot_vs_concurrency.png",
    ]
    assert (out / "e012_summary.json").is_file()


@pytest.mark.parametrize(
    ("condition", "overrides", "message"),
    [
        ("ngram", {"speculative": None}, "speculative config does not match"),
        (
            "ngram",
            {"speculative": {**SPEC, "num_speculative_tokens": 5}},
            "speculative config does not match",
        ),
        ("spec_off", {"speculative": SPEC}, "has speculative decoding on"),
        ("spec_off", {"async_scheduling": True}, "--no-async-scheduling"),
        ("spec_off", {"v2_runner": None}, "VLLM_USE_V2_MODEL_RUNNER=0"),
        ("ngram", {"v2_runner": True}, "VLLM_USE_V2_MODEL_RUNNER=0"),
    ],
)
def test_e012_refuses_a_mismatched_server(
    tmp_path: Path, condition: str, overrides: dict, message: str
) -> None:
    runner = _load_runner()
    server = _server(condition, **overrides)
    with pytest.raises(ValueError, match=message):
        _run(runner, _small_config(tmp_path, condition), server, tmp_path)
    assert server.payloads == []


def test_e012_summary_refuses_mismatched_plans(tmp_path: Path) -> None:
    runner = _load_runner()
    off_dir, _ = _run(
        runner, _small_config(tmp_path, "spec_off"), _server("spec_off"), tmp_path
    )
    changed = _small_config(tmp_path, "ngram")
    data = yaml.safe_load(changed.read_text(encoding="utf-8"))
    data["load"]["concurrency"] = [1, 2]
    changed.write_text(yaml.safe_dump(data), encoding="utf-8")
    ngram_dir, _ = _run(runner, changed, _server("ngram"), tmp_path)
    with pytest.raises(ValueError, match="same request plan"):
        runner.summarize_e012_runs([off_dir, ngram_dir], output_root=tmp_path)
    with pytest.raises(ValueError, match="exactly one spec_off"):
        runner.summarize_e012_runs([off_dir, off_dir], output_root=tmp_path)


def test_e012_pilot_is_small() -> None:
    runner = _load_runner()
    pilot = runner.pilot_config(runner.load_e012_config("configs/e012_ngram.yaml"))
    assert pilot.concurrency == (1, 4)
    assert [pilot.requests(users) for users in pilot.concurrency] == [2, 4]
    assert pilot.pool_size == 5
