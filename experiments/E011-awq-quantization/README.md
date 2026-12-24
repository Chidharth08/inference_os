# E011 — BF16 versus 4-bit AWQ Weights

E011 serves the same model twice on one RTX 3090. The first condition uses the
original 16-bit weights; the second uses 4-bit AWQ weights. The experiment measures
what quantization changes in four areas:

- memory left for the KV cache;
- single-request speed;
- capacity under load;
- answer quality.

| Condition | Model | Weights on disk |
|---|---|---|
| `bf16` | `Qwen/Qwen2.5-7B-Instruct` | about 15.3 GB |
| `awq_int4` | `Qwen/Qwen2.5-7B-Instruct-AWQ` | about 5.6 GB |

## Why This Experiment Exists

On a 24 GB card the BF16 weights take most of the memory. vLLM gives whatever is
left after weights and activations to the KV cache, and the KV cache decides how
many requests can run at once. 4-bit weights should free about 9 GB for the KV
cache. They should also speed up decoding, because each new token requires reading
every weight from memory.

Quantization rounds every weight to one of 16 levels, so the model may also answer
worse. A speedup only counts if quality holds, so E011 measures quality as
carefully as speed.

## Controlled Setup

Everything except the weights is identical in both conditions:

- **Activation dtype:** `--dtype bfloat16` in both. In vLLM 0.30, AWQ checkpoints
  run through the unified `auto_awq` method, which accepts bf16 activations and
  uses Marlin kernels on Ampere GPUs.
- **Scheduler:** chunked prefill with a 2,048-token budget, `max_num_seqs` 64 and
  prefix caching off.
- **Memory budget:** `gpu_memory_utilization` 0.90 and `max_model_len` 8,192.
- **Sampling:** `--generation-config vllm`, so the client's settings alone define
  sampling. Both models ship the same sampling defaults, but they are not applied.
- **Prompts:** the AWQ repository's tokenizer files and chat template are
  byte-identical to the base model's. The runner also checks this through the
  realized prompt tokens.
- **Same work per request:** speed and capacity requests use `ignore_eos`, so every
  request generates exactly its requested length in both conditions.

### Why the KV cache is not pinned

E010 pinned the KV-cache size because it was a confound there. In E011 the
KV-cache size is a result: freeing memory for it is the main point of
quantization. The runner refuses a server started with `--num-gpu-blocks-override`.

## Stages

Each condition runs three stages against one server.

**Stage 1: speed, one request at a time.** Twenty measured requests per shape:
- **Decode:** 256 input tokens, 256 output tokens. The result is time per output
  token (TPOT).
- **Prefill:** 4,096 input tokens, 16 output tokens. The result is time to first
  token (TTFT).

**Stage 2: capacity.** A closed-loop sweep at 1, 8, 16, 24, 32, 48 and 64
concurrent requests:
- Each request has 4,096 input tokens and 128 output tokens.
- Each level runs `max(2 × concurrency, 8)` measured requests.
- A background poller samples vLLM's running, waiting and KV-usage gauges about
  once a second. Preemptions come from counter deltas.

**Stage 3: quality.** All 1,319 GSM8K test questions (see `data/gsm8k/`):
- **Prompt:** each question is rendered with the model's chat template and the
  instruction "Please reason step by step, and put your final answer within
  `\boxed{}`."
- **Decoding:** greedy (temperature 0) with up to 1,024 tokens, 64 questions at a
  time.
- **Scoring:** the last number in the last `\boxed{}` is the answer. Without a box,
  the last number in the response is used. Answers are scored by exact numeric
  match.

## Hypotheses

1. AWQ leaves roughly three times as many KV-cache tokens.
2. AWQ decodes faster at concurrency 1. Prefill may be equal or slower, because
   prefill is compute-bound and the weights must be unpacked.
3. Under load, BF16 stops admitting requests near the number that fits in its KV
   cache, so peak running requests plateaus and TTFT rises. AWQ keeps admitting
   requests to a much higher concurrency.
4. GSM8K accuracy drops by less than about 2 points.

## Server Commands

Run one server at a time on the same machine. Bind it to localhost, because
`VLLM_SERVER_DEV_MODE=1` also exposes administrative endpoints. The runner uses
`/server_info` to confirm which weights, quantization, dtype and scheduler the
server really loaded.

BF16:

```bash
VLLM_SERVER_DEV_MODE=1 vllm serve Qwen/Qwen2.5-7B-Instruct \
  --host 127.0.0.1 \
  --port 18000 \
  --dtype bfloat16 \
  --max-model-len 8192 \
  --max-num-seqs 64 \
  --gpu-memory-utilization 0.90 \
  --no-enable-prefix-caching \
  --enable-chunked-prefill \
  --max-num-batched-tokens 2048 \
  --generation-config vllm
```

AWQ INT4: run the same command with `Qwen/Qwen2.5-7B-Instruct-AWQ`. Do not pass
`--quantization`; vLLM detects AWQ from the checkpoint. The server log should
contain `for AutoAWQMarlinLinearMethod`. If it contains `Falling back to
unoptimized AWQ kernels`, the fast kernel is not in use: stop and investigate.

## Run

With the BF16 server running:

```bash
python experiments/E011-awq-quantization/run_e011.py \
  --config configs/e011_bf16.yaml \
  --pilot
```

A pilot runs:
- 3 requests per speed shape;
- the first two concurrency levels;
- 32 GSM8K questions.

Remove `--pilot` for the canonical run. Then stop vLLM, start the AWQ server, and
repeat with `configs/e011_awq_int4.yaml`.

Combine the two condition directories, in either order:

```bash
python experiments/E011-awq-quantization/run_e011.py \
  --summarize runs/E011_bf16_<id> runs/E011_awq_int4_<id>
```

Exit codes: `0` success, `1` could not run, `2` ran but failed a validity check.

## Artifacts

```text
runs/E011_bf16_<id>/
├── e011_condition.json          verified server settings and all stage results
├── speed_decode/E011_<id>/      standard benchmark artifacts
├── speed_prefill/E011_<id>/
├── capacity_c<N>/E011_<id>/     one per concurrency level; summary.json has
│   └── cache_metrics_*.prom     gauge peaks, plus raw vLLM metrics before and after
└── quality/gsm8k_results.jsonl  every question: answer, score, full output

runs/E011_comparison_<id>/
├── e011_summary.json
└── plots/
    ├── kv_cache_capacity.png
    ├── single_request_speed.png
    ├── capacity_vs_concurrency.png
    └── gsm8k_accuracy.png
```

## Validity Checks

Before any request, the runner refuses a server that differs from the
configuration in any of:
- model;
- quantization (none for BF16; `auto_awq`, `awq_marlin` or `awq` for AWQ);
- activation dtype;
- `max_model_len`;
- generation-config mode;
- chunked-prefill state or token budget;
- `max_num_seqs`;
- prefix-caching state or block size.

It also checks the GSM8K file's SHA-256 and renders every quality prompt before any
GPU work.

Each condition then checks that:
- the KV cache was not pinned;
- no prefix-cache hits occurred;
- outputs reached their requested length;
- the poller collected samples;
- the server counted the same prompt tokens as the client.

The summarizer requires both conditions to share:
- the request plan;
- realized prompt tokens (the tokenizer, template and dataset fingerprint);
- dtype, `max_model_len` and generation config;
- scheduler, memory utilization and block size;
- quality sampling settings.

Whether AWQ was faster or worse is a result, not a validity check.

## Interpretation Boundaries

- **One method, one model, one GPU.** E011 tests one quantization method (AWQ, 4
  bits, group size 128) on one model and one GPU. Other methods (GPTQ, FP8, KV-cache
  quantization) and larger GPUs can behave differently.
- **One benchmark.** GSM8K measures multi-step arithmetic reasoning, not every
  capability. Coding or long-context quality may degrade differently.
- **Greedy decoding is not perfectly deterministic.** vLLM batches requests
  differently from run to run, so a few answers can differ between repeated runs of
  the same condition. The paired comparison reports how many questions changed in
  each direction.
- **Closed-loop capacity is not open-loop load.** E011's capacity points keep a
  fixed number of requests in flight. They show where admission saturates, not the
  SLO-bounded capacity under random arrivals (E005).

## Published Results

The canonical RTX 3090 collection is complete (vLLM 0.30.0, commit `9f854ca`).
Every request succeeded, and every validity and comparability check passed.

| Measure | BF16 | AWQ INT4 | Change |
| :--- | ---: | ---: | ---: |
| Weights in GPU memory | 14.29 GiB | 5.29 GiB | −9.0 GiB |
| KV-cache tokens | 104,976 | 272,256 | ×2.6 |
| Time per output token, one request | 19.3 ms | 6.7 ms | −65% |
| Time to first token, 4,096-token prompt | 850 ms | 851 ms | +0.1% |
| Peak running requests at 64 offered | 25 | 64 | |
| Capacity-stage output throughput at 64 | 119 tok/s | 119 tok/s | +0.7% |
| GSM8K stage output throughput | 2,002 tok/s | 2,592 tok/s | +29% |
| GSM8K accuracy (1,319 questions) | 92.0% | 91.4% | −0.6 pts (p = 0.42) |

4-bit weights freed 9 GiB for the KV cache and made single-request generation
2.9× faster, with no significant loss of GSM8K accuracy. AWQ admitted all 64
long requests while BF16 stopped at 25, but the prompt-heavy capacity stage was
limited by prefill, which quantization does not speed up. There, AWQ traded
queueing for slower streaming at the same throughput and end-to-end latency.

See `outputs/e011_awq_quantization/e011_report.md` for the complete analysis. Raw
runs are in `runs/E011_*`, and server logs with exact arguments are in
`runs/E011_session_20261222/`.
