# E011B — BF16 versus 4-bit AWQ under a Generation-Heavy Load

E011B is a follow-up to E011. It answers the one question E011 left open:

> When the KV cache really is the bottleneck, does AWQ's extra KV room turn into
> more tokens per second?

| Condition | Model |
|---|---|
| `bf16` | `Qwen/Qwen2.5-7B-Instruct` |
| `awq_int4` | `Qwen/Qwen2.5-7B-Instruct-AWQ` |

## Why This Experiment Exists

E011 showed that 4-bit weights leave 2.6× more KV-cache tokens. In its capacity
stage, BF16 stopped admitting requests at 25 while AWQ ran all 64. Output
throughput still did not change, because that stage used 4,096-token prompts and
was limited by prefill (about 0.85 s per prompt). Extra KV room only let AWQ admit
requests earlier; they then streamed more slowly behind the same prefill work.

E011's GSM8K stage hinted at the opposite case: AWQ was 29% faster. But GSM8K
requests are small, so BF16 never ran out of KV cache there. That gain came from
faster decoding, not from extra capacity.

E011B builds the case E011 did not: short prompts, long outputs, and enough
concurrent requests that BF16's KV cache fills while AWQ's does not.

## What Could Happen

Two effects pull in opposite directions:

- **More requests in flight.** Each request needs 1,024 tokens of KV cache
  (64 blocks). With E011's cache sizes, BF16 fits about 102 at once and AWQ about
  265. Above 102, BF16 must queue requests or preempt running ones (throw away
  their KV cache and recompute it later). AWQ keeps all of them running.
- **Bigger batches stop helping.** A decode step reads every weight once, however
  many requests are in the batch. Small batches are limited by memory bandwidth,
  which is where 4-bit weights help most. As the batch grows, the arithmetic grows
  with it. A 7B model needs about 15 GFLOP per token. An RTX 3090 does about
  71 TFLOPS of dense BF16 tensor math (FP32 accumulation) and reads 936 GB/s, so
  the arithmetic catches up with the weight reads at roughly 50–80 requests per
  step. From there, a bigger batch adds little throughput. AWQ also has to unpack
  its 4-bit weights, which costs arithmetic exactly where the GPU is now short of
  it.

So AWQ's extra room may turn into a large throughput gain, or into very little.
Which one wins on this GPU is the result.

## Controlled Setup

Identical to E011 (dtype, scheduler, memory budget, sampling; see
`experiments/E011-awq-quantization/README.md`) except:

- **`max_num_seqs` 256 instead of 64**, in both conditions. Otherwise vLLM's
  request-count limit, not the KV cache, would cap concurrency.
- **Workload:** 256-token synthetic prompts and exactly 768 output tokens per
  request (`ignore_eos`), so both conditions do identical work.

The KV-cache size is not pinned, because it is the thing being compared. The
runner refuses a server started with `--num-gpu-blocks-override`.

## Stage

One closed-loop sweep per condition at 16, 32, 64, 128 and 192 concurrent
requests:
- Each level runs `max(2 × concurrency, 16)` measured requests after 2 warm-up
  requests.
- A background poller samples vLLM's running, waiting and KV-usage gauges about
  once a second. Preemptions come from counter deltas.

There is no quality stage: the weights are E011's, and E011 measured their GSM8K
accuracy on all 1,319 questions.

## Hypotheses

1. BF16's peak running requests levels off near the number its KV cache fits
   (about 102), and BF16 preempts requests at 128 and 192. AWQ runs up to 192 with
   no preemptions.
2. Up to 64 users, where both fit, AWQ has higher throughput mainly through faster
   decode steps. The gap shrinks as the batch grows and decode becomes
   compute-bound.
3. At 128 and 192 users, AWQ's throughput lead depends on whether running 2×
   more requests per step outweighs its slower large-batch steps. The prediction
   is a moderate gain, well below E011's single-request 2.9×.

## Server Commands

Run one server at a time, bound to localhost. BF16:

```bash
VLLM_SERVER_DEV_MODE=1 vllm serve Qwen/Qwen2.5-7B-Instruct \
  --host 127.0.0.1 \
  --port 18000 \
  --dtype bfloat16 \
  --max-model-len 8192 \
  --max-num-seqs 256 \
  --gpu-memory-utilization 0.90 \
  --no-enable-prefix-caching \
  --enable-chunked-prefill \
  --max-num-batched-tokens 2048 \
  --generation-config vllm
```

AWQ INT4: the same command with `Qwen/Qwen2.5-7B-Instruct-AWQ`. The server log
should contain `for AutoAWQMarlinLinearMethod`.

## Run

With the BF16 server running:

```bash
python experiments/E011B-awq-decode-capacity/run_e011b.py \
  --config configs/e011b_bf16.yaml \
  --pilot
```

A pilot runs the first two levels, one round each, with 256-token outputs. Remove
`--pilot` for the canonical run. Then stop vLLM, start the AWQ server, and repeat
with `configs/e011b_awq_int4.yaml`. Combine the two condition directories:

```bash
python experiments/E011B-awq-decode-capacity/run_e011b.py \
  --summarize runs/E011B_bf16_<id> runs/E011B_awq_int4_<id>
```

Exit codes: `0` success, `1` could not run, `2` ran but failed a validity check.

## Artifacts

```text
runs/E011B_bf16_<id>/
├── e011b_condition.json         verified server settings, KV cache size, every level
└── decode_c<N>/E011B_<id>/      one per level: standard benchmark artifacts, gauge
    └── cache_metrics_*.prom     peaks, and raw vLLM metrics before and after

runs/E011B_comparison_<id>/
├── e011b_summary.json
└── plots/decode_capacity_vs_concurrency.png
```

## Validity Checks

Before any request, the runner refuses a server that differs from the config in
model, quantization, activation dtype, `max_model_len`, generation-config mode,
chunked-prefill state or budget, `max_num_seqs`, prefix caching or block size.

Each condition then checks that the KV cache was not pinned, no prefix-cache hits
occurred, outputs reached their requested length, and the poller collected
samples. The summarizer requires both conditions to share the request plan,
realized prompt tokens, dtype, `max_model_len`, generation config, scheduler,
memory utilization and block size.

## Interpretation Boundaries

- **One GPU.** Where decode turns compute-bound depends on the GPU's ratio of
  arithmetic to memory bandwidth. Data-center GPUs have more arithmetic per byte,
  so they stay memory-bound to larger batches.
- **Closed-loop, fixed-length load.** Every request has the same shape, and a
  fixed number are in flight. Real traffic mixes lengths and arrives at random
  (E004, E005).
- **Throughput, not latency targets.** E011B measures how much work the server
  does per second, not how many users it serves within a latency target.

## Published Results

Not yet collected.
