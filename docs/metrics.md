# Metric Definitions

This document defines the canonical request, throughput, workload, and GPU
metrics emitted by `inference_os`.

## Timing Source

Request lifecycle timestamps use a monotonic nanosecond clock. They are suitable
for elapsed-time calculations and are not interpreted as wall-clock dates.

## Request Latency

### Time to First Token (TTFT)

```text
TTFT = first_token_time - request_start_time
```

TTFT includes client-observed HTTP/network overhead, backend queueing, prompt
prefill, and delivery of the first non-empty streamed text chunk. It does not
separate those components.

### End-to-End Latency (E2E)

```text
E2E = completion_time - request_start_time
```

Completion is observed when the response stream ends or fails.

### Time Per Output Token (TPOT)

```text
TPOT = (completion_time - first_token_time) / (actual_output_tokens - 1)
```

The first output token is attributed to prefill/TTFT. TPOT is undefined when a
first token was not observed or fewer than two output tokens were generated.

TPOT is an average decode interval. E000–E009 do not store every individual
inter-token arrival timestamp. E010 does; see
[Inter-Token Latency](#inter-token-latency-itl).

### Inter-Token Latency (ITL)

```text
ITL[i] = chunk_time[i] - chunk_time[i - 1]
```

ITL keeps every wait between streamed chunks after the first token. It is only
available when a run sets `record_chunk_times: true`. TPOT averages these waits,
so one long pause inside an otherwise fast response is nearly invisible in it.

The client observes streamed chunks, not tokens. `chunks_per_output_token` reports
how closely they match; a value near 1.0 means a chunk gap is a token gap.

- **Worst gap** is the largest ITL inside one response. Its percentiles are taken
  across requests, so each request counts once.
- **Stall** is one ITL above the experiment's stated threshold (E010: 0.5 s).
- **Pooled ITL percentiles** mix all gaps from all requests. Rare stalls can fall
  outside P95 or even P99, so they must not be used alone to judge stalls.

## Aggregate Statistics

For TTFT, E2E, and TPOT, successful requests contribute to distribution
statistics. The framework reports:

- count,
- mean,
- sample standard deviation,
- minimum and maximum,
- P50, P90, P95, and P99 using linear interpolation.

Failed requests are counted in error metrics and excluded from latency
percentiles.

## Throughput

All throughput metrics use the measured benchmark phase's wall-clock duration,
not the sum of overlapping request durations.

### Request Throughput

```text
successful requests / measured wall-clock seconds
```

### Input-Token Throughput

```text
total tokenizer-observed input tokens submitted / measured wall-clock seconds
```

The current aggregate includes measured requests that later fail because the
client cannot always determine how much input work a remote backend completed.
Error rate must therefore be reported alongside token throughput.

### Output-Token Throughput

```text
total tokenizer-observed output tokens from successful requests
/ measured wall-clock seconds
```

### Total Token Throughput

```text
(total observed input tokens + successful observed output tokens)
/ measured wall-clock seconds
```

Input, output, and total token throughput describe different work mixes and must
not be substituted for one another.

## Error Metrics

```text
error rate = failed measured requests / total measured requests
```

The raw error message is retained for each failed request when available.

## E003 Workload Metrics

### Target Input Tokens

The configured request-plan target passed to tokenizer-aware synthetic prompt
generation. The actual tokenizer-observed input count remains a request
measurement.

### Maximum Output Tokens

The per-request generation limit sent to the backend. This is not an actual
output-token measurement because the model may stop early.

### Realized Workload Summary

The measured (non-warm-up) request plan is summarized with the same distribution
statistics used by other numerical metrics. The complete ordered plan is stored
in `workload.jsonl`; summary statistics are not a substitute for that artifact.

## GPU Telemetry

GPU memory and utilization are sampled periodically through `nvidia-smi` while
the warm-up and measured benchmark phases execute.

- peak GPU memory is the maximum sampled `memory.used`,
- average GPU memory is the arithmetic mean of samples,
- peak GPU utilization is the maximum sampled utilization percentage,
- average GPU utilization is the arithmetic mean of samples.

`nvidia-smi` utilization is a coarse activity signal. It does not directly
measure tensor-core efficiency, memory-bandwidth saturation, useful FLOPs, or
end-to-end serving capacity.

## E007 Prefix-Cache Metrics

E007 captures raw vLLM Prometheus snapshots immediately after disjoint warm-up
and immediately after the measured request window. Counter metrics are reported
as non-negative differences between those snapshots.

### Prefix-Cache Query Tokens

The number of prompt tokens queried against the prefix cache during the measured
window. This metric is derived from the vLLM prefix-cache query counter for the
pinned server version.

### Prefix-Cache Hit Tokens

The number of queried prompt tokens found in the prefix cache during the
measured window.

### Observed Prefix-Cache Hit Fraction

```text
measured-window prefix-cache hit tokens
/ measured-window prefix-cache query tokens
```

The fraction is undefined when the query-token delta is zero or unavailable.
It is token weighted, not a percentage of requests that had at least one hit.

### Configured and Actual Reusable Prefix

`configured_shared_prefix_tokens` is the intended common-prefix length from the
workload configuration. `actual_reusable_prefix_tokens` is the exact common
token prefix between the current request and a previously scheduled measured
request.

Neither field proves that vLLM reused those tokens. Observed server hit counters
provide that evidence.

### Input Throughput Under Prefix Caching

Existing input-token throughput counts tokenizer-observed tokens submitted by
the client. It is effective workload throughput and does not claim that every
submitted prompt token was physically recomputed. Cache-hit and cached-prompt
metrics must be reported separately.

## E011 Quantization Metrics

### KV-Cache Capacity

vLLM's `cache_config_info` metric reports `num_gpu_blocks` and
`kv_cache_size_tokens`: the tokens of context the server can hold at once after
weights and activations. E011 divides this by the size of one capacity request
(4,096 + 128 tokens) to estimate how many such requests fit simultaneously.

### Peak Running and Waiting Requests

These are instantaneous gauges, so final counters cannot show them. A background
poller reads `vllm:num_requests_running`, `vllm:num_requests_waiting` and
`vllm:kv_cache_usage_perc` about once a second during each measured window and
records their peaks. When the KV cache is full, vLLM stops admitting new requests,
so peak running requests plateaus below the offered concurrency. The waiting
gauge alone cannot show this, because requests also wait briefly for a share of
the per-step token budget.

### GSM8K Accuracy

A response is correct when its final number equals the reference answer
numerically: `1,000`, `1000.00` and `1000` are equal. The final number is the last
number inside the last `\boxed{}`, or the last number in the response when there
is no box. Each condition reports:

- accuracy with a 95% Wilson interval;
- truncated responses (the server's `finish_reason` was `length`);
- responses with no number at all.

### Paired Accuracy Comparison

Both conditions answer the same questions, so E011 compares them question by
question:

- **Agreement counts:** questions both got right, only BF16 got right, only AWQ got
  right, and both got wrong.
- **Difference:** AWQ accuracy minus BF16 accuracy, with a 95% paired interval.
- **Exact McNemar test:** uses only the questions where the two disagree, because
  questions both get right or both get wrong say nothing about which is better.
- **Agreement rates:** the fraction of questions with the same final answer, and
  the fraction with byte-identical output.

## E012 Speculative-Decoding Metrics

E012 snapshots vLLM's counters after warm-up and after each measured window. The
difference gives, for that window only:

- **Drafts** (`vllm:spec_decode_num_drafts_total`): model steps in which a guess
  was proposed. N-gram drafting proposes nothing when the recent tokens have not
  appeared before.
- **Proposed tokens** (`vllm:spec_decode_num_draft_tokens_total`) and **accepted
  tokens** (`vllm:spec_decode_num_accepted_tokens_total`).
- **Acceptance rate:** accepted ÷ proposed.
- **Mean accepted per draft:** accepted ÷ drafts, between 0 and k.
- **Accepted by position**
  (`vllm:spec_decode_num_accepted_tokens_per_pos_total{position="i"}`): drafts
  whose guess survived to position i. Divided by drafts, this shows how quickly
  guesses break.
- **Accepted share of output:** accepted ÷ generated tokens
  (`vllm:generation_tokens_total`).

Derived in the E012 report:

- **Model steps:** generated − accepted tokens, because each step emits one token
  of the model's own plus any accepted guesses.
- **Tokens per step:** generated ÷ model steps.
- **Step cost ratio:** (candidate TPOT P50 × tokens per step) ÷ baseline TPOT P50.
  Speedup ≈ tokens per step ÷ step cost ratio.

Output equivalence compares full output text prompt by prompt between conditions
(share byte-identical). Correctness is exact match for code edits and GSM8K final
answers, compared with the paired interval and exact McNemar test used in E011.
