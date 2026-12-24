# E011 BF16 versus 4-bit AWQ Weights — Validation Report

## Executive Summary

E011 served Qwen2.5-7B-Instruct twice on one RTX 3090: once with its original
16-bit (BF16) weights and once with 4-bit AWQ weights. Everything else was
identical. Each condition ran three stages: single-request speed, a capacity sweep
from 1 to 64 simultaneous long requests, and all 1,319 GSM8K test questions. Every
request succeeded, and every validity and comparability check passed.

The 4-bit weights took 9.0 GiB less memory (14.29 → 5.29 GiB). vLLM gave that
memory to the KV cache, which grew 2.6× (104,976 → 272,256 tokens). That is
enough for 64 of the capacity stage's 4,224-token requests instead of 24.

Generating tokens one at a time became 2.9× faster: time per output token fell
from 19.3 to 6.7 ms. Reading a 4,096-token prompt was unchanged (850 versus
851 ms).

Under load, BF16 stopped admitting new requests at 25, while AWQ ran all 64 at
once without preempting any. Throughput in that stage, however, barely changed
(+1% to +10% from 16 concurrent requests up). Its 4,096-token prompts made the
GPU spend most of its time reading prompts, which quantization did not speed up.
AWQ turned time spent waiting in the queue into slower streaming, and end-to-end
latency was the same. On the GSM8K stage, where requests are short and outputs
are long, AWQ produced 30% more output tokens per second.

GSM8K accuracy was 92.0% with BF16 and 91.4% with AWQ. The difference, −0.6
points (95% CI −1.9 to +0.7), is not statistically significant (McNemar
p = 0.42).

## Run Identity and Environment

| Item | Value |
| :--- | :--- |
| BF16 run | `E011_bf16_20261222_122626_f9e73605` |
| AWQ run | `E011_awq_int4_20261222_124740_c16d60bc` |
| Comparison | `E011_comparison_20261222_125947_b816bb28` |
| Source commit | `9f854cab05809434473fc80c7d3f492b33b8b385` (merged E011 on `main`, clean tree) |
| BF16 model | `Qwen/Qwen2.5-7B-Instruct` |
| AWQ model | `Qwen/Qwen2.5-7B-Instruct-AWQ` (4 bits, group size 128) |
| AWQ kernel | `MarlinLinearKernel` for `AutoAWQMarlinLinearMethod` (server log) |
| GPU | 1× NVIDIA GeForce RTX 3090, 24,576 MiB |
| Driver | 595.99.02 |
| PyTorch / vLLM / Transformers | 2.13.0 / 0.30.0 / 5.27.1 |
| Python | 3.12.16 |
| Both servers | `--dtype bfloat16`, `--max-model-len 8192`, `--max-num-seqs 64`, `--gpu-memory-utilization 0.90`, chunked prefill with a 2,048-token budget, prefix caching off, `--generation-config vllm` |
| KV cache | Not pinned: its size is a result |
| Sampling | Temperature 0.0, seed 42 |

The exact server arguments, copied from each log, are in
`runs/E011_session_20261222/server_args.txt`. They differ only in the model.

## Validity Checks

Before sending any request, the runner read each server's live settings from
vLLM's `/server_info` endpoint and compared them with the configuration: model,
quantization (none for BF16, `auto_awq` for AWQ), activation dtype,
`max_model_len`, generation-config mode, scheduler and cache settings. Both
servers matched. It also checked the GSM8K file's SHA-256 and rendered all 1,319
prompts before any GPU work.

Both conditions passed all six mechanism checks:

- the server configuration was verified;
- the KV cache was not pinned;
- no prefix-cache hits occurred;
- every speed and capacity request generated exactly its requested length;
- the gauge poller collected samples throughout the capacity sweep;
- the server counted the same prompt tokens as the client.

The comparison passed all ten comparability checks, including the same request
plan, the same realized prompt tokens (fingerprint
`ce3bde7d…`, so tokenizer and chat template were identical), the same scheduler,
memory utilization and block size, and the same quality sampling settings.

On GSM8K, all 1,319 requests succeeded in both conditions. None reached the
1,024-token limit (longest answers: 775 tokens BF16, 941 AWQ), and every answer
contained a `\boxed{}` final answer, so no score depended on the fallback
extraction.

## Results

### Memory

| | BF16 | AWQ | Change |
| :--- | ---: | ---: | ---: |
| Weights in GPU memory | 14.29 GiB | 5.29 GiB | −9.00 GiB |
| Memory given to the KV cache | 5.61 GiB | 14.54 GiB | +8.93 GiB |
| KV-cache blocks (16 tokens each) | 6,561 | 17,016 | ×2.59 |
| KV-cache tokens | 104,976 | 272,256 | ×2.59 |
| 4,224-token requests that fit at once | 24 | 64 | |

Almost all of the memory the weights freed went to the KV cache. The ratio is
2.6×, not the 3× hypothesized: the rest of vLLM's budget (activations, CUDA
graphs, the BF16 embedding and output layers, which AWQ does not quantize) stays
the same, so the KV cache grew by the freed amount rather than in proportion to
the weights.

### Single-request speed

| Measure | BF16 | AWQ | Change |
| :--- | ---: | ---: | ---: |
| Time per output token P50 (256 in / 256 out) | 19.3 ms | 6.7 ms | −65.3% |
| Time per output token P95 | 19.4 ms | 6.8 ms | −64.9% |
| Output tokens per second | 51.8 | 149.5 | ×2.89 |
| Time to first token P50 (4,096-token prompt) | 850 ms | 851 ms | +0.1% |
| Time to first token P95 | 858 ms | 876 ms | +2.0% |

Each condition measured 20 requests per shape after 3 warm-ups. The spread was
tiny (P95 within 2% of P50), so these differences are not noise.

### Capacity under load

Each level kept the stated number of 4,096-token-in / 128-token-out requests in
flight and measured `max(2 × concurrency, 8)` of them.

| Concurrent | Output tok/s BF16 → AWQ | Peak running BF16 → AWQ | TTFT P50 BF16 → AWQ | TPOT P50 BF16 → AWQ | E2E P50 BF16 → AWQ | Preemptions BF16 → AWQ |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 38 → 74 | 1 → 1 | 0.86 → 0.85 s | 20 → 7 ms | 3.4 → 1.7 s | 0 → 0 |
| 8 | 108 → 130 | 8 → 8 | 2.1 → 2.9 s | 57 → 39 ms | 9.4 → 7.8 s | 0 → 0 |
| 16 | 121 → 133 | 16 → 16 | 2.2 → 2.6 s | 113 → 99 ms | 16.6 → 15.2 s | 0 → 0 |
| 24 | 125 → 131 | 24 → 24 | 2.3 → 2.3 s | 170 → 162 ms | 24.1 → 23.2 s | 0 → 0 |
| 32 | 120 → 129 | 25 → 32 | 9.3 → 2.4 s | 184 → 223 ms | 32.5 → 31.2 s | 2 → 0 |
| 48 | 120 → 124 | 25 → 48 | 27.6 → 3.1 s | 188 → 354 ms | 48.4 → 48.8 s | 3 → 0 |
| 64 | 119 → 119 | 25 → 64 | 42.4 → 3.8 s | 188 → 488 ms | 66.1 → 67.3 s | 5 → 0 |

Peak KV-cache usage reached 99.7–99.8% for BF16 from 32 concurrent requests up, and
97.2% for AWQ only at 64.

### GSM8K quality

| | BF16 | AWQ |
| :--- | ---: | ---: |
| Correct | 1,214 of 1,319 | 1,206 of 1,319 |
| Accuracy (95% Wilson interval) | 92.0% (90.5–93.4%) | 91.4% (89.8–92.8%) |
| Mean answer length | 292 tokens | 295 tokens |
| Stage wall time (64 at a time) | 192.5 s | 150.2 s |
| Output tokens per second | 2,002 | 2,592 |

Paired by question:

| | Count |
| :--- | ---: |
| Both correct | 1,172 |
| Only BF16 correct | 42 |
| Only AWQ correct | 34 |
| Both wrong | 71 |
| Accuracy difference (AWQ − BF16) | −0.6 points, 95% CI −1.9 to +0.7 |
| McNemar exact p | 0.42 |
| Same final answer | 1,219 of 1,319 (92.4%) |
| Byte-identical output | 5 of 1,319 (0.4%) |

## Analysis

### Decoding is memory-bound, so smaller weights decode faster

Generating one token at concurrency 1 requires reading every weight once. Leaving
out the input embedding table, which is only looked up and not read in full
(152,064 × 3,584 BF16 values, about 1.0 GiB), each token reads about 13.3 GiB with
BF16 and 4.3 GiB with AWQ. At the measured times that is about 740 and 690 GB/s,
roughly 73–79% of the RTX 3090's 936 GB/s peak in both conditions. The byte ratio
predicts a 3.1× speedup and the measurement was 2.9×: decoding speed followed the
amount of weight data almost exactly. These byte counts are estimates from the
logged weight sizes, not measured traffic.

### Prefill is compute-bound, so it did not change

Reading a 4,096-token prompt processes thousands of tokens per weight read, so
its time is set by arithmetic, not memory traffic. Marlin dequantizes the 4-bit
weights to 16-bit inside the matrix multiplication and runs the arithmetic at the
same precision as BF16. Prefill time was therefore the same, 850 versus 851 ms.
The hypothesized slowdown from unpacking weights did not appear: the Marlin kernel
hides it.

### BF16 stopped admitting at what its KV cache could hold

BF16's peak running requests followed the offered concurrency up to 24, then
stayed at 25 for 32, 48 and 64. Its KV cache, 6,561 blocks, holds 25 prompts of
256 blocks (6,400 blocks) but not 25 complete requests of 264 blocks. vLLM
admits a request when its prompt fits and allocates generation blocks as they are
needed, so it admitted a 25th request, ran out of blocks while those requests
generated, and preempted some: 2, 3 and 5 preemptions at 32, 48 and 64.

AWQ's peak running requests equalled the offered concurrency at every level, up
to 64, and it never preempted. Its KV cache reached 97% only at 64 requests,
matching its computed fit of 64.

### More admission did not mean more throughput here

The capacity stage was limited by prefill. One 4,096-token prompt takes about
0.85 s of GPU time in both conditions, so neither server can complete more than
about 1.2 of these requests per second, however many it holds at once. Both
measured 0.93–1.04 requests per second from 16 concurrent requests up. The 128
generated tokens per request were a small part of the work, so faster decoding
helped only a little: +10% at 16 and +1% at 64.

Because total throughput was the same, admitting more requests only changed where
each request waited:

- **BF16** kept up to 39 requests in the queue. Queued requests waited a long time
  for their first token (TTFT P50 42 s at 64), then streamed at 188 ms per token.
- **AWQ** admitted all of them at once. Every step then shared the GPU among up to
  64 decodes plus prompt chunks, so tokens streamed much more slowly (488 ms per
  token at 64), while first tokens came early (TTFT P50 3.8 s).

End-to-end latency was the same in both cases (66 versus 67 s at 64). For this
prompt-heavy workload, the extra KV capacity changed the shape of each request's
latency, not its total.

TTFT P95 was nearly identical in both conditions (56–60 s at 64). The closed loop
starts each level by sending all of its requests at once, and their prompts must
be read one after another at about 0.85 s each, so the last of 64 starts after
about 54 s regardless of memory. TTFT P50 is a mixture of that initial burst and
the later requests, which arrive one at a time; it describes this test procedure
more than any user-facing behavior.

### Where AWQ does add throughput

The GSM8K stage had the opposite shape: about 105 prompt tokens and 293 output
tokens per question, 64 at a time. There, AWQ finished in 150 s instead of 193 s,
30% more output tokens per second. Each request needs at most about 1,250 tokens
(up to 232 prompt and 1,024 output), so both conditions could hold all 64. This
gain therefore comes from faster decoding, not from admitting more. It is much smaller than the 2.9× at concurrency 1, because
at 64 requests each weight read is shared by 64 tokens and reading the KV cache
and arithmetic take a larger share of each step.

This stage was designed to measure quality, not throughput: answer lengths
differed slightly (292 versus 295 tokens), and it ran once. A controlled
decode-heavy capacity sweep, in which AWQ's larger KV cache could also come into
play, would be needed to measure AWQ's throughput gain under load properly.

### Quality held within run-to-run noise

AWQ answered 8 fewer questions correctly. The 95% interval for the difference,
−1.9 to +0.7 points, excludes drops larger than 2 points, and the McNemar test
finds no significant difference (p = 0.42).

The two models produced nearly always different text: only 5 of 1,319 outputs
were byte-identical. They reached the same final answer on 92.4% of questions.

Part of the disagreement is not caused by quantization at all. The pilot and the
full run of each condition both answered GSM8K questions 0–31, with different
batching. Within the same condition, 1 of those 32 questions changed between
correct and incorrect (BF16: 18 of 32 outputs identical; AWQ: 12 of 32). Between
conditions, 2 of the same 32 changed. Thirty-two questions are too few for a
precise estimate, but they suggest that a substantial part of the 76 discordant
questions would also differ between two BF16 runs.

## Hypothesis Evaluation

| Hypothesis | Result | Status |
| :--- | :--- | :--- |
| AWQ leaves roughly three times as many KV-cache tokens. | ×2.59 (104,976 → 272,256): the cache grew by the 9 GiB freed, not in proportion to the weights. | Partly confirmed |
| AWQ decodes faster at concurrency 1; prefill equal or slower. | Decode ×2.89 faster; prefill +0.1%. | Confirmed |
| Under load, BF16 plateaus near its KV fit and TTFT rises; AWQ keeps admitting to much higher concurrency. | BF16 plateaued at 25 running with preemptions, TTFT P50 rising to 42 s; AWQ ran all 64. | Confirmed |
| GSM8K accuracy drops by less than about 2 points. | −0.6 points, 95% CI −1.9 to +0.7, p = 0.42. | Confirmed |

One result was not hypothesized: in the prompt-heavy capacity stage, AWQ's extra
admission added almost no throughput and left end-to-end latency unchanged,
because prefill limited both conditions.

## Conclusions

For the measured system and workloads:

1. 4-bit AWQ weights freed 9 GiB, which became KV cache: 2.6× more tokens, enough
   for 64 instead of 24 long requests at once.
2. Generation became 2.9× faster for a single request, in line with reading about
   3× fewer weight bytes per token. Prompt reading did not get faster.
3. Extra KV capacity removes the admission limit, but it raises throughput only
   when the GPU is not already saturated by other work. With 4,096-token prompts,
   prefill saturated it, and AWQ traded queueing time for slower streaming at the
   same end-to-end latency.
4. On a generation-heavy workload (GSM8K, 64 at a time), AWQ delivered 30% more
   output tokens per second.
5. GSM8K accuracy fell by 0.6 points, which is not statistically significant and
   is comparable to the variation between repeated runs.
6. On a 24 GB GPU, AWQ is close to a free improvement for interactive,
   generation-heavy serving of this model. It does not help prompt-heavy
   workloads, which are limited by compute rather than memory.

## Validity and Limitations

E011 used one model, one RTX 3090, one vLLM version, one quantization method (AWQ,
4 bits, group size 128, Marlin kernels) and one canonical repetition per
condition. Other methods (GPTQ, FP8, KV-cache quantization), other GPUs and other
models can behave differently.

GSM8K measures multi-step arithmetic reasoning only. Coding, knowledge and
long-context quality may degrade differently under quantization. Greedy decoding
in vLLM is not perfectly deterministic, and the run-to-run comparison rests on 32
questions; repeated full runs would be needed to separate quantization effects
from batching noise precisely.

The capacity stage used only prompt-heavy requests (4,096 in / 128 out) in a
closed loop. It shows where admission saturates, not throughput under random
arrivals or decode-heavy load. TTFT percentiles in that stage are dominated by
the burst at the start of each level.

## Artifacts

- Published summary: `outputs/e011_awq_quantization/e011_summary.json`
- Published plots: `outputs/e011_awq_quantization/plots/`
- Canonical runs: `runs/E011_bf16_20261222_122626_f9e73605` and
  `runs/E011_awq_int4_20261222_124740_c16d60bc`
- Comparison: `runs/E011_comparison_20261222_125947_b816bb28`
- Pilots: `runs/E011_bf16_20261222_122456_7295681c` and
  `runs/E011_awq_int4_20261222_124533_42e98df5`
- Server logs, exact arguments, packages, and GPU report:
  `runs/E011_session_20261222/`

Every stage directory retains its configuration, environment, workload plan,
per-request measurements, GPU telemetry, and raw vLLM metric snapshots. Each
condition's `quality/gsm8k_results.jsonl` holds every question's full output,
extracted answer and score.
