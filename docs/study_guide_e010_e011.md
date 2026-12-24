# inference_os — Study Guide for E010 and E011

## Chunked Prefill and 4-bit Weight Quantization: Rescheduling Work and Shrinking It

## Table of Contents

1. [Where E010–E011 Fit](#1-where-e010e011-fit)
2. [Two Bottlenecks: Compute-Bound Prefill and Memory-Bound Decode](#2-two-bottlenecks-compute-bound-prefill-and-memory-bound-decode)
3. [How vLLM Schedules a Step](#3-how-vllm-schedules-a-step)
4. [Metrics and Equations](#4-metrics-and-equations)
5. [Experimental Validity](#5-experimental-validity)
6. [E010 — Does Chunked Prefill Remove Streaming Freezes?](#6-e010--does-chunked-prefill-remove-streaming-freezes)
7. [Reading the E010 Results](#7-reading-the-e010-results)
8. [Weight Quantization and AWQ](#8-weight-quantization-and-awq)
9. [E011 — What Do 4-bit Weights Change?](#9-e011--what-do-4-bit-weights-change)
10. [Reading the E011 Results: Memory and Speed](#10-reading-the-e011-results-memory-and-speed)
11. [Reading the E011 Results: Capacity Under Load](#11-reading-the-e011-results-capacity-under-load)
12. [Reading the E011 Results: Quality](#12-reading-the-e011-results-quality)
13. [The Complete E010–E011 Story](#13-the-complete-e010e011-story)
14. [Code Walkthrough: Configuration to Evidence](#14-code-walkthrough-configuration-to-evidence)
15. [Artifact Walkthrough and Run Auditing](#15-artifact-walkthrough-and-run-auditing)
16. [Applied Design Guidance](#16-applied-design-guidance)
17. [Operating the Experiments](#17-operating-the-experiments)
18. [Common Interpretation Mistakes](#18-common-interpretation-mistakes)
19. [Limitations and Follow-Up Experiments](#19-limitations-and-follow-up-experiments)
20. [Interview-Ready Explanations](#20-interview-ready-explanations)
21. [Exercises](#21-exercises)
22. [Exercise Solutions](#22-exercise-solutions)
23. [Glossary](#23-glossary)
24. [Final Mental Model](#24-final-mental-model)

---

## 1. Where E010–E011 Fit

The project progression so far is:

```text
E000–E002
trustworthy measurement → prefill/decode → closed-loop concurrency

E003–E006
application-shaped lengths → heterogeneity → open-loop load → economics

E007–E009
prompt identity → verified prefix reuse → application-shaped caching

E010–E011
when work runs (chunked prefill) → how big the model is (4-bit weights)
```

E007–E009 studied an optimization that **skips** work: a cached prefix does not
need to be prefilled again. E010 and E011 study the two other basic ways to make
serving better:

| Strategy | Experiment | What changes | What stays the same |
| :--- | :--- | :--- | :--- |
| Skip work | E007–E009 prefix caching | Repeated prefill is not recomputed | The model and the scheduler |
| Reorder work | E010 chunked prefill | When prefill runs relative to decoding | Total work, model, memory |
| Shrink work | E011 AWQ 4-bit weights | Bytes per weight, memory for the KV cache | Arithmetic precision, scheduler |

Keep the three apart. Each one targets a different bottleneck, and each one
produced a different kind of result:

| Experiment | Main question | Headline answer |
| :--- | :--- | :--- |
| E010 | Does chunked prefill remove the pauses streaming responses suffer when a long prompt arrives? | Yes, every freeze above 0.5 s disappeared, but total waiting and throughput did not change. |
| E011 | What do 4-bit AWQ weights change in memory, speed, capacity, and quality? | 2.6× KV cache, 2.9× faster single-request decoding, unchanged prefill, no significant GSM8K loss; extra capacity helps only when prefill is not the limit. |

The most important lesson of this pair is that **an optimization helps only the
bottleneck it targets.** Chunked prefill does not add capacity. Quantization does
not speed up prompt processing. Knowing which phase limits a workload is what
lets you predict which optimization will help.

---

## 2. Two Bottlenecks: Compute-Bound Prefill and Memory-Bound Decode

Every request has two phases, introduced in E001:

```text
prompt tokens ──► prefill ──► first token ──► decode ──► remaining tokens
```

They stress the GPU in opposite ways, and E011 is impossible to interpret without
this distinction.

### 2.1 What a GPU step costs

A transformer step multiplies activations by weight matrices. Two resources can
limit it:

- **Memory bandwidth:** every weight must be read from GPU memory (HBM/GDDR) into
  the compute units at least once per step. The RTX 3090 reads about 936 GB/s.
- **Arithmetic:** each weight read is used for one multiply-add per token in the
  step.

The ratio between them is called **arithmetic intensity**: how much arithmetic is
done per byte read.

### 2.2 Decode reads every weight to produce one token

At concurrency 1, a decode step processes exactly one token. Every weight is read
once and used once. The GPU spends almost all its time waiting for memory:

```text
decode step time ≈ bytes of weights read / memory bandwidth
```

For the BF16 model that is about 13–14 GiB per token, so each token takes about
19 ms. Decode is **memory-bound**.

This has a direct consequence: **if the weights get smaller, decode gets faster
in proportion.** That is the main speed promise of weight quantization, and E011
measured it.

### 2.3 Prefill reuses every weight thousands of times

A 4,096-token prompt is processed as one large batch of tokens. Each weight read
from memory is used 4,096 times. Memory traffic is now small compared with the
arithmetic, so the step time is set by how fast the GPU can multiply:

```text
prefill time ≈ arithmetic required / arithmetic throughput
```

Prefill is **compute-bound**. Making weights smaller reduces memory traffic that
was not the limit, so prefill does not get faster. E011 measured 850 ms versus
851 ms.

### 2.4 Batching moves decode toward compute

When 64 requests decode together, one weight read serves 64 tokens. The step
becomes less memory-bound, and the benefit of smaller weights shrinks. E011 saw
this as a 2.9× speedup at concurrency 1 but a 30% speedup for GSM8K at 64 requests
at a time.

```text
concurrency 1 decode    memory-bound    smaller weights → large speedup
batched decode          mixed           smaller weights → moderate speedup
prefill                 compute-bound   smaller weights → no speedup
```

### 2.5 The KV cache is the third resource

The KV cache holds the keys and values of every token of every running request
(E007–E009 guide, section 3). It does not limit the speed of one step; it limits
**how many requests can run at once**. Its size is whatever GPU memory is left
after the weights and the working memory vLLM reserves. Smaller weights leave more
memory for it. E011 measures this effect directly.

---

## 3. How vLLM Schedules a Step

Both experiments change the scheduler's situation, so it is worth being precise
about what it does.

### 3.1 Continuous batching

vLLM runs the model in **steps**. Before each step, the scheduler chooses which
requests take part and how many tokens each contributes:

- a request that is decoding contributes one token;
- a request that is being prefilled contributes some or all of its prompt tokens.

All chosen tokens are processed in one forward pass. Requests join and leave
between steps; this is called continuous batching.

### 3.2 The token budget

`--max-num-batched-tokens` limits how many tokens one step may process.

- **Chunked prefill OFF:** a prompt must be prefilled in one step, so the budget
  must hold the longest possible prompt. vLLM raised it to 32,768 tokens in E010.
- **Chunked prefill ON:** a long prompt is split across several steps. Each step
  first schedules the running decodes, then fills the remaining budget with a
  chunk of the waiting prompt. E010 used 512 tokens; E011 used 2,048.

### 3.3 Admission limits

A waiting request is admitted only when:

- fewer than `--max-num-seqs` requests are running (64 in E010 and E011);
- the KV cache has free blocks for its prompt;
- the step's token budget has room to start its prefill.

When any of these is exhausted, requests wait. vLLM's
`vllm:num_requests_waiting` gauge counts them all; it does not say which limit
applied. In E011 both conditions showed 6 waiting requests at 8 concurrent,
because new prompts were waiting for their turn in the token budget, not for KV
memory. This is why E011 uses **peak running requests**, not waiting requests, as
its sign of a KV-capacity limit.

### 3.4 Blocks and preemption

The KV cache is divided into 16-token blocks. A request receives blocks for its
prompt when it is admitted and more blocks as it generates. vLLM does not reserve
blocks for the whole future output in advance.

If the cache runs out while running requests are still generating, the scheduler
**preempts** one: it frees that request's blocks and puts it back in the queue to
be prefilled again later. Preemption is correct but wasteful, because the prompt
is processed twice. E011's BF16 condition preempted 10 times.

### 3.5 Where the KV-cache size comes from

At startup vLLM:

1. loads the weights;
2. runs a profiling pass with the largest step the token budget allows, to measure
   peak working memory;
3. gives the rest of `--gpu-memory-utilization × total memory` to the KV cache.

Step 2 is why the token budget affects the KV cache: a larger budget reserves
more working memory. Step 1 is why quantization does: smaller weights leave more.

---

## 4. Metrics and Equations

### 4.1 TTFT and TPOT

As in earlier experiments:

```text
TTFT = time of first token − request send time
TPOT = (E2E − TTFT) / (output tokens − 1)
E2E  = time of last token − request send time
```

TPOT is an **average** per request. A single one-second freeze in a 128-token
answer adds only about 8 ms to its TPOT. That is why E010 needed a new metric.

### 4.2 Inter-token latency (ITL) and the worst gap

ITL keeps every gap between consecutive streamed tokens:

```text
gap_i = arrival time of token i+1 − arrival time of token i
```

E010 records the arrival time of every token (`chunk_times_ns`) and summarizes
gaps in three ways:

| Metric | Definition | What it shows |
| :--- | :--- | :--- |
| Pooled ITL percentiles | Percentiles over all gaps from all requests | The typical gap |
| Worst gap per request | `max(gaps)` for each request, then percentiles | How bad the worst moment of a typical response is |
| Stall count | Number of gaps above 0.5 s | How often a reader sees a freeze |

The worst gap is the metric that matches the user's experience of a "frozen"
answer.

### 4.3 Why pooled percentiles hide rare freezes

At 1 request/s, E010 measured 40 requests: 30 short ones with 127 gaps each and
10 long ones with 63 gaps each.

```text
gaps = 30 × 127 + 10 × 63 = 4,440
freezes = 20
freeze fraction = 20 / 4,440 = 0.45%
```

The freezes are less than 1% of gaps, so they sit beyond P99. Pooled P95 and P99
describe normal gaps and miss the freezes entirely. Section 7.4 shows the
consequence: pooled ITL P95 got **worse** with chunking even though every freeze
disappeared.

### 4.4 Client-versus-server stall agreement

vLLM exports its own histogram, `vllm:inter_token_latency_seconds`. E010 counts
observations above the 0.5 s bucket boundary in the measured window and compares
them with the client's stall count. Agreement (20 and 20, 89 and 89) proves the
freezes happened inside the server, not in the network or the client.

### 4.5 KV-cache capacity

KV bytes per token for Qwen2.5-7B:

```text
2 (K and V) × 28 layers × 4 KV heads × 128 dims × 2 bytes = 57,344 bytes = 56 KiB
```

Tokens that fit:

```text
KV tokens ≈ KV memory / 56 KiB, rounded down to whole 16-token blocks
BF16: 5.61 GiB → 6,561 blocks → 104,976 tokens
AWQ: 14.54 GiB → 17,016 blocks → 272,256 tokens
```

Requests of a given size that fit at once:

```text
blocks per request = ceil((prompt + output) / 16)
fit = floor(total blocks / blocks per request)

E011 capacity request: ceil((4,096 + 128) / 16) = 264 blocks
BF16: floor(6,561 / 264) = 24      AWQ: floor(17,016 / 264) = 64
```

### 4.6 Decode bandwidth estimate

```text
effective bandwidth ≈ bytes read per token / TPOT
```

E011 estimates bytes read per token as the logged weight size minus the input
embedding table (about 1.0 GiB, which is only looked up, not read in full):

```text
BF16: 13.3 GiB / 19.3 ms ≈ 740 GB/s
AWQ:   4.3 GiB /  6.7 ms ≈ 690 GB/s
```

Both are 73–79% of the RTX 3090's 936 GB/s. If two conditions run at a similar
fraction of peak bandwidth, decoding is memory-bound in both, and the speedup is
explained by the byte ratio (3.1× predicted, 2.9× measured).

### 4.7 The prefill throughput ceiling

When every request has the same long prompt, prefill alone limits request
throughput:

```text
max requests/s ≈ 1 / prefill time per request
E011: 1 / 0.85 s ≈ 1.18 requests/s
max output tokens/s ≈ 1.18 × 128 ≈ 151
```

Both E011 conditions measured 0.93–1.04 requests/s from 16 concurrent requests
up, close to this ceiling. Decoding also takes some GPU time, so the real ceiling
is somewhat lower.

### 4.8 Accuracy and its confidence interval

```text
accuracy = correct / questions
```

E011 reports a 95% **Wilson interval**, which behaves better than the simple
`p ± 1.96 × sqrt(p(1−p)/n)` when accuracy is near 0 or 1. For 1,214 of 1,319:
92.0% (90.5–93.4%).

### 4.9 Paired comparison and McNemar's test

Both models answer the same questions, so the comparison is **paired**. Each
question falls into one of four cells:

| | AWQ correct | AWQ wrong |
| :--- | ---: | ---: |
| **BF16 correct** | both correct: 1,172 | only BF16: 42 |
| **BF16 wrong** | only AWQ: 34 | both wrong: 71 |

Only the discordant cells carry information about the difference:

```text
difference = (only AWQ − only BF16) / questions = (34 − 42) / 1,319 = −0.61 points
```

**McNemar's exact test** asks: if the two models were equally good, each
discordant question would be equally likely to fall either way. How surprising is
a 42/34 split of 76? It is not surprising: p = 0.42.

Pairing is much more sensitive than comparing two independent accuracies,
because the 1,243 questions both models agree on add no noise.

---

## 5. Experimental Validity

Both experiments follow the project's isolation rule: one intended difference
between conditions, everything else verified equal.

### 5.1 Verify the live server, not the command line

E010 and E011 start vLLM with `VLLM_SERVER_DEV_MODE=1`, which enables the
`/server_info` endpoint. Before sending any request, the runner reads the live
configuration and refuses to run if it differs from the experiment config:

- E010 checks chunked-prefill state, token budget, prefix-caching state, and
  block size;
- E011 additionally checks model name, quantization method, activation dtype,
  `max_model_len`, generation-config mode, and `max_num_seqs`.

A typo in a server command, or a template that started its own vLLM, would
otherwise produce a valid-looking but meaningless comparison.

`VLLM_SERVER_DEV_MODE=1` also exposes administrative endpoints, so the servers
listen on `127.0.0.1` only.

### 5.2 Decide which side effects are confounds

Changing one setting can change others. Each experiment must decide whether such
a side effect is part of the result or a confound to remove.

| Experiment | Side effect | Decision | Why |
| :--- | :--- | :--- | :--- |
| E010 | OFF reserves more working memory, so it gets fewer KV blocks (2,936 versus 5,394 unpinned) | **Remove:** pin both to 2,800 blocks | KV capacity is not what chunking is about; 84% more cache would change queueing |
| E011 | 4-bit weights free memory, so AWQ gets more KV blocks | **Keep:** the runner refuses a pinned cache | Freeing memory for the KV cache is the main point of quantization |

The same mechanism, KV size changing with a setting, is a confound in one
experiment and the result in the other. The research question decides.

### 5.3 Check that the measurement measures what it claims

- **E010:** a streamed chunk must be one token, or a "gap" could hide several
  tokens. The runner checks that chunks per output token is exactly 1.0000.
- **E010:** client stall counts must match vLLM's own histogram.
- **E011:** speed and capacity requests use `ignore_eos`, so every request
  generates exactly its requested length. Without it, one model might stop
  earlier and appear faster. The runner checks that outputs reached their length.
- **E011:** the server's prompt-token counts must equal the client's.

### 5.4 Make the inputs provably identical

E011 compares two different model repositories. They could in principle have
different tokenizers or chat templates, which would change the prompts. Two
safeguards:

1. Before building the experiment, the tokenizer files of both repositories were
   compared and found byte-identical.
2. At run time, the runner renders and tokenizes all 1,319 GSM8K prompts before
   any stage and stores a fingerprint of the token IDs. The comparison requires
   both fingerprints to match (`ce3bde7d…`).

The GSM8K file itself is checked against its SHA-256 before every run. The
repository marks `data/` as binary in `.gitattributes`, because git's line-ending
conversion on Windows would otherwise change the file's bytes and its hash.

### 5.5 Neutralize hidden defaults

By default, vLLM applies sampling defaults from a model's
`generation_config.json`. E010's logs showed this: a 1.05 repetition penalty was
applied to every request. It was the same in both E010 conditions, so it did not
bias the comparison, but it meant the client's settings were not the whole story.

E011 starts both servers with `--generation-config vllm`, so only the client's
settings define sampling. The runner verifies this through `/server_info`.

### 5.6 Pilot before canonical

Both runners support `--pilot`, a small version of the full run:

- E010: 8 measured requests per rate.
- E011: 3 requests per speed shape, the first two concurrency levels, 32 GSM8K
  questions.

A pilot exercises every code path and every validity check in about two minutes,
so a configuration mistake costs minutes of GPU rental, not a full run.

### 5.7 Test against a fake engine first

Both experiments were developed against simulated vLLM servers before any GPU was
rented. E011's fake engine admits requests only while KV blocks are free, exposes
the same gauges and `/server_info`, and can answer GSM8K questions. The simulated
timings are assumptions, so they test the pipeline, never the conclusions.

---

## 6. E010 — Does Chunked Prefill Remove Streaming Freezes?

### Research question

> When long prompts arrive while other responses are streaming, does chunked
> prefill remove the pauses those responses suffer, and what does it cost the
> long prompts themselves?

### 6.1 The problem

E000–E009 disabled chunked prefill to keep prefill measurements simple. With it
OFF, a long prompt is prefilled in one uninterrupted step. No other request can
produce a token during that step.

E009 had already recorded the symptom: in its RAG open-loop run, vLLM's own
histogram showed 185 of 1,512 token gaps (12%) longer than 0.75 s, while a normal
decode step takes about 0.02 s.

```text
OFF:  [ long prompt: 4,096 tokens in one step ]  other responses freeze
ON:   [512 + decodes][512 + decodes][512 + decodes]...  other responses continue
```

### 6.2 What chunked prefill does

With chunking ON, the scheduler splits the long prompt into chunks that fit the
token budget left after the running decodes. Every step still produces one token
for every decoding request. The long prompt finishes over several steps instead
of one.

Chunked prefill **does not skip work.** The same prompt tokens are processed
either way. It only changes **when** they are processed relative to other
requests' decoding.

### 6.3 Controlled setup

| Setting | Value |
| :--- | :--- |
| Only intended difference | Chunked prefill OFF, or ON with a 512-token step budget |
| Traffic | Repeating pattern: 3 short requests, then 1 long request |
| Short request | 256 input tokens, 128 output tokens |
| Long request | 4,096 input tokens, 64 output tokens |
| Offered rates | 0.25, 1, and 2 requests/s, open loop |
| Requests | 4 warm-ups and 40 measured per rate |
| Prefix caching | Disabled |
| KV cache | Pinned to 2,800 blocks (44,800 tokens) in both conditions |
| Stall threshold | 0.5 s |
| SLO | TTFT P95 ≤ 2 s, E2E P95 ≤ 5 s, errors ≤ 1% |

### 6.4 Why open loop

Freezes only happen when a long prompt **arrives while** other responses are
streaming. Open-loop arrivals (E005) produce exactly that overlap at a rate the
experiment controls. A closed loop would couple arrivals to completions.

### 6.5 Why 0.25 requests/s is a control

At 0.25 requests/s, requests are four seconds apart and a request takes about
2.6 s. Nothing is running when a long prompt arrives, so nothing can be
interrupted. Chunking should change nothing for short requests here. The runner
confirms that peak in-flight requests was 1.

### 6.6 Hypotheses

1. At 1 and 2 requests/s, chunked prefill greatly reduces the worst token gap of
   short requests.
2. At 0.25 requests/s it makes little difference to short requests.
3. Long prompts get a somewhat higher TTFT, because their prefill now shares each
   step with other work.
4. Median TPOT and total throughput change little, because the total work is the
   same.
5. Pooled ITL P95 may get **worse** with chunking: one rare long pause becomes
   several moderate ones.

Hypothesis 5 is unusual: it predicts that a standard dashboard metric will point
in the wrong direction.

---

## 7. Reading the E010 Results

### 7.1 Canonical results

All 240 canonical requests succeeded, and every validity and comparability check
passed.

| Rate | Chunking | Worst pause P50 | Worst pause P95 | Gaps > 0.5 s | Short responses with a stall |
| ---: | :---: | ---: | ---: | ---: | ---: |
| 0.25 | OFF | 22 ms | 23 ms | 0 | 0 of 30 |
| 0.25 | ON | 22 ms | 23 ms | 0 | 0 of 30 |
| 1 | OFF | 901 ms | 909 ms | 20 | 20 of 30 |
| 1 | ON | 135 ms | 137 ms | 0 | 0 of 30 |
| 2 | OFF | 917 ms | 918 ms | 89 | 30 of 30 |
| 2 | ON | 150 ms | 154 ms | 0 | 0 of 30 |

### 7.2 The freeze equals the long prompt's prefill

With chunking OFF, frozen responses waited 901–918 ms. The control measured a
long request's TTFT at 913 ms: the time to prefill 4,096 tokens in one step. The
freeze is exactly one long prefill, during which no decode step could run.

The stall counts follow the traffic. At 1 request/s, each of the 10 long arrivals
found about two short responses streaming: 20 stalls. At 2 requests/s more
responses overlapped each long arrival: 89 stalls touching all 30 short responses.

### 7.3 Chunking bounds the worst pause to one step

With a 512-token budget, a long prompt took about eight steps. Each step also ran
the pending decodes, so no response waited longer than one step: 135–154 ms. **The
token budget directly sets the maximum pause.**

### 7.4 Waiting was redistributed, not removed

Total waiting above a normal 25 ms token interval, summed over short responses:

| Rate | Chunking OFF | Chunking ON |
| ---: | ---: | ---: |
| 1 | 22.2 s | 21.2 s |
| 2 | 90.8 s | 89.7 s |

The same delay was spread into many small pauses instead of a few large ones.
That is why throughput, TPOT, and E2E were unchanged:

| Rate | Throughput OFF → ON | Short TPOT P50 OFF → ON | Short E2E P50 OFF → ON |
| ---: | ---: | ---: | ---: |
| 0.25 | 0.253 → 0.253 req/s | 20.0 → 20.0 ms | 2.64 → 2.63 s |
| 1 | 0.960 → 0.961 req/s | 28.7 → 28.5 ms | 3.80 → 3.78 s |
| 2 | 1.756 → 1.755 req/s | 49.3 → 49.2 ms | 6.43 → 6.46 s |

And it is why pooled ITL P95 rose: from 24 to 93 ms at 1 request/s (+280%). With
chunking ON, 198 gaps exceeded 100 ms versus 50 OFF, but none exceeded 150 ms.
With chunking OFF, the 20 long freezes were only 0.45% of gaps, visible only in
the maximum (911 ms).

> A dashboard showing pooled P95 or P99 ITL would report that chunked prefill
> made streaming worse. Each request's worst pause, or a count of gaps above a
> threshold, describes the change correctly.

### 7.5 What chunking costs

| Rate | Short TTFT P50 OFF → ON | Long TTFT P50 OFF → ON |
| ---: | ---: | ---: |
| 0.25 | 97 → 97 ms (−0.4%) | 913 → 1,064 ms (+16.6%) |
| 1 | 163 → 168 ms (+3.2%) | 984 → 1,141 ms (+15.9%) |
| 2 | 243 → 358 ms (+47.1%) | 991 → 1,262 ms (+27.4%) |

- **Long prompts start later in every condition**, even in the control where
  nothing else runs. Eight steps instead of one adds a fixed per-step cost about
  eight times.
- **Under load, short requests that arrive behind a long prompt wait longer.** A
  chunked long prompt occupies the scheduler for 1.1–1.3 s instead of 0.9 s, and
  arriving short requests wait for its remaining chunks.

### 7.6 SLO

Both conditions passed the SLO at 0.25 and 1 request/s and failed at
2 requests/s on E2E P95 (6.97 s OFF, 7.21 s ON). Goodput differed by one request.
Chunked prefill does not rescue an overloaded server: it does not reduce work.

### 7.7 Why the KV pin mattered

Left unpinned, vLLM allocated 2,936 blocks with chunking OFF and 5,394 with it
ON. The OFF condition's 32,768-token budget made the profiling pass reserve much
more working memory. Without the pin, the ON condition would have had 84% more KV
cache, and any queueing difference could have been caused by memory rather than
chunking.

### 7.8 E010 conclusion

1. Unchunked prefill froze every streaming response for the full duration of
   each long prefill, about 0.9 s.
2. Chunking with a 512-token budget eliminated every pause longer than 0.5 s and
   capped pauses at one step, about 0.15 s.
3. It did not add capacity or reduce latency: it redistributed the same waiting.
4. The price was later first tokens, 16–27% for long prompts.

**Intuition:** chunked prefill is like a cashier who serves a customer with a
full cart in pieces, scanning a few items between each quick customer, instead of
making everyone wait. The total checkout time is the same; nobody stands frozen
for long, but the big cart finishes a little later.

---

## 8. Weight Quantization and AWQ

### 8.1 What quantization means

A BF16 weight uses 16 bits. **Weight quantization** stores each weight with fewer
bits, here 4. A 4-bit integer has only 16 possible values, so each weight is
rounded to the nearest of 16 levels.

To keep those 16 levels useful, weights are quantized in **groups**. Each group of
128 consecutive weights gets its own scale and zero point:

```text
stored:   q ∈ {0, 1, ..., 15}           (4 bits per weight)
per group: scale (16-bit), zero point z  (shared by 128 weights)
restored: w ≈ scale × (q − z)
```

Storage cost per weight:

```text
4 bits + (16-bit scale + 4-bit zero) / 128 ≈ 4.16 bits
```

That is about 3.85× smaller than BF16. The Qwen AWQ checkpoint is 5.6 GB on disk
versus 15.3 GB, a smaller ratio because the embedding table and output layer stay
in 16 bits.

### 8.2 What "activation-aware" adds

Not all weights matter equally. A small fraction of input channels carries much
larger activations, and errors in the weights multiplying those channels hurt
most. **AWQ (Activation-aware Weight Quantization)** uses activation statistics
from a calibration set to find those channels and scales them before rounding,
so the important weights lose less precision. The model is not retrained.

### 8.3 What is and is not quantized

| Part | Format in E011's AWQ condition |
| :--- | :--- |
| Linear-layer weights (attention and MLP) | 4-bit, group size 128 |
| Embedding table and output layer | 16-bit |
| Activations and arithmetic | BF16 |
| KV cache | BF16 |

AWQ is **weight-only** quantization. It shrinks what must be stored and read, but
the arithmetic still happens in 16-bit precision. That is why it helps
memory-bound decode and not compute-bound prefill. Quantizing the KV cache (for
example to FP8) is a different technique that E011 did not test.

### 8.4 Is quantization an inference optimization?

It changes the weights, so it is not purely a serving setting: the model's
answers can change. That is why E011 measures quality as carefully as speed. In
practice it is applied after training, without retraining, purely to make
inference cheaper, so it belongs among inference optimizations, with a quality
check attached.

### 8.5 How vLLM runs AWQ

In vLLM 0.30, AWQ checkpoints are detected automatically and run through a
unified `auto_awq` method. On Ampere GPUs it uses the **Marlin** kernel:

1. load packed 4-bit weights from memory (4× less traffic);
2. dequantize them to 16-bit inside the GPU's registers;
3. multiply with 16-bit tensor-core arithmetic.

The server log confirms which kernel is used:

```text
Using MarlinLinearKernel for AutoAWQMarlinLinearMethod      ← fast path
Falling back to unoptimized AWQ kernels                     ← slow path; stop
```

On the slow path, speed numbers would reflect a poor kernel, not quantization.
The E011 run instructions treated this log line as a go/no-go check.

---

## 9. E011 — What Do 4-bit Weights Change?

### Research question

> On one RTX 3090, what do 4-bit AWQ weights change compared with BF16 weights
> in KV-cache memory, single-request speed, capacity under load, and answer
> quality?

### 9.1 Controlled setup

| Setting | Both conditions |
| :--- | :--- |
| Models | `Qwen/Qwen2.5-7B-Instruct` versus `Qwen/Qwen2.5-7B-Instruct-AWQ` |
| Activation dtype | `--dtype bfloat16` |
| Scheduler | Chunked prefill, 2,048-token budget, `max_num_seqs` 64 |
| Prefix caching | Off |
| Memory budget | `gpu_memory_utilization` 0.90, `max_model_len` 8,192 |
| Sampling defaults | `--generation-config vllm` |
| KV cache | Not pinned: its size is a result |

The two server commands differ only in the model name. AWQ is detected from the
checkpoint; `--quantization` is not passed.

E011 uses chunked prefill, unlike E000–E009. E010 showed it is the better
interactive default, and it keeps the profiling pass the same size in both
conditions.

### 9.2 Three stages per condition

**Stage 1: speed, one request at a time.** 3 warm-ups and 20 measured requests per
shape:

- Decode: 256 input, 256 output tokens → TPOT.
- Prefill: 4,096 input, 16 output tokens → TTFT.

**Stage 2: capacity.** A closed-loop sweep at 1, 8, 16, 24, 32, 48, and 64
concurrent requests:

- each request has 4,096 input and 128 output tokens;
- each level measures `max(2 × concurrency, 8)` requests;
- a background poller samples running, waiting, and KV-usage gauges about once a
  second; preemptions come from counter deltas.

**Stage 3: quality.** All 1,319 GSM8K test questions:

- rendered with the model's chat template plus "Please reason step by step, and
  put your final answer within `\boxed{}`.";
- greedy decoding (temperature 0), up to 1,024 tokens, 64 at a time;
- scored by exact numeric match of the last number in the last `\boxed{}`, with
  the last number in the text as a fallback.

### 9.3 Why GSM8K

GSM8K (Cobbe et al., 2021, MIT license) is OpenAI's grade-school math benchmark.
Its test split has 1,319 word problems with integer answers. It is a good probe of
quantization damage:

- multi-step arithmetic reasoning is sensitive to small errors;
- answers are numbers, so scoring is exact and automatic;
- 1,319 questions give a ±1.5-point confidence interval at about 92% accuracy.

A 250-question subset would have widened that to about ±3.4 points, too coarse to
detect a 2-point drop. The full set was kept for that reason.

### 9.4 Hypotheses

1. AWQ leaves roughly three times as many KV-cache tokens.
2. AWQ decodes faster at concurrency 1. Prefill is equal or slower.
3. Under load, BF16 stops admitting requests near the number that fits in its KV
   cache; AWQ keeps admitting to a much higher concurrency.
4. GSM8K accuracy drops by less than about 2 points.

---

## 10. Reading the E011 Results: Memory and Speed

All requests succeeded, and every validity and comparability check passed.

### 10.1 Memory

| | BF16 | AWQ | Change |
| :--- | ---: | ---: | ---: |
| Weights in GPU memory | 14.29 GiB | 5.29 GiB | −9.00 GiB |
| Memory given to the KV cache | 5.61 GiB | 14.54 GiB | +8.93 GiB |
| KV-cache tokens | 104,976 | 272,256 | ×2.59 |
| 4,224-token requests that fit | 24 | 64 | |

Almost all of the freed memory went to the KV cache. Hypothesis 1 predicted 3×
and the result was 2.6×: the KV cache grew by the **freed amount**, not in
proportion to the weights. The working memory, CUDA graphs, and the 16-bit
embedding and output layers stay the same.

```text
KV ratio = (5.61 + 8.93) / 5.61 = 2.59
```

### 10.2 Single-request speed

| Measure | BF16 | AWQ | Change |
| :--- | ---: | ---: | ---: |
| TPOT P50 (256 in / 256 out) | 19.3 ms | 6.7 ms | −65.3% |
| Output tokens per second | 51.8 | 149.5 | ×2.89 |
| TTFT P50 (4,096-token prompt) | 850 ms | 851 ms | +0.1% |

Section 2 predicts this pattern exactly:

- **Decode is memory-bound.** About 3.1× fewer bytes per token gave 2.9× faster
  decoding, both conditions running at a similar fraction of peak bandwidth.
- **Prefill is compute-bound.** Marlin performs the same 16-bit arithmetic, so the
  time did not change. The feared dequantization slowdown did not appear; Marlin
  hides it inside the multiplication.

---

## 11. Reading the E011 Results: Capacity Under Load

### 11.1 Results

| Concurrent | Output tok/s BF16 → AWQ | Peak running BF16 → AWQ | TTFT P50 BF16 → AWQ | TPOT P50 BF16 → AWQ | E2E P50 BF16 → AWQ | Preemptions BF16 → AWQ |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 38 → 74 | 1 → 1 | 0.86 → 0.85 s | 20 → 7 ms | 3.4 → 1.7 s | 0 → 0 |
| 8 | 108 → 130 | 8 → 8 | 2.1 → 2.9 s | 57 → 39 ms | 9.4 → 7.8 s | 0 → 0 |
| 16 | 121 → 133 | 16 → 16 | 2.2 → 2.6 s | 113 → 99 ms | 16.6 → 15.2 s | 0 → 0 |
| 24 | 125 → 131 | 24 → 24 | 2.3 → 2.3 s | 170 → 162 ms | 24.1 → 23.2 s | 0 → 0 |
| 32 | 120 → 129 | 25 → 32 | 9.3 → 2.4 s | 184 → 223 ms | 32.5 → 31.2 s | 2 → 0 |
| 48 | 120 → 124 | 25 → 48 | 27.6 → 3.1 s | 188 → 354 ms | 48.4 → 48.8 s | 3 → 0 |
| 64 | 119 → 119 | 25 → 64 | 42.4 → 3.8 s | 188 → 488 ms | 66.1 → 67.3 s | 5 → 0 |

### 11.2 BF16 hit its KV limit; AWQ did not

BF16's peak running requests followed the offered concurrency to 24, then stayed
at 25. Its 6,561 blocks hold 25 prompts of 256 blocks (6,400 blocks) but not 25
complete requests of 264 blocks. vLLM admits on the prompt and allocates
generation blocks later (section 3.4), so it admitted a 25th request, ran out of
blocks during generation, and preempted: 2, 3, and 5 times at 32, 48, and 64.

AWQ ran exactly the offered concurrency at every level, up to 64, with no
preemptions. Its KV usage reached 97% only at 64, matching its computed fit.
Hypothesis 3 is confirmed.

### 11.3 More admission did not mean more throughput

This is the result nobody hypothesized. From 16 concurrent requests up, both
conditions completed 0.93–1.04 requests per second, and output throughput differed
by only 1–10%.

The reason is section 4.7. Each request carried a 4,096-token prompt costing about
0.85 s of compute in **both** conditions. Prefill limited both servers to about
1.2 requests per second, no matter how many requests they held. The 128 output
tokens were a small share of the work, so faster decoding barely mattered.

### 11.4 Where the waiting went

Total work was the same, so admitting more requests only moved the waiting:

```text
BF16 at 64:  25 running, 39 queued
             long wait for first token (TTFT P50 42 s)
             then fast streaming (188 ms/token)

AWQ at 64:   64 running, none queued for memory
             early first token (TTFT P50 3.8 s)
             then slow streaming (488 ms/token): 64 decodes share every step

E2E P50:     66 s versus 67 s — the same
```

For a prompt-heavy workload, extra KV capacity changes the **shape** of a
request's latency, not its total.

### 11.5 Reading closed-loop TTFT carefully

TTFT P95 was nearly identical in both conditions (56–60 s at 64). The closed loop
starts each level by sending all its requests at once. Their prompts are read one
after another at about 0.85 s each, so the last of 64 starts after about 54 s
regardless of memory.

TTFT P50 mixes that initial burst with later requests that arrive one at a time.
It describes the test procedure more than any user-facing behavior. Use E005-style
open-loop tests for user-facing TTFT under load.

### 11.6 Where AWQ does add throughput

The GSM8K stage had the opposite shape: about 105 prompt tokens and 293 output
tokens per question, 64 at a time.

| | BF16 | AWQ |
| :--- | ---: | ---: |
| Stage wall time | 192.5 s | 150.2 s |
| Output tokens per second | 2,002 | 2,592 (+29%) |

Both conditions could hold all 64 requests (each needs at most about 1,250
tokens), so this gain came from faster decoding, not from admitting more. It is
smaller than the 2.9× at concurrency 1 because batching makes decode less
memory-bound (section 2.4).

This stage was designed for quality, not throughput: it ran once, and answer
lengths differed slightly. A controlled decode-heavy capacity sweep would be
needed to measure AWQ's throughput gain under load properly, including the regime
where BF16 runs out of KV cache and AWQ does not.

---

## 12. Reading the E011 Results: Quality

### 12.1 Results

| | BF16 | AWQ |
| :--- | ---: | ---: |
| Correct | 1,214 of 1,319 | 1,206 of 1,319 |
| Accuracy (95% Wilson) | 92.0% (90.5–93.4%) | 91.4% (89.8–92.8%) |
| Truncated at 1,024 tokens | 0 | 0 |
| Answers with `\boxed{}` | 1,319 | 1,319 |
| Mean answer length | 292 tokens | 295 tokens |

Paired: 1,172 both correct, 42 only BF16, 34 only AWQ, 71 both wrong. Difference
−0.6 points (95% CI −1.9 to +0.7), McNemar p = 0.42.

### 12.2 What the interval says

The interval excludes drops larger than 1.9 points. Hypothesis 4, a drop of less
than about 2 points, is confirmed. The measured drop is not statistically
distinguishable from zero.

Every answer had a box and none hit the token limit, so no score depended on the
fallback extraction or on truncation.

### 12.3 Different text, same answers

Only 5 of 1,319 outputs were byte-identical between conditions, but 92.4% reached
the same final answer. Quantization changes the wording almost everywhere, while
the reasoning usually arrives at the same place.

### 12.4 Not every disagreement is quantization

Greedy decoding in vLLM is not perfectly deterministic: different batch
compositions change floating-point rounding, which can tip a token choice.

The pilot and the full run both answered questions 0–31 with different batching.
That gives a small natural experiment:

| Comparison on questions 0–31 | Answers that changed correctness | Identical outputs |
| :--- | ---: | ---: |
| BF16 pilot versus BF16 full | 1 of 32 | 18 of 32 |
| AWQ pilot versus AWQ full | 1 of 32 | 12 of 32 |
| BF16 full versus AWQ full | 2 of 32 | 0 of 32 |

Thirty-two questions are too few for a precise estimate, but they suggest that a
substantial part of the 76 discordant questions would also differ between two
BF16 runs. The quality difference attributable to quantization is, if anything,
smaller than the measured 0.6 points.

---

## 13. The Complete E010–E011 Story

```text
E010
Long prompts in one step freeze every streaming response.
Chunked prefill caps pauses at one step.
Total work is unchanged, so throughput and E2E are unchanged.
        ↓
E011 memory and speed
4-bit weights free 9 GiB → 2.6× KV cache.
Decode (memory-bound) is 2.9× faster; prefill (compute-bound) is unchanged.
        ↓
E011 capacity
BF16 stops admitting at its KV limit; AWQ runs all 64.
But prompt-heavy work is limited by prefill compute, so throughput is unchanged.
        ↓
E011 decode-heavy and quality
Generation-heavy work runs 30% faster at 64 requests.
GSM8K accuracy is unchanged within noise.
```

The central conclusion is not "chunking makes serving faster" or "quantization
makes serving faster." It is:

> Identify the bottleneck first. Chunked prefill fixes **when** prefill blocks
> decoding, not how much work there is. Weight quantization fixes **memory**:
> decode speed and KV capacity, not prompt-processing compute. An optimization
> that targets a resource the workload is not limited by changes the shape of
> latency, not its total.

---

## 14. Code Walkthrough: Configuration to Evidence

### 14.1 Token timing (E010)

[`src/inference_os/runner/benchmark.py`](../src/inference_os/runner/benchmark.py)
accepts `record_chunk_times`. When enabled, the streaming client stores the arrival
time of every chunk in `RequestMeasurement.chunk_times_ns`.

[`src/inference_os/metrics/request.py`](../src/inference_os/metrics/request.py)
derives `inter_token_gaps_seconds` from those times.

[`src/inference_os/metrics/itl.py`](../src/inference_os/metrics/itl.py) defines
`summarize_itl()`, which returns an `ITLSummary`:

- `gap_stats`: pooled statistics over all gaps;
- `worst_gap_stats`: one worst gap per request;
- `stall_count` and `stalled_requests` above the threshold;
- `gaps_above_edge`: counts above ten fixed edges from 25 ms to 2.5 s, so no
  conclusion rests on one chosen threshold;
- `chunks_per_output_token`: the one-chunk-one-token check.

### 14.2 Server-side histograms (E010)

[`src/inference_os/telemetry/vllm_metrics.py`](../src/inference_os/telemetry/vllm_metrics.py)
parses Prometheus histograms. `histogram_count_above()` reads the cumulative
bucket count at a boundary, and `compute_histogram_count_above_delta()` subtracts
the before-snapshot from the after-snapshot to count server-observed stalls in the
measured window.

### 14.3 Live server configuration (E010, E011)

[`src/inference_os/telemetry/vllm_server.py`](../src/inference_os/telemetry/vllm_server.py):

- `fetch_vllm_server_info()` reads `/server_info?config_format=json` and explains
  that `VLLM_SERVER_DEV_MODE=1` is needed if the endpoint is missing;
- `parse_scheduler_config()` and `validate_scheduler_server_config()` check
  chunked prefill, token budget, and `max_num_seqs`;
- `parse_model_config()` and `validate_model_server_config()` check model,
  quantization, activation dtype (normalizing `torch.bfloat16` to `bfloat16`),
  `max_model_len`, and generation-config mode.

### 14.4 Gauge polling (E011)

`VLLMGaugePoller` in
[`vllm_metrics.py`](../src/inference_os/telemetry/vllm_metrics.py) samples
`/metrics` about once a second during each capacity level. It records running
requests, waiting requests, and KV-cache usage, and returns a `VLLMGaugeSummary`
with peaks, means, sample count, and failed polls. The runner starts it after
warm-up through the benchmark's `after_warmup_hook` and stops it in a `finally`
block, so a failed level still releases its poller.

### 14.5 Fixed-length requests (E011)

[`src/inference_os/config.py`](../src/inference_os/config.py) adds
`ignore_eos` to `BenchmarkConfig`. The vLLM backend sends `"ignore_eos": true`
only when it is set, so request bodies of earlier experiments are unchanged.

### 14.6 GSM8K workload and scoring (E011)

- [`src/inference_os/workloads/gsm8k.py`](../src/inference_os/workloads/gsm8k.py):
  `load_gsm8k()` verifies the SHA-256 and parses each gold answer after `####`;
  `render_gsm8k_prompt()` builds the chat prompt.
- [`src/inference_os/workloads/hf_tokenizer.py`](../src/inference_os/workloads/hf_tokenizer.py):
  `apply_chat_template()` renders the model's own template (this requires
  `jinja2`, which E011 added as a dependency).
- [`src/inference_os/backends/vllm.py`](../src/inference_os/backends/vllm.py):
  `vllm_complete()` sends a non-streaming completion and returns a
  `CompletionResult` with text, finish reason, and token counts.
- [`src/inference_os/metrics/accuracy.py`](../src/inference_os/metrics/accuracy.py):
  `extract_final_answer()` (last number in the last box, handling nested braces),
  `normalize_number()`, `wilson_interval()`, `mcnemar_exact_p()`, and
  `compare_paired_accuracy()`.

### 14.7 Experiment orchestrators

- [`run_e010.py`](../experiments/E010-chunked-prefill/run_e010.py) runs three
  open-loop rates per condition, computes per-class ITL summaries and server stall
  counts, and compares OFF with ON, requiring equal KV block counts.
- [`run_e011.py`](../experiments/E011-awq-quantization/run_e011.py):
  - `load_e011_config()` reads a strict YAML with `server`, `speed`, `capacity`,
    and `quality` sections and rejects unknown keys;
  - `execute_e011_condition()` verifies the dataset and server, calls
    `prepare_quality_prompts()` before any stage, then runs speed, capacity, and
    quality, and writes `e011_condition.json`;
  - `summarize_e011_runs()` requires one condition of each kind, runs ten
    comparability checks, computes paired quality, and writes plots.

### 14.8 Reports and plots

[`src/inference_os/reports/plots.py`](../src/inference_os/reports/plots.py):

- `generate_e010_plots()`: worst gap versus rate, gap distribution, TTFT by
  prompt class, throughput and goodput;
- `generate_e011_plots()`: KV-cache capacity, single-request speed, a 2×2 capacity
  panel (throughput, TTFT P95, TPOT P50, peak running with a "requests sent"
  reference line), and GSM8K accuracy with discordant counts.

---

## 15. Artifact Walkthrough and Run Auditing

### 15.1 E010 condition directory

| Artifact | What to verify |
| :--- | :--- |
| `e010_condition.json` | Verified scheduler settings, mechanism checks, all three rates |
| `rate_<r>/E010_<id>/requests.jsonl` | Per-request timings, including `chunk_times_ns` |
| `rate_<r>/E010_<id>/in_flight.jsonl` | Open-loop in-flight timeline |
| `cache_metrics_before/after.prom` | Raw vLLM metrics, including the ITL histogram |
| `server_cache_config.json` | Live KV block count (must be 2,800) |

### 15.2 E011 condition directory

| Artifact | What to verify |
| :--- | :--- |
| `e011_condition.json` | Live model, scheduler and cache configuration, memory, all stage results, mechanism checks |
| `speed_decode/`, `speed_prefill/` | Standard benchmark artifacts for each speed shape |
| `capacity_c<N>/E011_<id>/summary.json` | Latency, throughput, and the `e011` block with gauge peaks and preemptions |
| `capacity_c<N>/.../cache_metrics_*.prom` | Raw metrics before and after each level |
| `quality/gsm8k_results.jsonl` | Every question: gold, prediction, extraction method, correctness, finish reason, token counts, full output |

### 15.3 Audit procedure

1. **Identify the run.** Check experiment ID, condition, and `pilot` flag.
2. **Verify environment.** `environment.json` should show the merged commit with a
   clean tree, the RTX 3090, and vLLM 0.30.0.
3. **Verify the live server.** Compare `server_model_config`,
   `server_scheduler_config`, and `server_cache_config` with the YAML config. For
   E011, also read the server log in `runs/E011_session_20261222/` for the Marlin
   line.
4. **Check completeness.** Count successes; for GSM8K, count 1,319 unique indices
   and zero errors.
5. **Recompute a mechanism.** E010: count gaps above 0.5 s from `chunk_times_ns`
   and compare with the histogram delta. E011: compute
   `floor(num_gpu_blocks / 264)` and compare with peak running.
6. **Recompute a result.** E011: recount correct answers from the JSONL and
   recompute the four paired cells.
7. **Regenerate the comparison.** Run `--summarize` on the two canonical
   directories with `--output-dir` pointing elsewhere; the new summary should be
   identical to the published one. For E011 it is.

### 15.4 Published result locations

- [E010 report](../outputs/e010_chunked_prefill/e010_report.md)
- [E011 report](../outputs/e011_awq_quantization/e011_report.md)
- Raw runs, comparisons, and session logs are under [`runs/`](../runs/).

---

## 16. Applied Design Guidance

### 16.1 Interactive streaming with mixed prompt lengths

Enable chunked prefill. Without it, every long prompt freezes every streaming
response for its whole prefill. Choose the token budget deliberately:

- smaller budget → shorter maximum pause, slower long-prompt TTFT;
- larger budget → faster long prompts, longer pauses.

E010 measured one point (512 tokens). The worst pause roughly equals one step at
that budget.

### 16.2 Monitoring streaming quality

Do not alert on pooled ITL percentiles alone. Track each request's worst gap, or
count gaps above a threshold such as 0.5 s. E010 showed pooled P95 rising +280%
for a change that removed every freeze.

### 16.3 Memory-limited serving on a small GPU

If requests queue because the KV cache is full, or decode latency matters, 4-bit
weight quantization is close to a free improvement on a 24 GB GPU: 2.6× KV
capacity and 2.9× faster single-request decoding, with no significant GSM8K loss.
Verify the fast kernel is in use.

### 16.4 Prompt-heavy, throughput-bound serving

Quantization will not help much when long prompts dominate: prefill is
compute-bound. Options that do help:

- prefix caching, if prompts share a prefix (E007–E009);
- more compute (a faster GPU, or more GPUs);
- shorter prompts.

### 16.5 Validate quality on your own task

E011 measured arithmetic reasoning. Coding, retrieval, multilingual, and
long-context tasks can degrade differently. Use a paired comparison on your own
evaluation set, and estimate run-to-run noise by repeating the baseline.

### 16.6 Decide with the bottleneck table

| Symptom | Likely bottleneck | First optimization to try |
| :--- | :--- | :--- |
| Streaming freezes when long prompts arrive | Prefill blocking decode | Chunked prefill |
| High TTFT with repeated system prompts or documents | Repeated prefill | Prefix caching |
| Requests queue with KV usage near 100% | KV capacity | Weight quantization (or KV quantization) |
| Slow per-token streaming at low load | Memory-bound decode | Weight quantization |
| Throughput flat as concurrency rises, prompts long | Prefill compute | More compute or prefix reuse; not quantization |

---

## 17. Operating the Experiments

### 17.1 Server commands

E010 OFF and ON differ only in the chunking flags; both pin
`--num-gpu-blocks-override 2800`:

```bash
VLLM_SERVER_DEV_MODE=1 vllm serve Qwen/Qwen2.5-7B-Instruct \
  --host 127.0.0.1 --port 18000 --dtype bfloat16 \
  --max-num-seqs 64 --gpu-memory-utilization 0.90 \
  --num-gpu-blocks-override 2800 --no-enable-prefix-caching \
  --no-enable-chunked-prefill          # OFF
# ON: --enable-chunked-prefill --max-num-batched-tokens 512
```

E011 BF16 and AWQ differ only in the model name, and do **not** pin the KV cache:

```bash
VLLM_SERVER_DEV_MODE=1 vllm serve Qwen/Qwen2.5-7B-Instruct \
  --host 127.0.0.1 --port 18000 --dtype bfloat16 \
  --max-model-len 8192 --max-num-seqs 64 --gpu-memory-utilization 0.90 \
  --no-enable-prefix-caching --enable-chunked-prefill \
  --max-num-batched-tokens 2048 --generation-config vllm
# AWQ: Qwen/Qwen2.5-7B-Instruct-AWQ, no --quantization flag
```

### 17.2 Run workflow

1. Start one server; wait for `/health`.
2. Run the pilot; continue only if `Success: True` and `Mechanism valid: True`.
3. Run the canonical condition.
4. Stop the server, confirm GPU memory is free, start the other condition.
5. Repeat the pilot and canonical run.
6. Run `--summarize` on the two canonical directories; expect `SUCCESS`.
7. Pack runs, server logs, `pip freeze`, and `nvidia-smi`; download with `scp`;
   destroy the instance only after the archive lists correctly on your PC.

### 17.3 Time and cost

E011 took about 19 minutes for the full BF16 run and 12 minutes for AWQ, plus
about 2 minutes per pilot and the model downloads. GSM8K took 193 s (BF16) and
150 s (AWQ) of that.

### 17.4 Failure diagnosis

| Symptom | Cause | Fix |
| :--- | :--- | :--- |
| `does not expose /server_info` | `VLLM_SERVER_DEV_MODE=1` missing | Restart with it |
| `state does not match` (E010) | Wrong server for the config | Start the matching server |
| `live vLLM model ...` or `quantization ...` (E011) | Wrong model running | Start the matching server |
| Pinned-cache error (E011) | `--num-gpu-blocks-override` passed | Remove it |
| GSM8K hash mismatch | Dataset file changed (for example, line endings) | Restore the committed file |
| `Falling back to unoptimized AWQ kernels` | Fast kernel unavailable | Stop; speed results would be invalid |
| Server out of memory at startup | Budget too tight | Lower `--gpu-memory-utilization` equally in both conditions |

---

## 18. Common Interpretation Mistakes

### Mistake 1: "Chunked prefill makes serving faster"

It makes streaming **smoother**. Total waiting, throughput, TPOT, and E2E were
unchanged in E010, and long prompts started 16–27% later.

### Mistake 2: "Pooled ITL P95 rose, so chunking made streaming worse"

Pooled percentiles hide rare freezes beyond P99. Use worst gap per request or
stall counts.

### Mistake 3: "TPOT would have shown the freezes"

TPOT averages all gaps in a request. A 0.9 s freeze in 128 tokens adds about 7 ms.

### Mistake 4: "The KV cache should always be pinned for fairness"

Pin it when its size is a confound (E010). Do not pin it when its size is the
effect under study (E011).

### Mistake 5: "4-bit weights are 4× smaller, so the KV cache grows 4×"

The KV cache grows by the freed memory, not in proportion to the weights. E011:
9 GiB freed, 2.6× KV cache.

### Mistake 6: "Quantization speeds up everything"

It speeds up memory-bound decode. Prefill, which is compute-bound, was unchanged.

### Mistake 7: "More running requests means more throughput"

Only if the GPU is not already saturated. In E011's prompt-heavy capacity stage,
AWQ ran 64 requests instead of 25 at the same throughput and E2E.

### Mistake 8: "Waiting requests mean the KV cache is full"

vLLM's waiting gauge counts requests held back by any limit, including the token
budget. E011 saw 6 waiting at 8 concurrent with KV usage at 12–32%. Peak running
requests reveals a KV limit.

### Mistake 9: "AWQ lowered TTFT P50 from 42 s to 3.8 s, so users get answers sooner"

They get the **first token** sooner but stream more slowly; E2E was the same. And
closed-loop TTFT P50 reflects the test's initial burst.

### Mistake 10: "92.0% versus 91.4% shows quantization hurts accuracy"

The difference is −0.6 points with a 95% interval of −1.9 to +0.7 and p = 0.42.
Repeated runs of the same model also flip answers.

### Mistake 11: "Outputs differ, so quality changed"

Only 0.4% of outputs were identical, but 92.4% of final answers matched. Wording
changes are not errors.

### Mistake 12: "Greedy decoding is deterministic, so any change is the model's fault"

Batching changes floating-point rounding. The same model changed correctness on
1 of 32 questions between two runs.

---

## 19. Limitations and Follow-Up Experiments

### 19.1 Limitations

- **One model, one GPU, one vLLM version** in both experiments.
- **E010:** one token budget (512), one traffic mix, one repetition. The
  budget-versus-pause tradeoff is not mapped.
- **E011:** one quantization method (AWQ, 4 bits, group size 128, Marlin). GPTQ,
  FP8 weights, and KV-cache quantization are untested.
- **E011 capacity stage:** prompt-heavy and closed-loop only. It shows where
  admission saturates, not throughput under decode-heavy or random-arrival load.
- **E011 quality:** one benchmark, one run; run-to-run noise estimated from only 32
  questions.

### 19.2 Follow-up experiments

1. **Decode-heavy AWQ capacity sweep (E011b).** Short prompts, long outputs, at
   concurrency beyond BF16's KV fit. This is where AWQ's larger cache should raise
   throughput, not just move latency.
2. **Token-budget sweep for chunked prefill.** 256, 512, 1,024, 2,048 tokens:
   worst pause versus long-prompt TTFT.
3. **FP8 KV-cache quantization.** Shrinks the KV cache directly, about 2× more
   tokens without touching the weights; requires checking support on Ampere.
4. **Speculative decoding.** A latency optimization that spends spare compute; its
   benefit should shrink as load rises.
5. **Repeated quality runs.** Two runs of each condition would measure batching
   noise directly.

---

## 20. Interview-Ready Explanations

### "What is chunked prefill?"

It splits a long prompt's prefill into chunks that fit the step's token budget,
so running requests keep decoding between chunks. Without it, a long prompt
occupies one step and freezes every streaming response. It does not reduce the
work, so it improves smoothness, not throughput.

### "How did you show chunked prefill worked?"

E010 sent a mix of short and long requests at three open-loop rates with chunking
OFF and ON, pinning the KV cache so memory could not differ. Every freeze above
0.5 s disappeared at 1 and 2 requests/s, the worst pause per short response fell
85% at 1 request/s, and the client's stall counts matched vLLM's own histogram
exactly. A low-rate control with no overlap showed no change.

### "What did chunked prefill cost?"

Long prompts started 16–27% later, and at high load short requests arriving behind
a long prompt waited longer for their first token. Throughput and E2E were
unchanged.

### "Why didn't you report pooled ITL P95?"

It pointed the wrong way: it rose 280% with chunking, because many moderate pauses
replaced a few huge ones that were too rare to reach P99. Worst gap per request
captures what a user sees.

### "What is AWQ and why does it help?"

AWQ is activation-aware 4-bit weight quantization: groups of 128 weights share a
scale and zero point, and channels that see large activations are protected. It
shrinks the weights about 3×. Decode is memory-bound, so it became 2.9× faster,
and the freed 9 GiB became KV cache, 2.6× more.

### "Why didn't prefill get faster?"

Prefill reuses each weight for thousands of tokens, so it is limited by
arithmetic, not memory traffic. AWQ still computes in 16-bit precision, so prefill
time was the same: 850 versus 851 ms.

### "Did AWQ increase capacity?"

It raised admission: 64 concurrent long requests instead of 25, with no
preemptions. But with 4,096-token prompts, prefill compute limited both
conditions to about 1 request/s, so throughput and E2E were unchanged. On the
generation-heavy GSM8K stage, AWQ was 30% faster.

### "How do you know quality didn't drop?"

All 1,319 GSM8K questions, greedy decoding, paired by question: 92.0% versus 91.4%,
difference −0.6 points (95% CI −1.9 to +0.7), McNemar p = 0.42. A pilot-versus-full
comparison suggested a substantial part of the disagreement is batching noise.

### "When would you not use quantization?"

When quality on the target task degrades measurably, when the workload is
prompt-heavy and compute-bound, or when memory is not a constraint and the fast
kernel is unavailable.

---

## 21. Exercises

### Exercise 1: Chunk count

A 4,096-token prompt arrives while 3 requests are decoding. The token budget is
512, and each step schedules the 3 decode tokens first. How many steps does the
prefill take?

### Exercise 2: Hidden freezes

At 2 requests/s, E010's 40 requests produced 4,440 gaps, 89 of them above 0.5 s.
Can pooled ITL P99 show these freezes? What about P95?

### Exercise 3: TPOT blindness

A 128-token response has 126 gaps of 20 ms and one gap of 900 ms. Compute its
TPOT and its worst gap.

### Exercise 4: Pin or not

You are comparing two attention kernels, and one reserves 1 GiB more working
memory than the other. Should you pin the KV cache? Explain.

### Exercise 5: KV tokens

A server leaves 10.0 GiB for the KV cache of Qwen2.5-7B (56 KiB per token, 16-token
blocks). How many blocks and tokens does it have, and how many 2,048-in /
512-out requests fit at once?

### Exercise 6: Decode speed estimate

A model's weights, excluding the embedding table, are 7.0 GB in 16-bit. The GPU
sustains about 750 GB/s for decoding. Estimate single-request TPOT in BF16 and
with 4-bit weights (assume 4.2 bits per weight on average).

### Exercise 7: Prefill ceiling

Every request has an 8,192-token prompt that takes 1.9 s to prefill, and 64 output
tokens. Estimate the maximum request throughput and output-token throughput.
Would quantizing the weights raise it much?

### Exercise 8: Paired test

Two models answer 500 questions. Model A only is correct on 30; model B only on
10. Compute the accuracy difference. Is a paired test needed, and what would you
expect it to say?

### Exercise 9: Kernel check

The AWQ server log says `Falling back to unoptimized AWQ kernels`, and the run
shows AWQ decoding slower than BF16. What can you conclude about 4-bit
quantization?

### Exercise 10: Choose the optimization

For each workload, choose the most promising optimization and explain:

1. A chat app streams answers; users complain that answers freeze when someone
   uploads a long document.
2. A batch job summarizes unique 6,000-token documents into 100-token summaries
   and is throughput-bound.
3. A coding assistant generates 800-token answers for many concurrent users on a
   24 GB GPU, and KV usage sits near 100%.

---

## 22. Exercise Solutions

### Solution 1

Each step has `512 − 3 = 509` tokens of budget for the prompt:

```text
steps = ceil(4,096 / 509) = ceil(8.05) = 9
```

The three decoding requests keep producing a token every step, so their longest
pause is one step, not the whole prefill.

### Solution 2

```text
89 / 4,440 = 2.0% of gaps
```

P99 lies within the top 1% of gaps, so it falls on a freeze: P99 can show them.
P95 covers the top 5% boundary, which falls among normal gaps, so it cannot. At
1 request/s, 20 freezes were only 0.45% of gaps, beyond even P99.

### Solution 3

```text
TPOT = (126 × 20 + 900) / 127 = 3,420 / 127 ≈ 26.9 ms
worst gap = 900 ms
```

The freeze raises TPOT by only about 7 ms over a normal 20 ms, but the reader sees
a 0.9 s stop.

### Solution 4

Yes. The research question is about the kernels' speed, and 1 GiB of KV memory is
about 18,700 tokens of Qwen2.5-7B cache. A different KV size could change
queueing and look like a kernel effect. If the kernel's memory saving were the
point of the study, you would not pin.

### Solution 5

```text
tokens ≈ 10.0 × 1,073,741,824 / 57,344 ≈ 187,245
blocks = floor(187,245 / 16) = 11,702      tokens = 11,702 × 16 = 187,232
blocks per request = ceil(2,560 / 16) = 160
fit = floor(11,702 / 160) = 73
```

### Solution 6

```text
BF16: 7.0 GB / 750 GB/s ≈ 9.3 ms per token
4-bit: 7.0 × 4.2/16 ≈ 1.84 GB → 1.84 / 750 ≈ 2.5 ms per token
```

In practice the 16-bit embedding and output layers, the KV cache, and kernel
overheads make the real 4-bit speedup smaller than this 3.8×. E011 measured 2.9×.

### Solution 7

```text
max requests/s ≈ 1 / 1.9 ≈ 0.53
max output tokens/s ≈ 0.53 × 64 ≈ 34
```

Quantizing weights would barely raise it, because prefill is compute-bound and
AWQ computes in 16-bit precision. E011 measured identical prefill times.

### Solution 8

```text
difference = (10 − 30) / 500 = −4.0 points for B relative to A
```

Yes: both models answered the same questions, so a paired test is appropriate.
McNemar asks whether a 30/10 split of 40 discordant questions is plausible if both
were equal. It is not: the exact two-sided p-value is about 0.002, so the
difference is significant.

### Solution 9

Nothing about 4-bit quantization itself. The run measured an unoptimized kernel.
Stop, find out why Marlin was unavailable (GPU capability, vLLM version, dtype),
and rerun with the fast kernel before drawing conclusions.

### Solution 10

1. **Chunked prefill.** The freeze is a long prefill blocking decode steps. It will
   smooth streaming but delay the long document's first token.
2. **Neither chunking nor quantization will help much.** The work is prefill
   compute on unique prompts, so prefix caching does not apply either. More or
   faster compute is the lever; quantization helps only the small decode share.
3. **Weight quantization.** Long outputs make decode dominant, and KV capacity is
   the limit. AWQ frees memory for more concurrent requests and speeds up decode.
   Verify coding quality on a paired evaluation first.

---

## 23. Glossary

**Activation-aware Weight Quantization (AWQ):** 4-bit weight-only quantization that
protects weight channels multiplying large activations, using calibration data.

**Admission:** The scheduler's decision to move a waiting request into the running
batch.

**Arithmetic intensity:** Arithmetic performed per byte read from memory. Low for
single-request decode, high for prefill.

**Chunked prefill:** Splitting a prompt's prefill across several steps so running
requests keep decoding.

**Compute-bound:** Limited by arithmetic throughput; smaller weights do not help.

**Continuous batching:** Adding and removing requests between model steps instead
of waiting for a batch to finish.

**Discordant pair:** A question one model answers correctly and the other does not.

**Group size:** Number of consecutive weights sharing one quantization scale and
zero point (128 in E011).

**Inter-token latency (ITL):** The time between consecutive streamed tokens.

**Marlin:** A GPU kernel that multiplies 16-bit activations by 4-bit weights,
dequantizing in registers.

**McNemar's test:** A paired test that compares the two discordant counts.

**Memory-bound:** Limited by memory bandwidth; smaller weights help in proportion.

**Preemption:** Freeing a running request's KV blocks when the cache runs out and
recomputing it later.

**Stall:** A token gap above a threshold (0.5 s in E010).

**Token budget:** `max_num_batched_tokens`, the maximum tokens one step processes.

**Weight-only quantization:** Storing weights in fewer bits while computing in 16
bits.

**Wilson interval:** A confidence interval for a proportion that stays accurate near
0 and 1.

**Worst gap:** The longest inter-token gap within one response.

---

## 24. Final Mental Model

Remember E010–E011 as four questions:

```text
1. Phase
   Is the workload limited by prefill (compute) or decode (memory)?

2. Resource
   Is the limit arithmetic, memory bandwidth, KV capacity, or scheduling order?

3. Mechanism
   Does the optimization target that resource, and did the evidence show the
   mechanism (no freezes; Marlin kernel; more KV blocks; higher peak running)?

4. Outcome
   Did the user-facing metric improve, or did latency only change shape?
```

Then remember the experiment pair:

```text
E010: reorder work → smoother streaming, same total work
E011: shrink weights → more KV and faster decode, same prefill, same quality
```

And the practical rule:

> Find the bottleneck before choosing the optimization. Chunk prefill to stop
> long prompts from freezing streams; quantize weights when memory limits decode
> speed or concurrency; and never accept a speedup without checking that quality
> and the user-facing latency actually held.
