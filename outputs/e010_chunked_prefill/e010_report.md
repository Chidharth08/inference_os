# E010 Chunked Prefill OFF versus ON — Validation Report

## Executive Summary

E010 sent mixed traffic to vLLM: three short requests (256 input tokens, 128
output tokens), then one long request (4,096 input tokens, 64 output tokens),
repeated. It compared chunked prefill OFF with chunked prefill ON at a 512-token
step budget, at 0.25, 1, and 2 requests/s. All 240 canonical requests succeeded,
and every validity and comparability check passed.

With chunked prefill OFF, each long prompt was processed in one step of about
0.9 seconds. Every response already streaming froze for that whole step. At
1 request/s, 20 of 30 short responses froze for about 0.9 seconds. At
2 requests/s, all 30 did.

With chunked prefill ON, no token gap exceeded 0.5 seconds at any rate. The worst
pause inside a short response fell from 909 ms to 137 ms at 1 request/s (P95,
−85%) and from 918 ms to 154 ms at 2 requests/s (−83%).

Chunked prefill did not reduce the total waiting. Short responses spent 22.2 s
waiting beyond a normal decode step with chunking OFF and 21.2 s with it ON at
1 request/s, and 90.8 s versus 89.7 s at 2 requests/s. The same delay was spread
into many short pauses instead of a few long ones. End-to-end latency, TPOT, and
throughput were therefore essentially unchanged.

The cost was time to first token. Long prompts took 16–27% longer to start in
every condition, including the no-overlap control. At 2 requests/s, short
requests that arrived while a long prompt was being processed also waited
longer (TTFT P50 +47%).

## Run Identity and Environment

| Item | Value |
| :--- | :--- |
| Chunked OFF run | `E010_chunked_off_20261222_060302_78385d15` |
| Chunked ON run | `E010_chunked_on_20261222_061241_00a0f217` |
| Comparison | `E010_comparison_20261222_061743_8ceb3f89` |
| Source commit | `c0c40bf1688408cb0d84f98bd6d3cfde52702031` (merged E010 on `main`) |
| Model | `Qwen/Qwen2.5-7B-Instruct`, BF16 |
| GPU | 1× NVIDIA GeForce RTX 3090, 24,576 MiB |
| Driver | 580.178.04 |
| PyTorch / vLLM | 2.13.0 / 0.30.0 |
| Python | 3.12.16 |
| Chunked OFF scheduler | `enable_chunked_prefill=False`, `max_num_batched_tokens=32768` |
| Chunked ON scheduler | `enable_chunked_prefill=True`, `max_num_batched_tokens=512` |
| KV cache | 2,800 blocks (44,800 tokens) in both conditions |
| Prefix caching | Disabled in both conditions |
| Requests | 4 warm-ups + 40 measured per rate; 120 measured per condition |
| Sampling | Temperature 0.0, seed 42 |

The environment snapshots report a dirty tree only because generated run
directories were untracked on the ephemeral host.

## Validity Checks

Before sending requests, the runner read the live scheduler settings from vLLM's
`/server_info` endpoint and the cache settings from `/metrics`. Both servers
matched their configuration exactly. The server logs independently confirm the
arguments; they are preserved in `runs/E010_session_20261222/`.

At every rate in both conditions:

- all 40 requests succeeded, with no drops, timeouts, or preemptions;
- no prefix-cache hits occurred;
- streamed chunks matched output tokens exactly (1.0000 chunks per token), so
  each measured gap is a gap between tokens;
- the client's count of gaps above 0.5 s equalled vLLM's own histogram count:
  0 and 0, 20 and 20, and 89 and 89 with chunking OFF, and 0 and 0 everywhere with
  it ON.

The comparison confirmed the same request plan, model, SLO, `max_num_seqs`, and
KV-cache size in both conditions.

Pinning the KV cache was necessary. Left to itself, vLLM allocated 2,936 KV blocks
with chunking OFF and 5,394 with it ON, because the larger OFF step budget
reserves more activation memory. Without the pin, the ON condition would have had
84% more KV capacity, a confound unrelated to chunking.

The 0.25 requests/s control was clean: peak in-flight requests was 1 in both
conditions, so no request was ever interrupted.

## Results

### Pauses inside short responses

| Rate | Chunking | Worst pause P50 | Worst pause P95 | Gaps > 0.5 s | Short responses with a stall |
| ---: | :---: | ---: | ---: | ---: | ---: |
| 0.25 | OFF | 22 ms | 23 ms | 0 | 0 of 30 |
| 0.25 | ON | 22 ms | 23 ms | 0 | 0 of 30 |
| 1 | OFF | 901 ms | 909 ms | 20 | 20 of 30 |
| 1 | ON | 135 ms | 137 ms | 0 | 0 of 30 |
| 2 | OFF | 917 ms | 918 ms | 89 | 30 of 30 |
| 2 | ON | 150 ms | 154 ms | 0 | 0 of 30 |

"Worst pause" is the longest gap between consecutive tokens within one response.
Gap counts include short and long requests.

### Time to first token (P50)

| Rate | Short OFF | Short ON | Change | Long OFF | Long ON | Change |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.25 | 97 ms | 97 ms | −0.4% | 913 ms | 1,064 ms | +16.6% |
| 1 | 163 ms | 168 ms | +3.2% | 984 ms | 1,141 ms | +15.9% |
| 2 | 243 ms | 358 ms | +47.1% | 991 ms | 1,262 ms | +27.4% |

Short-request TTFT P95 rose from 173 to 246 ms at 1 request/s and from 627 to
777 ms at 2 requests/s.

### Capacity and SLO

| Rate | Chunking | Throughput | Goodput | Short TPOT P50 | Short E2E P50 | SLO |
| ---: | :---: | ---: | ---: | ---: | ---: | :---: |
| 0.25 | OFF | 0.253 req/s | 0.253 req/s | 20.0 ms | 2.64 s | Pass |
| 0.25 | ON | 0.253 req/s | 0.253 req/s | 20.0 ms | 2.63 s | Pass |
| 1 | OFF | 0.960 req/s | 0.960 req/s | 28.7 ms | 3.80 s | Pass |
| 1 | ON | 0.961 req/s | 0.961 req/s | 28.5 ms | 3.78 s | Pass |
| 2 | OFF | 1.756 req/s | 0.615 req/s | 49.3 ms | 6.43 s | Fail |
| 2 | ON | 1.755 req/s | 0.570 req/s | 49.2 ms | 6.46 s | Fail |

The SLO required TTFT P95 ≤ 2 s, E2E P95 ≤ 5 s, and error rate ≤ 1%. Both
conditions failed at 2 requests/s on E2E P95 (6.97 s OFF, 7.21 s ON). The goodput
difference at that rate is one request: 14 of 40 compliant OFF and 13 of 40 ON.

## Analysis

### The freeze equals the long prompt's prefill

With chunking OFF, a frozen response waited 901–918 ms. That is the time to
prefill the 4,096-token prompt in one step, measured separately as a long-request
TTFT of 913 ms in the control. The scheduler could not run decode steps for other
requests until that step finished.

The stall counts follow the traffic pattern. At 1 request/s, each of the 10 long
arrivals found about two short responses streaming: 20 stalls in 20 responses. At
2 requests/s more responses overlapped each long arrival, and long responses also
froze when the next long prompt arrived: 89 stalls touching all 30 short
responses and 9 of 10 long ones.

### Chunking bounds the worst pause to one chunk

With a 512-token budget, a long prompt took about eight steps. Each step also ran
the pending decodes, so no response waited for more than one of these steps. The
worst pauses, 135–154 ms, are the duration of one 512-token step plus decodes.
The token budget therefore sets the maximum pause directly.

### Waiting was redistributed, not removed

Total waiting above a normal 25 ms token interval, summed over short responses:

| Rate | Chunking OFF | Chunking ON |
| ---: | ---: | ---: |
| 1 | 22.2 s | 21.2 s |
| 2 | 90.8 s | 89.7 s |

Chunking does not reduce the amount of prefill work; it only changes when that
work interrupts decoding. This is why short-request TPOT and E2E were unchanged,
and why throughput was identical. TPOT rose from 20 ms in the control to 28.7 ms
at 1 request/s and 49 ms at 2 requests/s in both conditions: the same prefill work
slowed decoding by the same total amount.

### Pooled ITL percentiles point the wrong way

Pooled ITL P95, taken over all gaps from all requests, rose with chunking: from
24 to 93 ms at 1 request/s (+280%) and from 108 to 135 ms at 2 requests/s. At
1 request/s, 198 gaps exceeded 100 ms with chunking ON versus 50 OFF, but none
exceeded 150 ms. With chunking OFF, the 20 long freezes were 0.45% of gaps, so
they lie beyond P99 and appear only in the maximum (911 ms).

A dashboard showing only pooled P95 or P99 ITL would report that chunked prefill
made streaming worse. Each request's worst pause, or a count of gaps above a
threshold, describes the change correctly.

### What chunking costs

Long prompts started 151 ms later in the control, where nothing else was running.
Processing one prompt in eight steps adds a fixed per-step cost about eight
times, and that cost does not depend on other traffic. Under load the cost grew
to 157 ms at 1 request/s and 271 ms at 2 requests/s, because each chunk also
shared its step with other requests' decodes.

Short requests paid at 2 requests/s. A chunked long prompt now occupied the
scheduler for about 1.1–1.3 s instead of 0.9 s, so short requests arriving
during that time waited for its remaining chunks. Short TTFT P50 rose by 115 ms
and P95 by 150 ms. At 1 request/s this effect appeared only in the P95 (173 to
246 ms), because most short requests arrived after the long prompt had finished.

## Hypothesis Evaluation

| Hypothesis | Result | Status |
| :--- | :--- | :--- |
| Chunking greatly reduces short requests' worst pause under load. | −85% at 1 req/s and −83% at 2 req/s; no gaps above 0.5 s. | Confirmed |
| Chunking changes little without overlap. | Short worst pause 22 → 22 ms and TTFT 97 → 97 ms at 0.25 req/s. | Confirmed |
| Long prompts get a somewhat higher TTFT. | +16.6%, +15.9%, +27.4%. | Confirmed |
| Median TPOT and throughput change little. | TPOT within 0.5% and throughput within 0.1% at every rate. | Confirmed |
| Pooled ITL P95 may get worse. | +280% at 1 req/s and +26% at 2 req/s. | Confirmed |

One effect was not hypothesized: short requests arriving during a chunked long
prefill wait longer for their first token, most visibly at 2 requests/s.

## Conclusions

For the measured system and traffic:

1. Unchunked prefill froze every streaming response for the full duration of
   each long prompt's prefill, about 0.9 s.
2. Chunked prefill with a 512-token budget eliminated every pause longer than
   0.5 s and capped pauses at one chunk step, about 0.15 s.
3. Chunked prefill did not add capacity or reduce latency. It redistributed the
   same waiting into smaller pauses, leaving throughput, TPOT, and end-to-end
   latency unchanged.
4. The price was later first tokens: 16–27% for long prompts, and for short
   prompts that arrive behind a long one under heavy load.
5. Chunked prefill suits interactive streaming, where a visible freeze matters
   more than a slightly later start. It does not fix overload: both conditions
   failed the SLO at 2 requests/s.

## Validity and Limitations

E010 used one model, one RTX 3090, one vLLM version, one 512-token budget, one
synthetic traffic mix, and one canonical repetition per condition. The effects are
large, and the client's stall counts matched vLLM's own exactly. Smaller
differences, such as the 47% short-TTFT increase at 2 requests/s, rest on 30
requests and would need repetitions for confidence intervals.

E010 does not map the token-budget tradeoff, other prompt mixes, or prefix caching
combined with chunking. Absolute times are not comparable with earlier
experiments run on different hosts: the 4,096-token prefill took 913 ms here,
while E009 measured slower first tokens for prompts of the same length on another
RTX 3090.

The server logs show vLLM applying defaults from the model's
`generation_config.json`, including a 1.05 repetition penalty. Requests used
temperature 0. The same defaults applied to both conditions.

## Artifacts

- Published summary: `outputs/e010_chunked_prefill/e010_summary.json`
- Published plots: `outputs/e010_chunked_prefill/plots/`
- Canonical runs: `runs/E010_chunked_off_20261222_060302_78385d15` and
  `runs/E010_chunked_on_20261222_061241_00a0f217`
- Comparison: `runs/E010_comparison_20261222_061743_8ceb3f89`
- Pilots: `runs/E010_chunked_off_20261222_060056_397d13d4` and
  `runs/E010_chunked_on_20261222_061102_cfb79506`
- Server logs, exact arguments, packages, and GPU report:
  `runs/E010_session_20261222/`

Every rate directory retains its configuration, environment, workload plan,
per-request measurements including the arrival time of every token, GPU
telemetry, in-flight timeline, and raw vLLM metric snapshots.
