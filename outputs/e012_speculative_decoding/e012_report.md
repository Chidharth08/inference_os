# E012 N-gram Speculative Decoding OFF versus ON — Validation Report

## Executive Summary

E012 served Qwen2.5-7B-Instruct twice on one RTX 3090: once normally
(`spec_off`) and once with n-gram speculative decoding (`ngram`). The n-gram
condition guessed up to 4 tokens ahead by copying from earlier text. Everything
else was identical and verified, including two settings that n-gram speculation
would otherwise have changed silently (model runner and async scheduling).

Each condition ran two workloads at 1, 4, 16 and 64 concurrent requests:

- a **copy-heavy** code edit (return a Python module with one function renamed);
- a **low-copy** workload: GSM8K step-by-step reasoning.

Every request succeeded, and every validity and comparability check passed.

On the code edit, 90% of guessed tokens were accepted. Each model step emitted
4.3 tokens instead of 1, and time per output token (TPOT) fell from 19.2 to
4.7 ms for a single request: a **4.1× speedup**. On GSM8K only 32% of guesses
were accepted, and the speedup was 1.4×.

The speedup shrank as load grew, because checking guesses stops being free once
the GPU is busy. At 64 concurrent requests, the code edit was still 1.26× faster
(+27% throughput). GSM8K became 0.78× as fast: speculation made it slower.

Correctness did not change measurably. At 64 users, code edits were 94.5% correct
without speculation and 93.0% with it (2 discordant prompts, McNemar p = 0.50).
GSM8K was 90.6% and 89.8% (1 discordant, p = 1.0).

The rule the data supports is simple: **speculation pays when guesses are usually
right and the GPU has idle arithmetic.** Both must hold.

## Run Identity and Environment

| Item | Value |
| :--- | :--- |
| Spec-off run | `E012_spec_off_20270101_175943_3c88dd51` |
| N-gram run | `E012_ngram_20270101_181328_9a7f239f` |
| Comparison | `E012_comparison_20270102_085250_f523ca61` |
| Source commit | `f65fa3a0baa5a34e0025a4fd903c09201a16ce9c` (merged E012 on `main`) |
| Model | `Qwen/Qwen2.5-7B-Instruct`, BF16 weights and activations |
| GPU | 1× NVIDIA GeForce RTX 3090, 24,576 MiB |
| Driver | 615.71.09 |
| PyTorch / vLLM / Transformers / numba | 2.13.0 / 0.30.0 / 5.27.1 / 0.65.0 |
| Python | 3.12.16 |
| Both servers | `--dtype bfloat16`, `--max-model-len 8192`, `--max-num-seqs 64`, `--gpu-memory-utilization 0.90`, chunked prefill with a 2,048-token budget, prefix caching off, `--generation-config vllm`, `--no-async-scheduling`, `VLLM_USE_V2_MODEL_RUNNER=0` |
| N-gram server only | `--speculative-config '{"method": "ngram", "num_speculative_tokens": 4, "prompt_lookup_max": 4, "prompt_lookup_min": 2}'` |
| Sampling | Temperature 0.0 (greedy), natural stopping, up to 1,024 output tokens, seed 42 |

The exact server arguments, copied from each log, are in
`runs/E012_session_20270101/server_args.txt`. They differ only in
`speculative_config`.

The environment snapshots report a dirty tree only because the runner had
already created its untracked run directory under `runs/` on the rented host.

The comparison directory was generated on a local machine after the session, from
the two downloaded condition directories, with the same `--summarize` command.
Summarizing reads only the saved per-request records and metric snapshots; it
sends no requests.

## Validity Checks

Before sending any request, the runner read each server's live settings from
vLLM's `/server_info` endpoint and compared them with the configuration. Both
servers matched on:

- model, quantization (none), activation dtype, `max_model_len` and
  generation-config mode;
- chunked prefill and its 2,048-token budget, `max_num_seqs` 64, and async
  scheduling **off**;
- `VLLM_USE_V2_MODEL_RUNNER` reported as **off** (the V1 runner);
- speculative config: none for `spec_off`; `ngram`, k = 4, lookup 2–4 for
  `ngram`;
- prefix caching off, block size 16.

Neither server log contains `Using V2 Model Runner`, which vLLM prints only for
the V2 runner. E011's BF16 log did contain it.

Both conditions passed all six mechanism checks:

- the server configuration was verified;
- speculation occurred at every `ngram` level and never in `spec_off` (the
  draft counters stayed at zero);
- no prefix-cache hits occurred;
- the server reported token usage for every request;
- the server counted the same prompt tokens as the client, for every request;
- the gauge poller collected samples at every level.

The comparison passed all eight comparability checks: the same request plan, the
same realized prompt tokens (a fingerprint of every prompt's token IDs), the same
model settings, scheduler, model runner, memory utilization and block size, and
speculation exactly as expected.

No request failed, was preempted, or reached the 1,024-token limit (longest
answer: 663 tokens).

## Results

### Workloads

| | Code edit | GSM8K |
| :--- | ---: | ---: |
| Mean prompt tokens | 499 | 104 |
| Mean output tokens | 421–424 | 285–335 |
| Scored by | exact match with the one correct module | final number in `\boxed{}` |
| Measured requests per level (1 / 4 / 16 / 64 users) | 16 / 16 / 32 / 128 | 16 / 16 / 32 / 128 |

Every level answered the first prompts of one fixed pool. Both conditions
answered identical prompts, and the 1-user and 64-user levels share their first
16 prompts.

### Speed

| Users | Code edit TPOT P50 off → ngram | Speedup (paired median) | Output tok/s change | E2E P50 off → ngram |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 19.2 → 4.7 ms | ×4.11 (×4.11) | +299% | 8.1 → 2.0 s |
| 4 | 19.8 → 5.1 ms | ×3.87 (×3.86) | +266% | 8.3 → 2.3 s |
| 16 | 22.2 → 7.8 ms | ×2.83 (×2.83) | +162% | 9.7 → 3.8 s |
| 64 | 31.7 → 25.1 ms | ×1.26 (×1.30) | +27% | 14.6 → 11.6 s |

| Users | GSM8K TPOT P50 off → ngram | Speedup (paired median) | Output tok/s change | E2E P50 off → ngram |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 19.2 → 13.8 ms | ×1.39 (×1.40) | +42% | 5.9 → 4.2 s |
| 4 | 19.3 → 14.0 ms | ×1.38 (×1.38) | +44% | 6.0 → 4.7 s |
| 16 | 20.3 → 15.7 ms | ×1.30 (×1.30) | +36% | 6.4 → 4.9 s |
| 64 | 25.3 → 32.4 ms | **×0.78** (×0.79) | −1% | 7.2 → 9.0 s |

The paired median compares each prompt's TPOT with its own TPOT in the other
condition. It agrees with the ratio of P50s everywhere, so the speedups are not
an artifact of which requests landed in the middle of the distribution.

Time to first token was unchanged at 1 and 4 users and rose under load with
speculation: code edit 0.17 → 0.38 s at 16 users and 0.70 → 1.12 s at 64. New
prompts share each step with the heavier verification batch.

### Acceptance

| Users | Code edit accepted / proposed | Mean accepted per draft | GSM8K accepted / proposed | Mean accepted per draft |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 90.2% | 3.61 of 4 | 31.7% | 1.27 of 4 |
| 4 | 90.2% | 3.61 | 32.0% | 1.28 |
| 16 | 90.2% | 3.61 | 32.0% | 1.28 |
| 64 | 90.4% | 3.62 | 30.7% | 1.23 |

Share of drafts whose guess survived to each position, at 1 user:

| Position | 1 | 2 | 3 | 4 |
| :--- | ---: | ---: | ---: | ---: |
| Code edit | 94.4% | 91.4% | 88.0% | 86.9% |
| GSM8K | 57.2% | 34.7% | 21.4% | 13.5% |

Acceptance is a property of the text, not of the load: it stayed the same at
every level. Only its cost changed.

### Memory

| | Spec off | N-gram |
| :--- | ---: | ---: |
| Weights | 14.29 GiB | 14.29 GiB |
| Peak activations (profiled) | 1.19 GiB | 1.45 GiB |
| CUDA graph memory | 0.16 GiB | 0.41 GiB |
| KV-cache memory | 4.67 GiB | 4.39 GiB |
| KV-cache tokens | 87,376 | 82,096 (−6%) |
| Peak KV-cache usage (code edit, 64 users) | 65% | 67% |

N-gram speculation has no draft model, so its memory cost is small: CUDA graphs
and activations for the wider verification batches. Neither condition came close
to filling its KV cache.

Both E012 servers hold about 17% fewer KV tokens than E011's BF16 server
(104,976), because the V1 runner used about 1 GiB more memory outside PyTorch's
allocator. This is a consequence of the runner pin, identical in both
conditions, and irrelevant to this comparison.

### Correctness and output equivalence

Correctness at 64 users, paired by prompt (128 prompts per workload):

| | Code edit | GSM8K |
| :--- | ---: | ---: |
| Spec off correct | 121 (94.5%) | 116 (90.6%) |
| N-gram correct | 119 (93.0%) | 115 (89.8%) |
| Both correct / both wrong | 119 / 7 | 115 / 12 |
| Only spec off correct | 2 | 1 |
| Only n-gram correct | 0 | 0 |
| Difference, 95% CI | −1.6 points (−3.7 to +0.6) | −0.8 points (−2.3 to +0.7) |
| McNemar exact p | 0.50 | 1.00 |

Byte-identical outputs between the two conditions:

| Users | 1 | 4 | 16 | 64 |
| :--- | ---: | ---: | ---: | ---: |
| Code edit | 100% | 100% | 100% | 97.7% (125 of 128) |
| GSM8K | 38% | 19% | 38% | 48% |

For comparison, the same condition at two load levels, on the same prompts:

| Same condition, different levels | Code edit spec off | Code edit n-gram | GSM8K spec off | GSM8K n-gram |
| :--- | ---: | ---: | ---: | ---: |
| 1 vs 4 users (16 prompts) | 16 identical | 16 | 3 | 3 |
| 16 vs 64 users (32 prompts) | 32 identical | 31 | 13 | 16 |
| 1 vs 64 users (16 prompts) | 16 identical | 16 | 6 | 4 |

## Analysis

### Why guessing is nearly free for one request

Without speculation, one model step reads all 14.3 GiB of weights to produce one
token per request. At 1 user, spec off took 19.2 ms per step, close to the time
needed just to read the weights at the RTX 3090's 936 GB/s (E011 measured the
same). The arithmetic units mostly wait.

A verification step runs the same weights over the last real token plus up to 4
guesses: 5 positions instead of 1. The weights are still read once, so the step
costs about the same. The saved data shows this directly. Dividing generated
tokens by accepted tokens gives the number of model steps, and from the steps the
cost of each:

| Users | Code edit tokens per step | Step cost, n-gram ÷ off | GSM8K tokens per step | Step cost, n-gram ÷ off |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 4.31 | 1.05 | 1.45 | 1.04 |
| 4 | 4.31 | 1.11 | 1.46 | 1.05 |
| 16 | 4.32 | 1.53 | 1.45 | 1.12 |
| 64 | 4.33 | 3.43 | 1.42 | 1.82 |

(Steps = generated tokens − accepted tokens; step cost = TPOT P50 × tokens per
step. This mixes a median with totals, so it is an approximation.)

At 1 user a verification step cost only 4–5% more than a normal step. Speedup is
tokens per step divided by step cost: 4.31 ÷ 1.05 ≈ 4.1× for the code edit, and
1.45 ÷ 1.04 ≈ 1.4× for GSM8K. Both match the measured speedups.

### Why the code edit was copy-friendly and GSM8K was not

N-gram drafting looks up the last 2–4 tokens earlier in the prompt or output and
proposes the tokens that followed there. A rename task copies almost all of its
answer from the prompt: in about 96% of answer positions, the previous three
tokens also appear in the prompt. The lookup almost always finds the right
continuation:
a draft existed at 92% of steps, and 90% of drafted tokens were kept.

GSM8K reasoning writes new text. A draft existed at only 36% of steps (the last
tokens had not appeared before), and the guess usually broke after one or two
tokens: 57% survived to position 1, only 13.5% to position 4. What it did copy
were repeated phrases and numbers from the question and earlier steps, which was
still enough for 1.4× at low load.

### Why the speedup shrinks under load

With many requests, a step is no longer dominated by reading weights. It does
arithmetic for every position in the batch, and speculation multiplies the
positions:

| At 64 users | Positions per step (approx.) | Step cost vs spec off |
| :--- | ---: | ---: |
| Spec off | 64 | 1.0× |
| GSM8K n-gram (draft at 34% of steps) | 64 × 2.4 ≈ 152 | 1.8× |
| Code edit n-gram (draft at 92% of steps) | 64 × 4.7 ≈ 300 | 3.4× |

The verification positions now cost real arithmetic. About 300 positions times
roughly 15 GFLOP each is about 4.5 TFLOP per step, or 63 ms at the RTX 3090's
~71 TFLOPS BF16 tensor peak; the measured step took about 109 ms. These FLOP and
peak figures are estimates, not measurements.

- **Code edit:** 4.33 tokens per step at 3.43× the cost is a net 1.26×. Still a
  gain, because almost every extra position produced a kept token.
- **GSM8K:** 1.42 tokens per step at 1.82× the cost is a net 0.78×. Most extra
  positions were wrong guesses, and at this load wrong guesses are paid for.

Between these two points, the break-even concurrency depends on acceptance. With
90% acceptance it lies beyond 64 users on this GPU; with 32% it lies between 16
and 64.

### GSM8K throughput at 64 users is not a steady-state measure

GSM8K output throughput at 64 users changed by only −1%, while TPOT and
end-to-end latency were about 25% worse. Both are correct for what they measure.

The level measured 128 requests with 64 in flight, so a large part of its
25-second window was the drain at the end, when fewer than 64 requests were
still running. GSM8K answers vary widely in length (up to 663 tokens against a
mean of 285), so the window ends on a few long answers. With few requests
running, speculation is faster again, which offsets its loss at full batch.
Mean running requests show this: 34 for spec off and 43 for n-gram over windows
of almost the same length.

TPOT P50 and per-request latency describe the full-batch regime. The throughput
of this level describes this particular closed-loop window. The code edit, whose
answers have nearly equal lengths, does not have this problem.

### Correctness: speculation is exact in theory, nearly exact in practice

With greedy sampling, a guess is kept only if it equals the token the model
itself ranks first, so speculation should not change the text. In practice,
verification computes several positions in one pass, with different kernel
shapes and summation order. BF16 rounding then differs slightly, and when the
model's top two tokens are almost tied, the choice can flip. Changing batch size
does the same without any speculation.

The two workloads behaved very differently:

- **Code edit** outputs were byte-identical between conditions at 1, 4 and 16
  users, and spec off produced identical outputs at every load level. At 64 users,
  3 of 128 n-gram outputs differed; in 2 of them, the rename was skipped at the
  function's first occurrence, making the answer wrong. One of those prompts (index
  24) was also answered at 16 users, where n-gram produced the correct output,
  identical to spec off. The same prompt, with the same settings, flipped only
  when the batch changed: a numerical near-tie, not a systematic copying error.
  Still, spec off showed no such flip on this task, so speculation's verification
  path appears slightly more sensitive to batch composition. With 2 discordant
  prompts, the difference is not significant (p = 0.50).
- **GSM8K** outputs differed between conditions for most prompts, even at 1 user
  (10 of 16). But GSM8K outputs also differ between load levels **within** either
  condition: spec off at 1 and 4 users agreed on only 3 of 16 prompts. Long
  reasoning chains accumulate near-ties, and any change of kernel shape moves
  them. Speculation is one more such change. What mattered was correctness,
  and it agreed on 127 of 128 prompts: one discordant prompt.

## Hypothesis Evaluation

| Hypothesis | Result | Status |
| :--- | :--- | :--- |
| Code edit at 1 user: most guesses accepted, TPOT at least about 2× faster. | 90% accepted, ×4.11. | Confirmed (exceeded) |
| GSM8K at 1 user: far fewer guesses accepted, speedup under about 1.3×. | 32% accepted, ×1.39. | Partly confirmed: acceptance far lower as predicted, but the speedup exceeded the predicted bound |
| Under load the speedup shrinks for both; near 1× or below for GSM8K at 64 users. | Code edit ×4.11 → ×1.26; GSM8K ×1.39 → ×0.78. | Confirmed |
| Outputs identical or nearly so at 1 user, differences no larger than batching noise, correctness unchanged. | Code edit 100% identical at 1 user; GSM8K 38%, no worse than batching noise within a condition. Correctness differences not significant. | Confirmed for code edit and correctness; GSM8K outputs were not "nearly identical", because GSM8K text is unstable under any numerical change |

One result was not hypothesized: acceptance did not depend on load at all. Load
changed only what each guess cost.

## Conclusions

For the measured system and workloads:

1. N-gram speculation made a copy-heavy task 4.1× faster per token for a single
   request, and still 1.26× faster at 64 concurrent requests.
2. On reasoning text it gave 1.4× at low load and made serving 22% slower per
   token at 64 requests.
3. How many guesses are accepted is set by the text; what each guess costs is set
   by the load. Speculation pays only while both favor it.
4. The mechanism is quantitative: speedup ≈ tokens per step ÷ step cost. Step
   cost stayed near 1× while decoding was memory-bound and rose to 1.8–3.4× when
   the batch became compute-bound.
5. Correctness did not change significantly. Greedy outputs are exactly
   preserved in theory but not bit-for-bit in practice, to about the same degree
   as changing the batch size.
6. N-gram speculation needs no extra model and about 0.3 GiB of memory. It is a
   cheap win for interactive, low-concurrency serving of copy-heavy work (code
   edits, document rewrites, extraction, quoting). It should be turned off, or
   limited, for high-concurrency serving of text that does not repeat its input.

## Validity and Limitations

E012 used one model, one RTX 3090, one vLLM version, one speculation method
(n-gram, k = 4, lookup 2–4) and one canonical repetition per condition. Trained
drafters (a draft model, EAGLE, tree-based drafters) guess new text far better
and would change the GSM8K result most. Larger k raises the gain when guesses are
right and the cost when they are wrong.

Both conditions ran on vLLM's V1 model runner without async scheduling, to
isolate speculation. A default deployment would compare the V2 runner with async
scheduling against V1 with speculation; absolute timings here are not comparable
with E000–E011.

The code edits are generated Python modules, not real repositories. They
represent the copy-heavy end of real work. Correctness was compared at 64 users
only, on 128 prompts per workload, which detects large changes but not small
ones.

The load was a closed loop with 2 rounds per level, so each window includes a
start-up burst and a drain. TPOT and paired per-prompt ratios are robust to this;
window throughput is not (see the GSM8K 64-user analysis). Random arrivals (E005)
would mix batch sizes from step to step.

`nvidia-smi` utilization read 90–95% in every condition, because it counts the
time any kernel is running, not how much of the GPU the kernels use. It cannot
show whether a step was memory- or compute-bound and is not used in the analysis.

## Artifacts

- Published summary: `outputs/e012_speculative_decoding/e012_summary.json`
- Published plots: `outputs/e012_speculative_decoding/plots/`
  (`speedup_vs_concurrency.png`, `tpot_vs_concurrency.png`,
  `throughput_vs_concurrency.png`, `acceptance.png`)
- Canonical runs: `runs/E012_spec_off_20270101_175943_3c88dd51` and
  `runs/E012_ngram_20270101_181328_9a7f239f`
- Comparison: `runs/E012_comparison_20270102_085250_f523ca61`
- Pilots: `runs/E012_spec_off_20270101_175724_57ca0523` and
  `runs/E012_ngram_20270101_181231_73ad046e`
- Server logs, exact arguments, packages, and GPU report:
  `runs/E012_session_20270101/`

Every level directory (`<workload>_c<N>/`) keeps its `point.json` (timings,
gauges, speculative-decoding counter deltas), `requests.jsonl` (every request's
timing, tokens, score and full output), and the raw vLLM metrics before and after
the measured window.
