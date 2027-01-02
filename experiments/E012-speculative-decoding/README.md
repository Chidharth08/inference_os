# E012 — N-gram Speculative Decoding OFF versus ON

E012 serves `Qwen/Qwen2.5-7B-Instruct` twice on one RTX 3090: once normally, and
once with n-gram speculative decoding. It measures when guessing tokens ahead pays
off, and when it stops paying off under load.

| Condition | Speculation |
|---|---|
| `spec_off` | none |
| `ngram` | n-gram (prompt lookup), 4 guessed tokens, match 2–4 tokens |

## Why This Experiment Exists

At low load, generating a token is limited by memory bandwidth, not arithmetic.
Every decode step reads all 15 GB of weights to produce **one** token per request
(E001, E011). The GPU's arithmetic units mostly wait.

Speculative decoding uses that idle arithmetic:

1. **Guess.** A cheap method proposes the next k tokens.
2. **Verify.** The model runs once over the last real token plus all k guesses.
   While decode is memory-bound, checking k + 1 positions costs about the same as
   generating one token, because the weights are read once either way.
3. **Keep the correct prefix.** The model keeps guesses up to the first wrong one
   and adds one token of its own. A step therefore emits between 1 and k + 1
   tokens.

With greedy decoding, the kept tokens are the ones the model would have produced
anyway, so the text should not change. Only the speed should.

The **n-gram** method needs no extra model. It takes the last few tokens, looks
for the same sequence earlier in the prompt or output, and guesses the tokens that
followed it there. That works when the answer repeats the prompt (code edits,
document rewrites, quoting) and fails on new text.

Under load the trade-off flips. A batch of many requests is already
compute-bound, so the k extra positions per request cost real arithmetic. Wrong
guesses are then paid for, not free.

## Controlled Setup

Everything except speculation is identical:

- **Server:** E011's BF16 settings: `--dtype bfloat16`, chunked prefill with a
  2,048-token budget, `max_num_seqs` 64, prefix caching off,
  `gpu_memory_utilization` 0.90, `max_model_len` 8,192 and
  `--generation-config vllm`.
- **Model runner pinned to V1** (`VLLM_USE_V2_MODEL_RUNNER=0`) in both conditions.
- **Async scheduling off** (`--no-async-scheduling`) in both conditions.
- **Sampling:** greedy (temperature 0), natural stopping, the same prompts in both
  conditions.

### Why the two pins

In the vLLM 0.30 source, n-gram speculation changes two other things silently:

- The default V2 model runner does not support n-gram speculation, so vLLM falls
  back to the older V1 runner (`vllm/config/vllm.py`,
  `_get_v2_model_runner_unsupported_features`).
- CPU n-gram drafting cannot overlap with async scheduling, so vLLM turns async
  scheduling off.

Left alone, the `ngram` server would differ from the `spec_off` server in three
ways, not one. Both servers are therefore started with the V1 runner and without
async scheduling. The runner confirms both settings through `/server_info` and
refuses a server that differs.

As a consequence, E012's absolute timings are not comparable with E000–E011,
which ran on the V2 runner with async scheduling. Comparisons within E012 are.

## Workloads

Real text, because whether a guess is right depends on the text.

- **`code_edit` (copy-heavy).** A generated Python module of 10 functions.
  Instruction: rename one function everywhere, change nothing else, and return
  the whole module. Prompts average about 500 tokens and answers about 420. In
  about 96% of answer positions, the previous three tokens also appear in the
  prompt. The modules are generated deterministically from the seed
  (`src/inference_os/workloads/code_edit.py`), and each has one exact correct
  answer, so every output is scored.
- **`gsm8k` (low-copy).** GSM8K test questions with E011's prompt ("Please reason
  step by step…"). Step-by-step reasoning writes mostly new text. Answers are
  scored as in E011.

Up to 1,024 output tokens per request for both workloads.

## Stage

For each workload, one closed-loop sweep at 1, 4, 16 and 64 concurrent requests:
- The levels run 16, 16, 32 and 128 measured requests (`max(2 × users, 16)`),
  after 2 warm-up requests on prompts that are never measured.
- Every level uses the first prompts of one fixed pool, so both conditions answer
  identical prompts at every level, and the lowest and highest levels share
  prompts.
- After warm-up, the runner snapshots vLLM's counters. The difference gives the
  number of drafts, proposed tokens, accepted tokens (in total and by position)
  and generated tokens for the measured window.
- Output tokens come from the server's own usage count. A streamed chunk can carry
  several accepted tokens, so chunks are not counted.

## What Is Measured

- **Speedup:** time per output token (TPOT) at P50, off ÷ ngram. Also the median
  of the same ratio per prompt, paired across conditions.
- **Throughput and latency:** output tokens per second, end-to-end latency.
- **Acceptance:** accepted ÷ proposed tokens, mean tokens accepted per draft, and
  the share of drafts whose guess survived to each position.
- **Output equivalence:** share of prompts whose output is identical between
  conditions. For a baseline, the same share between the lowest and highest level
  of one condition shows how much batching alone changes greedy outputs (E011 saw
  this too).
- **Correctness:** exact-match code edits and GSM8K answers, paired by prompt at
  64 users.

## Hypotheses

1. **Code edit, one request at a time:** most guesses are accepted, and TPOT
   improves by about 2× or more.
2. **GSM8K, one request at a time:** far fewer guesses are accepted, and the
   speedup is small (under about 1.3×).
3. **Under load** the speedup shrinks for both workloads. At 64 users it is near
   1× or below for GSM8K, where wrong guesses cost arithmetic a compute-bound
   batch cannot spare.
4. **Quality:** outputs are identical or nearly so at one request at a time, with
   differences no larger than batching noise. Correctness does not change.

## Server Commands

Run one server at a time, bound to localhost. `spec_off`:

```bash
VLLM_SERVER_DEV_MODE=1 VLLM_USE_V2_MODEL_RUNNER=0 vllm serve Qwen/Qwen2.5-7B-Instruct \
  --host 127.0.0.1 \
  --port 18000 \
  --dtype bfloat16 \
  --max-model-len 8192 \
  --max-num-seqs 64 \
  --gpu-memory-utilization 0.90 \
  --no-enable-prefix-caching \
  --enable-chunked-prefill \
  --max-num-batched-tokens 2048 \
  --generation-config vllm \
  --no-async-scheduling
```

`ngram`: the same command plus

```bash
  --speculative-config '{"method": "ngram", "num_speculative_tokens": 4, "prompt_lookup_max": 4, "prompt_lookup_min": 2}'
```

vLLM logs `Using V2 Model Runner` only when it uses the V2 runner, so neither
server's log should contain that line (E011's did). The `ngram` server's
`Initializing a V1 LLM engine` line should show `speculative_config=` with
`method='ngram'`; the `spec_off` server's shows `speculative_config=None`.

## Run

With the `spec_off` server running:

```bash
python experiments/E012-speculative-decoding/run_e012.py \
  --config configs/e012_spec_off.yaml \
  --pilot
```

A pilot runs the first two levels with 2 requests each. Remove `--pilot` for the
canonical run. Then stop vLLM, start the `ngram` server, and repeat with
`configs/e012_ngram.yaml`. Combine the two condition directories:

```bash
python experiments/E012-speculative-decoding/run_e012.py \
  --summarize runs/E012_spec_off_<id> runs/E012_ngram_<id>
```

Exit codes: `0` success, `1` could not run, `2` ran but failed a validity check.

## Artifacts

```text
runs/E012_ngram_<id>/
├── e012_condition.json          verified server settings and every level
└── <workload>_c<N>/             one per workload and level
    ├── point.json               timing, gauges, spec-decode counter deltas
    ├── requests.jsonl           every request: timing, tokens, score, full output
    └── metrics_before.prom      raw vLLM metrics around the measured window
        metrics_after.prom

runs/E012_comparison_<id>/
├── e012_summary.json
└── plots/
    ├── speedup_vs_concurrency.png
    ├── tpot_vs_concurrency.png
    ├── throughput_vs_concurrency.png
    └── acceptance.png
```

## Validity Checks

Before any request, the runner refuses a server that differs from the config in:
- model, quantization, activation dtype, `max_model_len` or generation-config mode;
- chunked-prefill state or budget, `max_num_seqs`, or async scheduling;
- model-runner pin (`VLLM_USE_V2_MODEL_RUNNER` must be reported as off);
- speculative config (none for `spec_off`; method, k and lookup window for
  `ngram`);
- prefix caching or block size.

It also checks the GSM8K file's SHA-256 and renders every prompt before any GPU
work.

Each condition then checks that:
- speculation happened in every `ngram` level and never in `spec_off`;
- no prefix-cache hits occurred;
- the server reported usage for every request, and its prompt-token counts match
  the client's;
- the poller collected samples.

The summarizer requires both conditions to share the request plan, realized
prompt tokens, model settings, scheduler, model runner, memory utilization and
block size.

Whether speculation was faster, or changed outputs, is a result, not a validity
check.

## Interpretation Boundaries

- **One method, one setting.** E012 tests n-gram speculation with k = 4. Trained
  drafters (a small draft model, EAGLE, tree drafters such as Weaver) guess new
  text much better and behave differently under load.
- **One synthetic copy task.** The code edits are generated, not taken from real
  repositories. They represent the copy-heavy end of real work, not its average.
- **Pinned runner.** Both conditions use vLLM's V1 model runner without async
  scheduling, to isolate speculation. A default vLLM deployment would compare V2
  with async scheduling against V1 with speculation.
- **Closed-loop load.** A fixed number of requests is in flight. Random arrivals
  (E005) change batch sizes from step to step.

## Published Results

The canonical RTX 3090 collection is complete (vLLM 0.30.0, commit `f65fa3a`).
Every request succeeded, and every validity and comparability check passed.

| Measure | Code edit | GSM8K |
| :--- | ---: | ---: |
| Guessed tokens accepted | 90% | 32% |
| Tokens emitted per model step | 4.3 | 1.45 |
| TPOT, 1 user: off → n-gram | 19.2 → 4.7 ms (×4.11) | 19.2 → 13.8 ms (×1.39) |
| TPOT, 16 users | 22.2 → 7.8 ms (×2.83) | 20.3 → 15.7 ms (×1.30) |
| TPOT, 64 users | 31.7 → 25.1 ms (×1.26) | 25.3 → 32.4 ms (**×0.78**) |
| Correct at 64 users: off → n-gram | 94.5% → 93.0% (p = 0.50) | 90.6% → 89.8% (p = 1.0) |
| KV-cache tokens: off → n-gram | 87,376 → 82,096 | |

Speculation paid when guesses were usually right and the GPU had idle
arithmetic. Acceptance stayed the same at every load; what changed was the cost of
checking guesses, which rose from about 1.05× a normal step at 1 user to 1.8×
(GSM8K) and 3.4× (code edit) at 64 users. At 64 users, the copy-heavy code edit
was still 26% faster per token, and GSM8K was 22% slower.

See `outputs/e012_speculative_decoding/e012_report.md` for the complete analysis.
Raw runs are in `runs/E012_*`, and server logs with exact arguments are in
`runs/E012_session_20270101/`.
