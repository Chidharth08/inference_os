# E010 — Chunked Prefill OFF versus ON

E010 asks:

> When long prompts arrive while other responses are streaming, does chunked
> prefill remove the pauses those responses suffer, and what does it cost the long
> prompts themselves?

## Why This Experiment Exists

E000–E009 disabled chunked prefill to keep prefill measurements simple. That also
means each long prompt is processed in one uninterrupted step, during which no
other response can produce a token.

E009 already recorded the effect. In its RAG open-loop run with caching OFF, vLLM's
own histogram shows 185 of 1,512 token gaps (12%) longer than 0.75 s, while a
normal decode step takes about 0.02 s. E010 isolates that effect and tests the
standard remedy.

```text
OFF:  [ long prompt: 4,096 tokens in one step ]  other responses freeze
ON:   [512 + decodes][512 + decodes][512 + decodes]...  other responses continue
```

Chunked prefill does not skip work, unlike the prefix caching studied in E007–E009.
It only changes when the work is done.

## Controlled Setup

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

The 0.25 requests/s point is a control. Requests are four seconds apart and should
finish before the next arrives, so there is nobody to interrupt. E002 measured a
similar single request at about 2.6 s. Confirm that `max_observed_in_flight` is 1 at
this rate; if it is higher, requests overlapped and the point is not a clean control.

### Why the KV cache is pinned

With chunked prefill OFF, vLLM raises its per-step token budget to the model's full
32,768-token context. That can change how much memory remains for the KV cache. A
condition with more KV memory would queue less, and the difference would look like
an effect of chunking. The summarizer returns `INVALID` if the block counts differ.

E009 measured 2,936 blocks on the RTX 3090. The value 2,800 leaves a small margin.
`--num-gpu-blocks-override` does not check that memory is sufficient, so lower it
in both commands if either server runs out of memory.

## Hypotheses

1. At 1 and 2 requests/s, chunked prefill greatly reduces the worst token gap of
   short requests.
2. At 0.25 requests/s it makes little difference to short requests.
3. Long prompts get a somewhat higher TTFT, because their prefill now shares each
   step with other work.
4. Median TPOT and total throughput change little, because the total work is the
   same.
5. Pooled ITL P95 may get **worse** with chunking. One rare long pause becomes
   several moderate ones, so more gaps are slightly slow. This is why the main
   metric is each request's worst gap.

## Server Commands

`VLLM_SERVER_DEV_MODE=1` enables `/server_info`, which the runner needs to verify
the live setting. It also enables other unauthenticated administrative endpoints,
so these commands listen on `127.0.0.1` only. Run the benchmark on the same machine
and do not expose this port.

Chunked prefill OFF:

```bash
VLLM_SERVER_DEV_MODE=1 vllm serve Qwen/Qwen2.5-7B-Instruct \
  --host 127.0.0.1 \
  --port 18000 \
  --dtype bfloat16 \
  --max-num-seqs 64 \
  --gpu-memory-utilization 0.90 \
  --num-gpu-blocks-override 2800 \
  --no-enable-prefix-caching \
  --no-enable-chunked-prefill
```

Chunked prefill ON:

```bash
VLLM_SERVER_DEV_MODE=1 vllm serve Qwen/Qwen2.5-7B-Instruct \
  --host 127.0.0.1 \
  --port 18000 \
  --dtype bfloat16 \
  --max-num-seqs 64 \
  --gpu-memory-utilization 0.90 \
  --num-gpu-blocks-override 2800 \
  --no-enable-prefix-caching \
  --enable-chunked-prefill \
  --max-num-batched-tokens 512
```

vLLM may warn that disabling chunked prefill is not officially supported for this
model. E001–E009 used the same flag.

## Run

With the chunked-OFF server running:

```bash
python experiments/E010-chunked-prefill/run_e010.py \
  --config configs/e010_chunked_off.yaml \
  --pilot
```

Remove `--pilot` for the canonical run. Then stop vLLM, start the chunked-ON
server, and repeat with `configs/e010_chunked_on.yaml`. A pilot uses 8 measured
requests per rate. One command runs all three rates.

Combine the two condition directories, in either order:

```bash
python experiments/E010-chunked-prefill/run_e010.py \
  --summarize runs/E010_chunked_off_<id> runs/E010_chunked_on_<id>
```

Exit codes: `0` success, `1` could not run, `2` ran but failed a validity check.

## Artifacts

```text
runs/E010_chunked_off_<id>/
├── e010_condition.json          verified server settings and all three rates
└── rate_1/E010_<id>/            standard benchmark artifacts, plus
    ├── requests.jsonl           chunk_times_ns: arrival time of every token
    └── cache_metrics_*.prom     raw vLLM metrics before and after

runs/E010_comparison_<id>/
├── e010_summary.json
└── plots/
    ├── worst_token_gap_vs_offered_rate.png
    ├── token_gap_distribution.png
    ├── ttft_by_prompt_class.png
    └── throughput_and_goodput_vs_offered_rate.png
```

## Validity Checks

Before any request, the runner rejects a server whose chunked-prefill state, token
budget, prefix-caching state, or cache block size differs from the configuration.
Each rate then checks that no prefix-cache hits occurred and that streamed chunks
correspond to single tokens. The summarizer requires both conditions to share the
request plan, model, SLO, `max_num_seqs`, and KV-cache block count.

Whether chunking helped is a result, not a validity check.

## Interpretation Boundaries

E010 tests one token budget, one traffic mix, and one GPU. A smaller budget should
give smoother streaming but slower long prompts, and a larger one the reverse; E010
does not map that tradeoff. The stall threshold is a choice, so every condition also
records how many gaps exceed ten different lengths.

## Published Results

The canonical RTX 3090 collection is complete (vLLM 0.30.0, commit `c0c40bf`).
All 240 canonical requests succeeded, and every validity and comparability check
passed.

| Rate | Worst pause in short responses (P95), OFF → ON | Gaps > 0.5 s, OFF → ON | Long-prompt TTFT P50, OFF → ON |
| ---: | ---: | ---: | ---: |
| 0.25 (control) | 23 → 23 ms | 0 → 0 | 913 → 1,064 ms |
| 1 | 909 → 137 ms | 20 → 0 | 984 → 1,141 ms |
| 2 | 918 → 154 ms | 89 → 0 | 991 → 1,262 ms |

Chunked prefill eliminated every freeze longer than 0.5 s, but it did not remove
waiting: total delay was spread into shorter pauses, so throughput, TPOT, and
end-to-end latency were unchanged. Long prompts started 16–27% later.

See `outputs/e010_chunked_prefill/e010_report.md` for the complete analysis. Raw
runs are in `runs/E010_*`, and server logs with exact arguments are in
`runs/E010_session_20261222/`.
