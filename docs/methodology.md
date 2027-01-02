# Benchmark Methodology

This document will define the measurement standards and experimental policies for `inference_os`.

## Target Scope

Future versions of this document will detail:

* **Benchmark Methodology**: Standardized procedures for executing inference benchmarking runs.
* **Warm-up Policy**: Rules for warming up model caches and GPU execution states prior to measurement collection.
* **Repetition Policy**: Guidelines for run iterations, statistical sample sizes, and variance reduction.
* **Controlled Variables**: Protocols for holding environmental and execution factors constant during sweeps.
* **Hardware Isolation & Validity**: Rules requiring hardware profiles (e.g., RTX 3090 vs L4) to be kept fixed per benchmark series to ensure valid comparison.
* **Timing Methodology**: High-resolution clock measurement standards for request-level milestones.
* **Experimental Validity**: Requirements for identifying confounders, measurement overhead, and valid scope of inferences.

*Specific methodology decisions will be formalized during experiment E000 (Measurement Validation).*

## E007 Prefix-Cache Isolation Policy

E007 treats cache state as an experimental condition.

- Cache-OFF and cache-ON conditions run in separate vLLM server lifetimes.
- The live server's cache configuration and block size are verified through its
  metrics endpoint before requests are sent.
- Cache-ON preflight query and hit counters must be zero, establishing a fresh
  server cache state.
- Model/GPU warm-up prompts differ from every measured prompt within the first
  cacheable block.
- Cache counters are sampled after warm-up and after measurement, so reported
  deltas exclude warm-up traffic.
- The first measured shared-prefix request is a compulsory miss; subsequent
  requests are expected hits and are summarized separately.
- A server restart is required between independent conditions.
- Canonical comparisons use at least three independent repetitions when GPU
  budget permits, with condition order alternated across repetitions.

A cache-performance conclusion requires both latency evidence and observed
cache-hit evidence. The configured cache flag or intended shared prefix alone is
insufficient.

## E010 Chunked-Prefill Isolation Policy

E010 treats the scheduler's prefill mode as the experimental condition.

- Chunked-OFF and chunked-ON conditions run in separate vLLM server lifetimes.
- The live setting and token budget are read from vLLM's `/server_info` endpoint
  before requests are sent. Prometheus metrics cannot verify them: vLLM reports a
  prompt's tokens only when its prefill finishes, chunked or not.
- KV-cache capacity must be identical in both conditions. Disabling chunked
  prefill raises the per-step token budget, which can change how much memory vLLM
  leaves for the KV cache, so the block count is pinned and then checked.
- Prefix caching is disabled so that no prefill work is skipped.
- Both conditions run the same request plan at the same offered rates. The lowest
  rate is a control where requests should not overlap.
- A conclusion requires client-measured token gaps. The server's own stall count
  is reported beside the client's as independent evidence.

## E011 Weight-Quantization Isolation Policy

E011 treats the model's weight format as the experimental condition: BF16 versus
4-bit AWQ of the same model.

- The two conditions run in separate vLLM server lifetimes.
- Before requests are sent, the runner reads from `/server_info` which model,
  quantization method, activation dtype, `max_model_len` and generation-config
  mode the server loaded, and refuses any mismatch. Both conditions use bf16
  activations, so the weights are the only difference in arithmetic.
- The scheduler, memory utilization and block size are identical and verified.
  The KV-cache block count is deliberately not pinned, because the memory the
  smaller weights free is one of the results. A pinned server is refused.
- Speed and capacity requests ignore end-of-sequence, so both conditions do the
  same amount of work per request.
- Quality uses a hash-checked dataset, the model's own chat template, greedy
  decoding, and a fingerprint of every prompt's tokens that must match across
  conditions. Accuracy is compared question by question (paired), not only as two
  totals.

## E012 Speculative-Decoding Isolation Policy

E012 treats speculative decoding as the experimental condition: no speculation
versus n-gram speculation (k = 4) on the same BF16 model.

- The two conditions run in separate vLLM server lifetimes.
- In vLLM 0.30, n-gram speculation silently switches the engine to the V1 model
  runner and turns async scheduling off. Both conditions are therefore pinned to
  the V1 runner (`VLLM_USE_V2_MODEL_RUNNER=0`) and `--no-async-scheduling`, and
  the runner verifies both through `/server_info`. Otherwise the comparison would
  change three things instead of one.
- The speculative config read from `/server_info` must be absent for the
  baseline and must match method, k and lookup window for the candidate.
- Model, scheduler, memory utilization, block size and prefix caching (off) are
  identical and verified. The KV-cache size is not pinned; speculation's small
  memory cost is reported as a result.
- Requests stop naturally under greedy decoding, so output lengths are what the
  model writes. Output tokens come from the server's usage count, because one
  streamed chunk can carry several accepted tokens.
- Both conditions answer identical prompts at every load level, verified by a
  token fingerprint. Speedups are reported as a ratio of P50s and as the median
  of per-prompt ratios.
- Output equivalence is a result, not a validity check. It is reported beside a
  batching-noise baseline: the same condition's outputs for the same prompts at
  two load levels.
