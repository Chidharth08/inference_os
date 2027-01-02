# inference_os — Study Guide for E012

## Speculative Decoding: Producing More Tokens per Weight Read

## Table of Contents

1. [Where E012 Fits](#1-where-e012-fits)
2. [The Problem: Decode Wastes Arithmetic](#2-the-problem-decode-wastes-arithmetic)
3. [How Speculative Decoding Works](#3-how-speculative-decoding-works)
4. [Where Guesses Come From](#4-where-guesses-come-from)
5. [The Cost Model](#5-the-cost-model)
6. [Experimental Validity: The Hidden Side Effects](#6-experimental-validity-the-hidden-side-effects)
7. [E012 Design](#7-e012-design)
8. [Reading the Results: Speed and Acceptance](#8-reading-the-results-speed-and-acceptance)
9. [Reading the Results: Load](#9-reading-the-results-load)
10. [Reading the Results: Correctness](#10-reading-the-results-correctness)
11. [The Decode-Side Story: E011 and E012 Together](#11-the-decode-side-story-e011-and-e012-together)
12. [Code and Artifact Walkthrough](#12-code-and-artifact-walkthrough)
13. [Applied Design Guidance](#13-applied-design-guidance)
14. [Common Interpretation Mistakes](#14-common-interpretation-mistakes)
15. [Limitations and Follow-Up Experiments](#15-limitations-and-follow-up-experiments)
16. [Interview-Ready Explanations](#16-interview-ready-explanations)
17. [Exercises](#17-exercises)
18. [Exercise Solutions](#18-exercise-solutions)
19. [Glossary](#19-glossary)
20. [Final Mental Model](#20-final-mental-model)

---

## 1. Where E012 Fits

```text
E000–E002   trustworthy measurement → prefill/decode → closed-loop concurrency
E003–E006   application-shaped lengths → heterogeneity → open-loop load → economics
E007–E009   prompt identity → verified prefix reuse → application-shaped caching
E010–E011   when work runs (chunked prefill) → how big the model is (4-bit weights)
E012        how many tokens one step produces (speculative decoding)
```

The earlier optimizations fall into three kinds. E012 adds a fourth:

| Strategy | Experiment | What changes |
| :--- | :--- | :--- |
| Skip work | E007–E009 prefix caching | Repeated prefill is not recomputed |
| Reorder work | E010 chunked prefill | When prefill runs relative to decoding |
| Shrink work | E011 AWQ 4-bit weights | Bytes read per step |
| **Use idle capacity** | **E012 speculative decoding** | **Tokens produced per step** |

The headline result:

| Workload | 1 user | 64 users |
| :--- | ---: | ---: |
| Code edit (copies the prompt) | 4.1× faster per token | 1.26× faster |
| GSM8K (writes new reasoning) | 1.4× faster | 0.78× (slower) |

The lesson: **speculation converts spare arithmetic into speed, but only when the
guesses are usually right.** Which text you serve decides the first condition,
and how many users you serve decides the second.

---

## 2. The Problem: Decode Wastes Arithmetic

### 2.1 One token per weight read

A decode step for one request multiplies one token's activations by every weight
matrix. Every weight must travel from GPU memory to the compute units, and each
is then used for a single multiply-add.

For Qwen2.5-7B in BF16 on the RTX 3090:

```text
weights read per step  ≈ 14.3 GiB ≈ 15.4 GB
memory bandwidth       ≈ 936 GB/s
minimum step time      ≈ 15.4 / 936 ≈ 16.4 ms
measured (E011, E012)  ≈ 19.2 ms per token
```

The arithmetic for one token is about 15 GFLOP. At the 3090's ~71 TFLOPS BF16
tensor peak, that takes about 0.2 ms. So for about 19 ms of every step, the
arithmetic units wait for memory. Decode at low concurrency is **memory-bound**.

### 2.2 The two ways out

If reading weights is the bottleneck, there are two ways to go faster:

1. **Read fewer bytes per step.** That is quantization (E011): 4-bit weights made
   single-request decode 2.9× faster.
2. **Produce more tokens per read.** Batching does this across requests (E002).
   Speculative decoding does it **within one request**, by checking several
   future positions in the same step.

Batching needs many concurrent users. Speculation helps even with one.

---

## 3. How Speculative Decoding Works

### 3.1 Guess, verify, keep

Each step has three parts:

1. **Guess.** A cheap method proposes the next k tokens (E012: k = 4).
2. **Verify.** The model runs once over the last real token plus the k guesses:
   k + 1 positions in one forward pass. It computes the model's own choice at
   every position.
3. **Keep.** Walk along the guesses. Keep each one that equals the model's own
   choice; stop at the first that does not. Then add the model's own token at
   that position, which is always correct.

A step therefore emits between 1 token (first guess wrong) and k + 1 tokens (all
guesses right).

### 3.2 A worked example

The model is returning an edited module and has just written `result = `. The
n-gram drafter finds `result = ` earlier in the prompt, followed by `parse(rows)`,
and guesses those tokens:

```text
guesses:          parse   (    rows   )
model's choices:  parse   (    rows   )    \n
                  ✓       ✓    ✓      ✓    + bonus
emitted this step: "parse(rows)\n"  → 5 tokens for one weight read
```

If the model had wanted `clean` instead of `parse`:

```text
guesses:          parse   (    rows   )
model's choices:  clean   ...
                  ✗
emitted this step: "clean"           → 1 token, same as without speculation
```

A wrong guess wastes the extra positions but never produces a wrong token.

### 3.3 Why the output should not change

With greedy sampling (temperature 0), the model's choice at each position is its
highest-scoring token. A guess is kept only if it equals that token. The kept
text is therefore exactly what the model would have written one token at a time.
(For sampling with temperature above 0, a rejection-sampling rule gives the same
guarantee for the output *distribution*.)

"Exactly" holds in exact arithmetic. Section 10 shows what happens in BF16.

### 3.4 Why verification is nearly free at low load

Checking 5 positions instead of 1 still reads each weight once. While the step is
memory-bound, the extra arithmetic fits into time the compute units would have
spent waiting. E012 measured it: a 1-user verification step cost **1.04–1.05×**
a normal step.

---

## 4. Where Guesses Come From

| Drafter | How it guesses | Extra model? | Good at |
| :--- | :--- | :--- | :--- |
| **N-gram / prompt lookup** (E012) | Finds the last few tokens earlier in the text and copies what followed | No | Text that repeats its input: edits, rewrites, extraction, quoting |
| Suffix decoding | Like n-gram, over a tree of past outputs too | No | Repetitive agent loops |
| Draft model | A small LM of the same family generates k tokens | Yes, small | General text |
| EAGLE / MTP heads | Light heads attached to the target model's hidden states | Yes, tiny | General text, high acceptance |
| Tree drafters (e.g. Weaver) | Propose several branches, verify a tree in one pass | Yes | Pushing acceptance further; research frontier |

E012 tests only n-gram. It is the simplest (no training, no extra weights, about
0.3 GiB of memory in E012) and, because it can only copy, it makes the dependence
on text maximally visible.

### 4.1 N-gram settings in E012

```json
{"method": "ngram", "num_speculative_tokens": 4,
 "prompt_lookup_min": 2, "prompt_lookup_max": 4}
```

- Look for the last 4 tokens earlier in the sequence; if not found, the last 3,
  then the last 2.
- If found, propose the 4 tokens that followed the match.
- If nothing matches, propose nothing: that step is an ordinary decode step.

---

## 5. The Cost Model

### 5.1 The one equation

```text
speedup per token ≈ tokens per step ÷ step cost ratio
```

- **Tokens per step:** how many tokens each forward pass emits, on average.
- **Step cost ratio:** time of a speculative step ÷ time of a normal step at the
  same load.

Everything in E012 follows from how these two numbers move.

### 5.2 Tokens per step from vLLM's counters

Each step emits one token of the model's own plus its accepted guesses, so:

```text
model steps     = generated tokens − accepted tokens
tokens per step = generated tokens ÷ model steps
```

Code edit at 1 user: 6,742 generated, 5,176 accepted → 1,566 steps → 4.31
tokens per step.

Or build it up from the parts:

```text
tokens per step = P(draft) × (1 + mean accepted per draft) + (1 − P(draft)) × 1

code edit: 0.92 × (1 + 3.61) + 0.08 × 1 = 4.32
GSM8K:     0.36 × (1 + 1.27) + 0.64 × 1 = 1.46
```

### 5.3 Step cost from TPOT

```text
step cost ratio ≈ (TPOT_ngram × tokens per step) ÷ TPOT_off
```

Code edit at 1 user: (4.67 ms × 4.31) ÷ 19.19 ms ≈ 1.05.

### 5.4 What moves each number

| | Set by | Changed with load in E012? |
| :--- | :--- | :--- |
| Tokens per step | The text: how predictable it is for the drafter | No (4.31 → 4.33; 1.45 → 1.42) |
| Step cost ratio | The GPU: whether extra positions fit in idle time | Yes (1.05 → 3.43; 1.04 → 1.82) |

This split is the most important idea in the guide. **Acceptance is about the
text. Cost is about the load.**

### 5.5 Why cost rises with load

A step processes every position of every running request. Without speculation at
64 users that is 64 positions; with speculation it is up to 64 × 5. Once a step
has enough positions, it stops being memory-bound and becomes
**compute-bound**: the arithmetic itself takes longer than reading the weights.
From then on, each extra position costs real time.

A rough estimate for the 3090: its ~71 TFLOPS peak divided by 936 GB/s is about
76 FLOP per byte, and each BF16 weight (2 bytes) does 2 FLOP per position, so a
step becomes compute-bound somewhere around 50–80 positions in practice. Speculation at 16 users already puts
about 75 positions in a step; at 64 users, about 300.

---

## 6. Experimental Validity: The Hidden Side Effects

### 6.1 One flag, three changes

Turning on n-gram speculation in vLLM 0.30 changes more than speculation. Reading
the source before renting the GPU showed two side effects:

1. **Model runner.** vLLM's default V2 model runner does not support n-gram
   speculation, so vLLM silently falls back to the V1 runner
   (`_get_v2_model_runner_unsupported_features` in `vllm/config/vllm.py`).
2. **Async scheduling.** CPU n-gram drafting cannot overlap with async
   scheduling, which vLLM then turns off.

Without intervention, the comparison would be "V2 runner + async, no speculation"
against "V1 runner + sync + speculation". Any difference could come from any of
the three.

### 6.2 The fix: pin both conditions

Both E012 servers run with `VLLM_USE_V2_MODEL_RUNNER=0` and
`--no-async-scheduling`. The runner reads both settings back from
`/server_info` and refuses a server that differs. The logs agree: neither
contains `Using V2 Model Runner`, the line vLLM prints only for V2.

The pin has a cost that the report states openly: E012's absolute times are not
comparable with E000–E011, and the V1 runner used about 1 GiB more memory, so
the KV cache was 87,376 tokens instead of E011's 104,976.

### 6.3 Counting tokens correctly

With speculation, one streamed chunk can carry several tokens. Counting chunks as
tokens would undercount n-gram's output and make it look slower. E012 asks vLLM
for its usage count (`stream_options: {"include_usage": true}`) and checks, for
every request, that the server's prompt-token count matches the client's.

### 6.4 Natural stopping, same prompts

Unlike E011's fixed-length requests, E012 lets the model stop on its own, because
speculation's value depends on what the model actually writes. Both conditions
answer exactly the same prompts at every level, verified by a fingerprint of the
token IDs, so TPOT can also be compared prompt by prompt.

### 6.5 A baseline for "output changed"

Greedy decoding on a GPU is not perfectly deterministic (E011 saw it). To judge
whether speculation changed outputs, E012 also measures how much outputs change
within one condition when only the load level changes. That is the noise floor.

---

## 7. E012 Design

| Item | Setting |
| :--- | :--- |
| Conditions | `spec_off`; `ngram` with k = 4, lookup 2–4 |
| Server | E011's BF16 settings, V1 runner, async off, prefix caching off |
| Workloads | `code_edit` (copy-heavy), `gsm8k` (low-copy) |
| Load | Closed loop at 1, 4, 16, 64 concurrent requests |
| Requests per level | 16, 16, 32, 128 (`max(2 × users, 16)`), after 2 warm-ups |
| Output limit | 1,024 tokens, greedy, natural stopping |

**Code edit.** A generated Python module with 10 functions (about 500 prompt
tokens). The instruction: rename one function everywhere and return the whole
module. The answer (about 420 tokens) is almost a copy of the prompt, and there
is exactly one correct answer, so every output is scored.

**GSM8K.** Grade-school math questions (about 105 prompt tokens) with E011's
"reason step by step" instruction. The answer (about 300 tokens) is new text.

**Why these two.** They sit at opposite ends of what n-gram drafting can predict,
so the experiment measures the range of outcomes, not one average.

---

## 8. Reading the Results: Speed and Acceptance

### 8.1 Single request

| | Code edit | GSM8K |
| :--- | ---: | ---: |
| TPOT off → n-gram | 19.2 → 4.7 ms | 19.2 → 13.8 ms |
| Speedup | ×4.11 | ×1.39 |
| Guessed tokens accepted | 90.2% | 31.7% |
| Steps with a draft | 92% | 36% |
| Tokens per step | 4.31 | 1.45 |
| Step cost ratio | 1.05 | 1.04 |

Check the equation: 4.31 ÷ 1.05 = 4.1 and 1.45 ÷ 1.04 = 1.4. It explains both
results.

### 8.2 How quickly guesses break

Share of drafts whose guess survived to each position:

| Position | 1 | 2 | 3 | 4 |
| :--- | ---: | ---: | ---: | ---: |
| Code edit | 94% | 91% | 88% | 87% |
| GSM8K | 57% | 35% | 21% | 13% |

For the code edit, a guess that starts right almost always stays right: the
drafter is copying a line that the model also copies. For GSM8K, the drafter
finds short repeated phrases ("the total number of", a number from the question)
that break after a token or two.

An interesting detail: the chance of surviving one more position, given the guess
survived so far, rises along the draft (GSM8K: 57%, then 61%, 62%, 63%). Once a
copy has started matching, it is more likely to be a real copy.

### 8.3 E2E latency

A request's end-to-end latency improved almost as much as TPOT at low load (code
edit 8.1 → 2.0 s at 1 user), because most of its time is decoding. TTFT did not
change at 1–4 users: speculation does nothing for prompt processing.

---

## 9. Reading the Results: Load

### 9.1 Speedup by concurrency

| Users | Code edit | GSM8K |
| ---: | ---: | ---: |
| 1 | ×4.11 | ×1.39 |
| 4 | ×3.87 | ×1.38 |
| 16 | ×2.83 | ×1.30 |
| 64 | ×1.26 | ×0.78 |

### 9.2 Decomposed

| Users | Code tokens/step | Code step cost | GSM8K tokens/step | GSM8K step cost |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 4.31 | 1.05 | 1.45 | 1.04 |
| 4 | 4.31 | 1.11 | 1.46 | 1.05 |
| 16 | 4.32 | 1.53 | 1.45 | 1.12 |
| 64 | 4.33 | 3.43 | 1.42 | 1.82 |

Read down the columns. Tokens per step is flat: the text did not change. Step
cost climbs: the GPU filled up.

### 9.3 Why GSM8K's cost rose less than the code edit's

GSM8K drafts at only 36% of steps, so its verification batches are smaller:

```text
64 users, spec off:     64 positions per step
64 users, GSM8K n-gram: 64 × (1 + 0.34 × 4) ≈ 152 positions   → 1.8× cost
64 users, code n-gram:  64 × (1 + 0.92 × 4) ≈ 300 positions   → 3.4× cost
```

The code edit paid more per step but got 4.33 tokens for it: net 1.26×. GSM8K
paid less but got only 1.42: net 0.78×. **Wrong guesses are free when the GPU is
idle and expensive when it is busy.**

### 9.4 Reading the GSM8K throughput at 64 users

GSM8K throughput at 64 users changed by only −1%, yet TPOT was 28% worse. This
is not a contradiction.

Each level measured 128 requests with 64 in flight. The window ends with a drain:
the last long answers finish while fewer and fewer requests are running (GSM8K
answers range up to 663 tokens against a mean of 285). With few requests running,
speculation is fast again. The drain offsets the full-batch loss, so the window's
average throughput came out even.

The lesson: **throughput of a short closed-loop window depends on how the window
ends.** TPOT P50 and per-prompt ratios describe the full-batch regime. The code
edit, with nearly uniform answer lengths, has no such drain effect.

---

## 10. Reading the Results: Correctness

### 10.1 Results at 64 users

| | Code edit | GSM8K |
| :--- | ---: | ---: |
| Spec off correct | 94.5% | 90.6% |
| N-gram correct | 93.0% | 89.8% |
| Discordant prompts (only off / only n-gram) | 2 / 0 | 1 / 0 |
| McNemar p | 0.50 | 1.00 |

No significant change. With so few discordant prompts, the test could not detect
a small effect, but it rules out a large one.

### 10.2 Why outputs can change at all

Section 3.3 said speculation preserves greedy output exactly. On a GPU, the
verification pass computes several positions together, using different kernel
shapes and a different summation order from single-token decode. BF16 rounding
then differs in the last bits. When the model's top two tokens are nearly tied,
that difference can flip the choice, and the rest of the output follows the new
path.

Changing the batch size does the same thing with no speculation at all.

### 10.3 Code edit: stable, with one near-tie

- Outputs were 100% identical between conditions at 1, 4 and 16 users.
- At 64 users, 3 of 128 differed. In 2, the n-gram output kept the old function
  name at its first occurrence, so the rename failed.
- One of those prompts (index 24) was also in the 16-user level, where n-gram got
  it right, identical to spec off. Same prompt, same settings, different batch:
  a numerical near-tie, not a systematic copying error.
- But spec off never flipped on this task at any level, so speculation's
  verification path does appear slightly more sensitive to batch composition.

### 10.4 GSM8K: unstable text, stable answers

GSM8K outputs differed between conditions for most prompts, even at 1 user. But
look at the noise floor:

| Same condition, 1 vs 4 users (16 prompts) | Identical outputs |
| :--- | ---: |
| Spec off | 3 of 16 |
| N-gram | 3 of 16 |

Spec off disagrees with **itself** on 13 of 16 reasoning chains when only the
batch size changes. A 300-token chain of thought contains many near-ties, so any
numerical change takes a different path. Speculation is one more such change.
What matters is correctness, and it agreed (both right or both wrong) on 127 of
128 prompts at 64 users.

---

## 11. The Decode-Side Story: E011 and E012 Together

E011 and E012 both attack the same bottleneck: decode reads every weight for
very little arithmetic.

| | E011 AWQ | E012 n-gram |
| :--- | :--- | :--- |
| Lever | Fewer bytes per step | More tokens per step |
| Single-request decode | 2.9× faster | 4.1× (copy) / 1.4× (reasoning) |
| Depends on the text? | No | Entirely |
| Depends on load? | Gain shrinks as batches grow (30% at 64 on GSM8K) | Gain shrinks, and can reverse |
| Changes outputs? | Yes, slightly (different weights) | In theory no; in practice rare near-tie flips |
| Memory | Frees 9 GiB for KV cache | Costs about 0.3 GiB |

Both gains shrink under load for the same reason: as the batch grows, decode
stops being memory-bound, and both optimizations were exploiting memory-boundness.
They also stack in principle. AWQ makes each step cheaper, and speculation makes
each step produce more. Whether the combination still pays under load is untested
here (see Section 15).

---

## 12. Code and Artifact Walkthrough

### 12.1 Where things live

| File | Role |
| :--- | :--- |
| `experiments/E012-speculative-decoding/run_e012.py` | Orchestrator: verify server, run levels, summarize |
| `configs/e012_spec_off.yaml`, `configs/e012_ngram.yaml` | The two conditions; identical except `speculative` |
| `src/inference_os/workloads/code_edit.py` | Deterministic rename tasks and exact-match scoring |
| `src/inference_os/telemetry/vllm_server.py` | `parse_speculative_config`, `parse_v2_model_runner_setting`, async check |
| `src/inference_os/telemetry/vllm_metrics.py` | `SpecDecodeDelta`: acceptance from counter snapshots |
| `src/inference_os/backends/vllm.py` | `stream_info`: server usage and finish reason per request |
| `src/inference_os/reports/plots.py` | `generate_e012_plots` |

### 12.2 One level, step by step

1. Send 2 warm-up requests on prompts outside the measured pool.
2. Snapshot `/metrics` (before).
3. Start the gauge poller and GPU sampler.
4. Run the closed loop: keep N requests in flight until the level's count is done.
5. Snapshot `/metrics` (after); the difference gives the counters for exactly this
   window.
6. Score every output, write `point.json`, `requests.jsonl` and both `.prom`
   files.

### 12.3 Auditing a run yourself

```bash
# Did speculation run, and how well?
python -c "import json; p=json.load(open('runs/E012_ngram_20270101_181328_9a7f239f/code_edit_c1/point.json')); print(p['spec_decode'])"

# Was the runner pinned? (should print 0)
grep -c "Using V2 Model Runner" runs/E012_session_20270101/server_ngram.log

# Recompute the comparison from raw data
python experiments/E012-speculative-decoding/run_e012.py --summarize \
  runs/E012_spec_off_20270101_175943_3c88dd51 runs/E012_ngram_20270101_181328_9a7f239f
```

Every output is in `requests.jsonl`, so any claim about identical or differing
text can be checked directly.

---

## 13. Applied Design Guidance

### 13.1 When to turn n-gram speculation on

Turn it on when:

- responses repeat the input: code edits, refactors, document rewrites, form
  filling, extraction, summarization with quotes, RAG answers that cite passages;
- concurrency is low or moderate (E012: clearly positive up to 16 users for both
  workloads);
- per-request latency matters more than peak throughput.

Be careful when:

- the server routinely runs large batches;
- the text is creative or reasoning-heavy, with little copying.

### 13.2 Measure acceptance first

vLLM exports the acceptance counters on `/metrics`. Before tuning anything, read
`accepted ÷ proposed` on your real traffic. E012's two workloads bracket the
range: 90% gave 4× at low load; 32% gave 1.4× at low load and a loss at high
load.

### 13.3 Choosing k

- A larger k raises the ceiling (k + 1 tokens per step) when guesses are right.
- It also adds more wasted positions per wrong guess, which costs real time under
  load.
- With high acceptance (code edit: 87% survive to position 4), a larger k could
  still pay. With low acceptance (GSM8K: 13% reach position 4), positions 3 and 4
  are mostly waste.

### 13.4 Under load

Options include lowering k, using a drafter with higher acceptance, or disabling
speculation above a batch size. Whether vLLM can do the last automatically depends
on the version; check before relying on it.

---

## 14. Common Interpretation Mistakes

### Mistake 1: "Speculative decoding makes the model faster"

It makes each **step** emit more tokens. The model is not faster; step time rose
in every E012 condition. The gain exists only while extra tokens per step outpace
extra cost per step.

### Mistake 2: "90% acceptance means a 90% speedup"

Speedup is tokens per step ÷ step cost. With 90% acceptance and k = 4, tokens per
step was 4.3, giving 4.1× at low load, but only 1.26× at 64 users, with the same
acceptance.

### Mistake 3: "Acceptance fell under load"

It did not (90.2% → 90.4%; 31.7% → 30.7%). Acceptance depends on the text. Load
changed the cost of each guess.

### Mistake 4: "Wrong guesses are harmless"

They never produce wrong tokens, but they cost arithmetic. At 64 users on GSM8K,
they made serving 22% slower per token.

### Mistake 5: "GSM8K throughput at 64 users was unchanged, so speculation was neutral"

That window's throughput was propped up by its drain phase (Section 9.4). TPOT
(+28%) and per-request latency (+25%) show the full-batch regime was slower.

### Mistake 6: "Outputs changed, so speculation is not exact"

It is exact in exact arithmetic. In BF16 on a GPU, any change of kernel shape,
including a different batch size without speculation, can flip near-ties. Compare
with the noise floor before blaming speculation.

### Mistake 7: "E012's times can be compared with E011's"

E012 pinned the V1 runner and sync scheduling in both conditions; E011 used V2
with async. Compare within E012 only.

### Mistake 8: "N-gram speculation needs a lot of memory"

It has no draft model. E012 lost 6% of KV tokens (about 0.3 GiB), for wider CUDA
graphs and activation buffers.

---

## 15. Limitations and Follow-Up Experiments

### 15.1 Limitations

- One drafter (n-gram), one k (4), one model, one GPU, one vLLM version, one
  canonical repetition.
- Generated code edits, not real repositories.
- Correctness compared at 64 users only, 128 prompts per workload.
- Closed-loop load with a start-up burst and a drain in each window.
- Both conditions on the V1 runner without async scheduling.

### 15.2 Follow-ups

- **k sweep** (2, 4, 8) on both workloads: where the gain peaks for each
  acceptance level.
- **A trained drafter** (EAGLE or a small Qwen draft model) on GSM8K, where n-gram
  was weakest.
- **Speculation plus AWQ:** does a cheaper step move the break-even concurrency?
- **Open-loop arrivals** (E005 style) with a realistic mix of the two workloads.
- **E011B** (built, not yet run): AWQ under a generation-heavy load, to measure
  whether its larger KV cache raises decode throughput when prompts are short.

---

## 16. Interview-Ready Explanations

### "What is speculative decoding?"

Decoding one token reads all the model's weights but does very little arithmetic,
so the GPU mostly waits on memory. Speculative decoding guesses the next few
tokens cheaply, then has the model check all the guesses in one pass, which costs
about the same as generating one token. It keeps the guesses the model agrees
with, so one weight read produces several tokens. With greedy decoding the output
is the same as without speculation.

### "What did you find?"

With n-gram drafting, a code-edit task that copies its input got 4.1× faster per
token for one user, and 1.26× at 64 users. Step-by-step math got 1.4× for one
user, and became 22% slower at 64 users. Acceptance was 90% versus 32% and did
not change with load; what changed was the cost of verification, from about 5%
extra per step at one user to 1.8–3.4× at 64.

### "Why did it get worse under load?"

At one user, the extra positions fit in idle arithmetic. At 64 users, the batch
is already compute-bound, so each extra position costs real time. If most guesses
are wrong, you pay for positions that produce nothing.

### "How did you make sure you were measuring speculation only?"

I read vLLM's source first. Enabling n-gram speculation silently switches to the
older model runner and disables async scheduling. I pinned both settings in both
conditions and had the runner verify them, plus the speculative config, from the
live server before sending requests. I counted tokens from the server's usage
report rather than stream chunks, and used identical prompts in both conditions.

### "Did speculation change the outputs?"

Correctness did not change significantly. Code-edit outputs were byte-identical
up to 16 users; at 64, 3 of 128 differed through floating-point near-ties. Math
reasoning text differed often, but it differs just as often when you only change
the batch size without speculation, so that is GPU non-determinism, not
speculation.

### "When would you turn it on?"

For latency-sensitive serving of text that repeats its input, at low to moderate
concurrency. I would measure the acceptance rate on real traffic first, and turn
it off or reduce k when the server runs large batches of text with little
repetition.

---

## 17. Exercises

### Exercise 1: Tokens per step

A window generated 10,000 tokens, with 6,000 accepted guessed tokens. How many
model steps ran, and how many tokens per step?

### Exercise 2: Predict the speedup

Tokens per step is 3.0. A speculative step costs 1.2× a normal step. What is the
speedup per token?

### Exercise 3: Break-even

GSM8K keeps 1.42 tokens per step. Above what step cost ratio does speculation
become slower than no speculation?

### Exercise 4: Building tokens per step

A draft is proposed at 50% of steps, and each draft has 2.0 accepted tokens on
average. What is tokens per step?

### Exercise 5: Memory-bound check

A model has 4 GB of weights and the GPU reads 1,000 GB/s. A normal decode step
takes 5 ms at one user. Is verifying 5 positions likely to be nearly free?

### Exercise 6: Identical outputs

Speculation changes 60% of outputs on a reasoning task at one user. What should
you measure before concluding that speculation changed the model's behavior?

### Exercise 7: Throughput versus TPOT

At 64 users, TPOT got 28% worse with speculation, but window throughput changed
by −1%. Give one reason both can be true.

### Exercise 8: Choose k

Survival to positions 1–4 is 94%, 91%, 88%, 87% for task A and 57%, 35%, 21%, 13%
for task B. For which task would raising k from 4 to 8 more likely help, and why?

---

## 18. Exercise Solutions

### Solution 1

Steps = 10,000 − 6,000 = 4,000. Tokens per step = 10,000 ÷ 4,000 = 2.5.

### Solution 2

3.0 ÷ 1.2 = 2.5× faster per token.

### Solution 3

Speedup = 1.42 ÷ cost. It drops below 1 when cost exceeds 1.42. E012 measured
1.82 at 64 users (slower) and 1.12 at 16 users (still faster).

### Solution 4

0.5 × (1 + 2.0) + 0.5 × 1 = 2.0 tokens per step.

### Solution 5

Reading 4 GB takes 4 ms, so the 5 ms step is mostly weight reading:
memory-bound. Verifying 5 positions adds little arithmetic and should be nearly
free, as in E012's 1-user steps (about 1.05×).

### Solution 6

The noise floor: how many outputs change in the **same** condition when only the
batch size or load changes. In E012, spec off changed 13 of 16 GSM8K outputs
between 1 and 4 users. Then compare final answers or correctness, not raw text.

### Solution 7

The window includes a drain at the end with few requests running, where
speculation is fast. Long, uneven answers make the drain a large part of the
window, offsetting the full-batch slowdown that TPOT P50 captures.

### Solution 8

Task A. Its guesses rarely break (87% still alive at position 4), so positions
5–8 would often be accepted too. For task B, only 13% reach position 4; extra
positions would mostly be wasted arithmetic.

---

## 19. Glossary

| Term | Meaning |
| :--- | :--- |
| **Speculative decoding** | Guess several tokens, verify them in one forward pass, keep the agreeing prefix |
| **Drafter** | The cheap method that produces guesses (n-gram, draft model, EAGLE) |
| **k** (`num_speculative_tokens`) | Maximum tokens guessed per step |
| **Draft** | One proposal of up to k tokens in one step |
| **Acceptance rate** | Accepted ÷ proposed guessed tokens |
| **Mean accepted per draft** | Accepted tokens ÷ drafts, between 0 and k |
| **Tokens per step** | Generated tokens ÷ model steps; 1 without speculation |
| **Step cost ratio** | Speculative step time ÷ normal step time at the same load |
| **Bonus token** | The model's own token added after the accepted guesses; every step has one |
| **N-gram / prompt lookup** | Drafting by matching the last few tokens earlier in the text and copying what followed |
| **Memory-bound** | Step time set by reading data (weights, KV cache), with arithmetic idle |
| **Compute-bound** | Step time set by arithmetic |
| **Near-tie** | Top two tokens with almost equal scores, so tiny rounding differences can flip the greedy choice |
| **Noise floor** | How much outputs change within one condition when only batching changes |
| **V1 / V2 model runner** | vLLM's two GPU execution paths; n-gram speculation requires V1 in vLLM 0.30 |
| **Async scheduling** | Preparing the next step on the CPU while the GPU runs the current one |

---

## 20. Final Mental Model

```text
                 ┌──────────── is the text predictable for the drafter? ───────────┐
                 │                                                                  │
                 ▼                                                                  ▼
        tokens per step                                                  (no → ~1.4 at best
        (set by the text,                                                 with n-gram)
         flat across load)
                 │
                 │      speedup ≈ tokens per step ÷ step cost
                 │
        step cost ratio
        (set by the load:
         ~1.05 while decode is memory-bound,
         rises once the batch is compute-bound)
```

- **Low load + copy-heavy text:** large win (E012: 4.1×).
- **Low load + new text:** small win (1.4×).
- **High load + copy-heavy text:** reduced win (1.26×).
- **High load + new text:** loss (0.78×).

Speculation spends arithmetic to save memory reads. It pays when the arithmetic
was idle and the guesses were good.
