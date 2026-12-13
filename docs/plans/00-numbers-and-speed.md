# Numbers and speed

Step 0 of the [roadmap](../roadmap.md). It changes what rheon aims at, so it comes before everything else.

## The goal

rheon is a general engine for language models: for those that fit in memory, and for those that don't.

1. **Faster than MLX and the prototype,** in every way that matters to a user, with either kind of model.
2. **Bigger models** than the memory should allow, as a capability that costs nothing when it isn't used.
3. **Right answers,** which anyone can check.

Until now, the goal was the same bytes as a private prototype and MLX. Nobody else can check that, it holds on one kind of GPU, and it ties us to MLX's choices.

## Who decides what is right?

| Question | Decided by |
| ---- | ---- |
| What does the model compute? | **The model's authors:** their public code, at a fixed version |
| What do compressed weights mean? | **The format.** For MLX's formats, MLX's definition of a weight |
| In which order are numbers added? | **rheon** |

## Promises

For supported models and settings. What [anyone plugs in](15-composable-models.md#an-interface-for-odd-ideas) has the promises that its tests show.

| | Promise | When |
| ---- | ---- | ---- |
| 1 | **Right:** close to the authors' code, within published limits | Always |
| 2 | **Repeatable:** same input, settings, version and hardware: same bytes | Always |
| 3 | **Independent:** how a prompt is cut, who shares a step, what is in memory and which *qualified* host computes a part changes nothing | The goal for normal use. Claimed once its tests pass |
| 4 | **Portable:** the same bytes on every tested kind of GPU and on the CPU | An option |
| 5 | **Replay:** the bytes of MLX, or of a recorded run | A test tool |

**A host is qualified for an operation** if it gives the same bytes as the others that may do it. Two different GPUs may qualify for experts and not for attention. That is measured and reported; work goes wherever it is put either way.

Saved states carry the version of the arithmetic and of the hardware profile; one made with another is reported when it goes on.

### What promise 3 gives us

Guessing ahead, prompt windows, reused prompts, helpers and several hosts are only allowed if they change nothing. With promise 3, only the *tokens* matter, and not how they were read. So the plans need no record of cuts for the numbers' sake. (They still need to know the model, what was read, what is held, and what is left of an interrupted prompt.)

### It isn't true yet

| Breaks it | Today | Plan |
| ---- | ---- | ---- |
| **Two ways of attention** | A row with many keys is computed one way when decoded or in a short prompt, and another way in a prompt of over 16 rows | Choose by the keys that *this row* sees, never by the prompt's length |
| **Padding** | More places than keys could change how a row's numbers are added | A row adds the same way, padded or not |
| **Rounded weights, stacks, split products** | Chosen by the number of rows | Replay only |
| **Kernels chosen by shape** | Some products add in another order for another number of rows | Fixed pieces and a fixed way to join them. A row that really has another number of *keys* may use another kernel |

**The first test** finds the bug: one row past `topk`, reached by decoding, in a chunk of 16 and in a chunk of 17. Chosen blocks, results, states and next scores have to be the same bytes.

**It isn't enough to claim the promise.** That takes batches, sizes around every place where a kernel changes, checked guesses, and moves between hosts, all compared with the same conversation read one token at a time. The configurations that passed are published.

If promise 3 costs speed somewhere, the cost is measured, shown and decided there.

## Differences from the authors' code

Their text model was read in full: Transformers 5.22.2, `glm5_next`, with `eager` attention and experts, on PyTorch 2.15.0 and one CPU thread. It was also run on tiny made-up models. Every stage of rheon's CPU got *their* inputs, so a difference shows where it begins.

| Compared | Result |
| ---- | ---- |
| Names of a checkpoint's tensors, stacks and transposes | Agree: their loader takes the same checkpoint |
| `f32`, every stage | Apart by at most about `1e-5` of the row's largest value |
| `bf16`, the activations that every stage makes, except latent attention's | At least 99% of the values of each kind of stage are equal, over a run |
| `bf16`: the `f32` numbers of shortcuts and routes; the picks | Within `2^-15`; the same experts |
| `bf16`, latent attention: largest difference in a row, relative to its largest value. Worst rows per layer, in two models, with the roundings of replays and without the tie | 0.8% to 2.3%. Their `bf16` is 0.3% to 4.5% from their own `f32` |

**So their `bf16` bytes aren't a goal.** In latent attention, what differs is noise of one size in both. What counts is the distance to a more exact answer: their `f32`, with the same inputs and the same keys.

| Difference | What was found | Native profile |
| ---- | ---- | ---- |
| **Latent attention.** Theirs expands keys and values first, and rounds keys, scores, scaled scores, weights and the sum. Ours moves the query and the result through the head's matrices, and rounds `Once`, or `Staged` | Rows read in a prompt: `Once` and theirs are about equally far from the exact answer. Decoded rows: `Once` is closer. Our order of products with *their* roundings is further away than either | **`Once`, for every row.** It rounds least, and doesn't depend on how a prompt is cut |
| **Delta attention.** Theirs keeps the unit vectors `q` and `k` in `f32`, ours rounded them | Ours was further from the exact answer. Without that rounding both are the same | **`f32`** |
| **Block scores.** Theirs are `f32`, from the `bf16` queries and pooled keys on. Ours rounded each head's score, weight and sum | Other blocks in some rows, where scores are close | **`f32`,** with their two scales |
| **Pooled keys.** Theirs round the softmax, then each product, then the sum | Within the measurements above | **Ours,** rounded once |
| **One pick.** Theirs is divided by its sum, if weights are normalized | Other weights | **Theirs** |
| **Exact ties.** Theirs takes any. Tiny models have many, because `relu` makes scores of 0 | One such row was 41% from the exact answer, with other, equally good blocks | **The lower number** |
| **Division.** Theirs divides by lengths, ours multiplies by reciprocals. Theirs reads prompts in chunks of 64 rows, ours row by row | Last digits of `f32` | **Ours** |
| **Without the unfinished block** (`tail` off). Theirs reads complete blocks only, even when there are few keys, and its first rows read everything evenly | Other answers | **Refused** |

Their config has settings that rheon ignored:

| Setting | Decision |
| ---- | ---- |
| `indexer_types`, `index_topk_pattern`, `index_topk_freq`, `index_skip_topk_offset`, which let a layer reuse the choice of the one before | Read as theirs are. A latent layer that reuses a choice is refused |
| `linear_*` beside `linear_attn_config`, and a lower bound of nothing | Read as theirs are. A decay without a lower bound is refused |
| `attention_bias`, `tie_word_embeddings`, other activations than `silu`, shared key heads, unknown layer types | Refused |
| Defaults: `index_kpool` 16, `n_shared_experts` 1, `swiglu_limit` 10. A limit of 0 makes products of 0 | Theirs. This changes what such a config means in rheon, also in replays |

The public checkpoint of the first model uses none of those that changed.

### The native profile

`Profile { Replay, Native }` says where layers round. A model's config chooses it, and passes it on to its families. The router's rule for one pick follows it, too. `Replay` is the default **until `Native` has qualified:**

- [x] CPU: every stage against their code, the cut test, verified rows, with two tiny kinds of models
- [ ] **Real sizes.** These models are tiny, with 8 to 12 keys a row where the first model has 2,048. With more keys, roundings weigh differently
- [ ] **Compressed weights,** with their code on the same unpacked ones
- [ ] **Long runs:** recurrent states after thousands of rows, logits of fixed texts, the quality test
- [ ] **Metal** at real sizes, with speed and accuracy. The GLM-5.3-Flash preset runs Native
- [ ] Fresh seeds that nobody has looked at

A regression that repeats in any of these reopens the choice of `Once`.

Product limits belong to replays, so a native model with limits is refused. So is native attention that rounds in stages.

### Real checkpoints over long contexts

**Open.** Use the [arithmetic promises](../design/numbers.md#promises) to report each family, precision,
profile, backend and placement separately. Start with real GLM-5.3-Flash and Qwen4 checkpoints. Pin the authors'
code, checkpoint digest, unpacking, inputs, settings and engine revision. Fix the limits before looking at
held-out texts. Record unavailable paths and the longest context actually checked.

1. Feed identical token ids through long prompts and continued decode. Sample before and after chunk, kernel,
   cache-growth and selection boundaries and far into the run. Compare full logits, intermediate activations,
   recurrent state, cache rows, expert and block picks against the public reference on the same weights.
   Record margins near ties. On divergence locate the first layer and row and replay that operation with
   identical inputs. Report worst error and drift with position even when greedy ids agree.
2. Separately test the three promises: the same run twice, byte for byte; independence, against a one-rank
   run one token at a time; and portability, against the CPU's bytes where it is claimed. Vary cuts,
   batches, checked guesses, residency and uneven splits on emulated ranks and supported CPU, Metal and
   [CUDA](25-cuda.md#device-evidence) paths. Hold arithmetic fixed. Demand byte equality for claimed
   independence and portability. Use the stated accuracy bounds for other Native comparisons.
3. Publish the matrix of passes, differences and untested cells with fixture revisions and replay instructions.
   Qualify only the operations, shapes and hosts that passed. Keep the quality test for any new default.

### Tests

`generate.py` (in `arch-glm5`) makes checkpoints of made-up numbers, runs their code on them, and records every stage. It imports their code and copies none.

| Test | Limit |
| ---- | ---- |
| **Each stage,** with their inputs | `f32`: within `2^-15` of the row's largest value. `bf16`: within `2^-6`, and at least 99% of the activation values of each kind of stage equal. Latent attention in `bf16` is in the next test |
| **Attention in `bf16`,** against the more exact answer | On average at most 1.15 times as far as theirs, per kind of layer, for prompts and for decoded rows. No row is further than twice theirs plus `2^-6`. Rows whose blocks nearly tie are left out, and may be a tenth of those that have a choice (3 of 44 and 3 of 46 today). What rheon picks *in* those rows is only tested in its own CPU tests. Comparing picked blocks with theirs directly is still open |
| **Experts** | The same picks |
| **A whole run,** nothing forced, `f32` | Logits within `2^-12`. The script makes sure that no choice is near a tie |
| **Near ties** | Blocks that differ only after rounding: `Native` reads other ones than `Replay`, and those that the formula says |
| **Cuts,** `f32` and `bf16` | A prompt whole, in pieces around 16 and 17 rows, and decoded: the same logits, states and caches. Verified rows: the same logits. Every byte |
| **Settings** | Each one above |

Limits were set by looking at two models (`f32` and `bf16`). `bf16_confirm`, `long` (65 rows, for their chunks of 64) and `one_pick` are others.

## Checking "right"

Fixed first: the version of the authors' code, which of its paths (the simplest one), types, and the checkpoint.

| Level | What is compared | Where |
| ---- | ---- | ---- |
| **Formulas** | Every layer and the scores of small made-up models, in `f32` *and* `bf16` | Public CI |
| **Compressed weights** | Their code with the same *unpacked* weights as ours | Public CI |
| **Each operation** | Against a much more exact answer, with a limit set before | Public CI, on any GPU |
| **Decisions** | Chosen experts and blocks, with and without a margin | Public CI |
| **Long runs** | Recurrent states after thousands of rows; scores on fixed texts | By hand, recorded |
| **Answers** | The [quality test](01-baseline.md#quality-test), before a new way becomes the default | Before releases |

**Limits** are set per operation, before it is measured, and checked on inputs that weren't used to set them:

- for a sum of products, relative to the sum of their sizes (`Σ|x·w|`), so that terms that cancel don't make it impossible;
- a small absolute limit near zero;
- for choices against the authors' code: another pick is allowed only among candidates that are closer to the cut-off than the scores' allowed error. *Within* rheon, picks must be the same, even at an exact tie.

Limits are provisional until experiments A to D are done, and are then confirmed on new inputs.

## rheon's own arithmetic

A written contract with a version. It says where numbers are rounded and in which order they are added. It is written *after* the experiments, as it must be fast.

| Mode | The CPU is |
| ---- | ---- |
| **Portable** | The exact answer, byte for byte |
| **Native** (a GPU's own functions) | A check on accuracy, since two GPUs may each be right and differ |

**What isn't portable?** Not known yet. 12 tests differed on a second kind of GPU, and all of them use `exp` somewhere. That shows the paths, not the culprit. So first each of these is probed alone, on the CPU and every GPU at hand: joined products and sums, division and `rsqrt`, very small numbers, the sign of zero, `bf16` rounding at halfway points, SIMD width, the order of SIMD sums. Then `exp`.

## Measure first, then experiment

The **scoreboard** comes before kernel work, so that we work on what costs time. Known so far, from the prototype: a call for experts took about 2 ms, for 0.15 ms of weight traffic. Long prompts also pay for copied caches, and for ranking blocks (about 13 billion comparisons in one layer, by estimate). A faster product alone fixes none of those.

It has rows for models **that fit in memory,** where MLX is the engine to beat, and for models that don't. The first is easier to measure, so it comes first: dense and expert models of common sizes, one conversation and several.

| Measured for MLX, the prototype and rheon | Best possible, from the hardware |
| ---- | ---- |
| Time per kept token | At least the longest of: weights ÷ memory speed, work ÷ GPU speed, missing bytes ÷ disk speed, messages ÷ link speed |
| Prompt tokens per second, over a long prompt | The same |
| The main conversation's longest gaps (p95), with helpers | |
| Time to first token: cold prompt, follow-up | The same, for what has to be read |
| Peak memory on each host | What must be kept |
| **Largest checkpoint** that runs at a named speed, context and memory | Missing bytes per token |
| Energy per token | |

The right column is a floor: steps that must follow each other make it longer. The scoreboard starts with single layers, which can be measured today, and gets rows for whole runs as they become possible. Cold and warm runs are compared with the same state. A comparison that can't run (MLX has no streaming) is marked as such.

### Experiments, against MLX, for speed and accuracy

| | Question |
| ---- | ---- |
| A | **Compressed products,** 1 to 4,096 rows: fixed pieces along the inputs, a fixed way to join them, and rows that share each read of the weights |
| B | **Experts of one token:** one launch for all, other layouts of packed weights |
| C | **Attention over many rows,** and ranking blocks in tiles |
| D | **A long prompt through a recurrent layer.** Rows depend on each other, so only its products can be shared |
| E | **`exp`** that is portable |
| F | **Reading the weights early enough** that loads are hidden |
| G | **What the GPU waits for** between kernels |
| H | **Newer GPUs' matrix hardware,** when there is one |
| I | **Relaxed math,** per kernel: Metal may join and reorder sums there. Everything is compiled in safe mode today. Strict and relaxed builds of the same kernels, with their other choices kept (`fast::exp`, contraction), for speed and for how far they are from the exact answer. A relaxed kernel is another arithmetic, with its own checks, for backward passes too |
| J | **Keeping memory in place:** residency sets, `mlock` of the slots, and neither, with the same slots, budget and recorded accesses, larger than memory and under pressure. What was really locked, page-ins and p95 gaps are recorded, as the system may put residency off. The system's limit on wired memory stays as the user set it |

A to D come before version 1 of the contract. A result counts only at real sizes, with weights larger than the GPU's caches, and at the clock that real decoding has.

**Nothing ships that makes a row of the scoreboard worse** beyond noise, unless another gains more and that is written down.

## Models that fit in memory

Nothing of the streaming machinery may slow them down.

| Model | Has no |
| ---- | ---- |
| Without experts | Catalog, store, slots or router stops, at all |
| With experts, all in memory | Loading, slots or waits for them. It still routes, and several hosts still send. Today the CPU has to read the route; a GPU that picks by itself removes that stop, and is [plan 5](05-routed-layer.md)'s question |

Everything below that isn't about loading is for them, too: kernels, launches, prompts, caches, guessing, helpers.

A second, small model family that fits in memory is added early ([roadmap](../roadmap.md#order)). One model alone, and a huge one, can't show that the engine is general or fast.

## Models that don't

In the order that the scoreboard's limits suggest:

1. Read only what is needed, early ([loading](06-loading-experts.md)).
2. Share the model over hosts ([expert parallelism](03-expert-parallel.md)).
3. Read each expert once for many tokens ([windows](08-prompt-windows.md), [helpers](09-helpers.md)).
4. Keep more in the same memory: packed forms only, no copies, small caches.
5. Fewer bytes for the same answers: lossless packing.
6. What may change answers, after the [quality test](13-may-change-answers.md).

## What happens to what exists

| Now | Then |
| ---- | ---- |
| MLX's kernels and byte fixtures | **Replay:** the qualified baseline. New kernels replace them in normal use one by one, when they are faster and right |
| Byte fixtures on another kind of GPU | Only the comparison with those bytes is skipped there, and shown as skipped. The same inputs run on every GPU and are checked for accuracy, for being the same twice, and for being the same split and whole |
| Rounded weights, product limits, coverage | Replay |
| The exact traits (`ExactOn`, `ExactMoe`, …) | Promise 3, for a named arithmetic and qualified hosts |

Replay keeps its value: the first difference is found quickly, and measured quality of the prototype carries over *to Replay*. A new default needs its own quality test.

## Order

| | What | Needs |
| ---- | ---- | ---- |
| 1 | Formula and decision checks against the authors' code; the [differences](#differences-from-the-authors-code) | CPU, their code in a test environment |
| 2 | The cut test (decoded, 16, 17 rows), and choosing attention by a row's own keys | CPU, then a GPU |
| 3 | First rows of the scoreboard | Free hosts |
| 4 | Portability probes; experiments A to D | Free GPUs |
| 5 | Contract, version 1; accuracy limits | |
| 6 | Kernels one by one, each with its scoreboard row | |

[Piece 7](../design/backends.md) is built. Promise 3 is claimed for whole models only when all of the tests [above](#it-isnt-true-yet) pass, batches and placement included.
