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

**A host is qualified for an operation** if it gives the same bytes as the others that may do it. Two different GPUs may qualify for experts and not for attention. If they don't qualify, work stays where it is, and the promise is made for that fixed split only.

Saved states carry the version of the arithmetic and of the hardware profile. They go on only where that is the same, or qualified.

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

## Differences from the authors' code that we know

| Difference | Matters for the first model? | What to do |
| ---- | ---- | ---- |
| With one expert per token, theirs still divides by the sum, and ours doesn't | No, it uses 8 | Follow theirs |
| Block scores: theirs are computed in `f32` up to the choice. Ours round in between, as the prototype does | **Yes.** It can choose other blocks near a tie | Follow theirs. A faster, less precise way would be a candidate of its own, with its own speed and quality test. The old way stays in Replay |
| Attention: theirs multiplies, *then* scales, takes the softmax in `f32`, rounds the weights to the activation type, and applies them. Ours has two other ways, and scales first | **Yes,** in the last digits | One way for every row, with their roundings. Keys in a fixed order. A faster one-pass way is tried against it later |

The rest of their code has been read only in part, and no numbers were compared yet.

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
| 1 | Formula and decision checks against the authors' code; the two known differences | CPU, their code in a test environment |
| 2 | The cut test (decoded, 16, 17 rows), and choosing attention by a row's own keys | CPU, then a GPU |
| 3 | First rows of the scoreboard | Free hosts |
| 4 | Portability probes; experiments A to D | Free GPUs |
| 5 | Contract, version 1; accuracy limits | |
| 6 | Kernels one by one, each with its scoreboard row | |

[Piece 7](../design.md#piece-7-residual-and-a-small-glm-5) goes on meanwhile. It claims promise 3 for whole models only when all of the tests [above](#it-isnt-true-yet) pass, batches and placement included.
