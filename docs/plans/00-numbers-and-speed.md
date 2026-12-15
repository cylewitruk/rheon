# Numbers and speed

Step 0 of the [roadmap](../roadmap.md): right answers that anyone can check, the same however the work is scheduled, and faster
than MLX and the reference prototype in every way that matters to a user, for models that fit in memory and for bigger ones.

**Built.** [Numbers](../design/numbers.md) has the promises, the *Native* and *Replay* profiles, what decides each difference from
the authors' code, how limits are set, and the [harness](../design/numbers.md#the-harness) that times parts of models against
other engines. On made-up GLM-5 models, every stage on the CPU is checked against the authors' code
([record](../../crates/rheon-arch-glm5/benchmarks/against-the-authors-code.md)), and on the CPU and Metal a Native prompt gives the same bytes whole,
cut around 16 and 17 rows, checked as a draft, or decoded.

What follows is open.

## Real checkpoints over long contexts

Use the [arithmetic promises](../design/numbers.md#promises) to report each family, precision,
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

Independence is claimed for a whole model only once batches, sizes around every place where a kernel changes, checked guesses and
moves between hosts have all been compared with the same conversation read one token at a time.

## Native as GLM-5's default

`Replay` is the default of GLM-5's config until `Native` has qualified; the GLM-5.3-Flash preset runs Native. The CPU has passed on
two tiny kinds of models (every stage, cuts, checked rows in `bf16`). Left:

- [ ] **Checked rows in `f32`.** Their logits are compared with decoded ones in `bf16` only
- [ ] **Real sizes.** The made-up models have 8 to 12 keys a row, the first model 2,048. With more keys, roundings weigh
  differently
- [ ] **Compressed weights,** with the authors' code on the same unpacked ones (done for made-up Qwen3.5, not for GLM-5)
- [ ] **Long runs:** recurrent states after thousands of rows, logits of fixed texts, the [quality
  test](01-baseline.md#quality-test)
- [ ] **Metal** at real sizes, with speed and accuracy
- [ ] **Fresh seeds** that nobody has looked at

A regression that repeats in any of these reopens the choice of rounding latent attention `Once`.

## What isn't checked yet

| | Left |
| ---- | ---- |
| **Picked blocks** | Compared with the authors' directly. Today rows whose blocks nearly tie are left out, and what rheon picks there is tested only in its own CPU tests |
| **Each operation** | Against a much more exact answer, with a limit set before, in public CI on any GPU. Some products, parts of Llama and one layer's experts are |
| **Models in a format new to them** | All logits, within limits. Today's tests compare the tokens picked and some [log probabilities](../design/numbers.md#qualification) |
| **Decisions** | Chosen experts and blocks with and without a margin |
| **Byte fixtures on another kind of GPU** | Skip only the comparison of bytes, and show it as skipped: recorded bytes are passed over in silence there, and MLX's become a provisional tolerance. The same inputs should still be checked for accuracy, for being the same twice, and split against whole |

## The arithmetic contract

Written down, with a version, after experiments A to D, as it must be fast: where numbers are rounded, in which order they are
added. Saved states and measurements that outlive a process then name it and the hardware profile, and one made with another is
reported when it goes on. Limits per operation are provisional until then, and are confirmed on new inputs.

**Portable** (the CPU's bytes on every tested kind of GPU) is claimed per path where tests show it. Whether it also becomes a
profile to ask for waits for the probes. What isn't portable isn't known: 12 tests differed on a second kind of GPU, and all of
them use `exp` somewhere, which shows the paths and not the culprit. Each of these is probed alone, on the CPU and every GPU at
hand: joined products and sums, division and `rsqrt`, very small numbers, the sign of zero, `bf16` rounding at halfway points,
SIMD width, the order of SIMD sums. Then `exp`.

## The scoreboard

Rows for models **that fit in memory,** where MLX is the engine to beat, first, as they are easier to measure: dense and expert
models of common sizes, one conversation and several. Then models that don't. So far there is one case, [one layer's experts for
one token](../benchmarks/backends/experts-against-mlx.md); whole runs wait for [their workloads](01-baseline.md#workloads).

| Measured for MLX, the prototype and rheon | Best possible, from the hardware |
| ---- | ---- |
| Time per kept token | At least the longest of: weights ÷ memory speed, work ÷ GPU speed, missing bytes ÷ disk speed, messages ÷ link speed |
| Prompt tokens per second, over a long prompt | The same |
| The main conversation's longest gaps (p95), with helpers | |
| Time to first token: cold prompt, follow-up | The same, for what has to be read |
| Peak memory on each host | What must be kept |
| **Largest checkpoint** that runs at a named speed, context and memory | Missing bytes per token |
| Energy per token | |

The right column is a floor: steps that must follow each other make it longer. Cold and warm runs are compared with the same
state. A comparison that can't run (MLX has no streaming) is marked as such.

## Experiments, against MLX, for speed and accuracy

A result counts [only at real sizes](../design/numbers.md#measure-first).

| | Question | So far |
| ---- | ---- | ---- |
| A | **Compressed products,** 1 to 4,096 rows: fixed pieces along the inputs, a fixed way to join them, and rows that share each read of the weights | Rows share reads ([`Fused`](../benchmarks/backends/fused-products.md), one run each). Against MLX by rows, with accuracy: open |
| B | **Experts of one token:** one launch for all, other layouts of packed weights | [One launch a matrix](../benchmarks/backends/launches-on-metal.md). Other layouts: open |
| C | **Attention over many rows,** and ranking blocks in tiles (about 13 billion comparisons in one layer of a long prompt, by estimate) | [Rows together](../benchmarks/backends/prompt-rows-together.md). Ranking in long prompts: open, with [plan 5](05-routed-layer.md#what-costs-time-in-a-step)'s |
| D | **A long prompt through a recurrent layer.** Rows depend on each other, so only its products can be shared | Open |
| E | **`exp`** that is portable | One exists for [choosing tokens](../design/text-and-serving.md#choosing-tokens). In layers: open |
| F | **Reading the weights early enough** that loads are hidden | Open |
| G | **What the GPU waits for** between kernels | [Around a call](../benchmarks/backends/launches-on-metal.md#where-a-call-waits). Between kernels: open |
| H | **Newer GPUs' matrix hardware,** when there is one | Open |
| I | **Relaxed math,** per kernel: Metal may join and reorder sums there. Strict and relaxed builds of the same kernels, with their other choices kept (`fast::exp`, contraction), for speed and for how far they are from the exact answer. A relaxed kernel is another arithmetic, with its own checks, for backward passes too | [No faster](../design/backends.md#kernels) for products of experts, and settled there. Other kernels, accuracy and backward passes: open |
| J | **Keeping memory in place:** residency sets, `mlock` of the slots, and neither, with the same slots, budget and recorded accesses, larger than memory and under pressure. What was really locked, page-ins and p95 gaps are recorded, as the system may put residency off. The system's limit on wired memory stays as the user set it | [Residency sets](../benchmarks/experts/memory-kept-ready.md), with every expert loaded. `mlock`, and all of it under pressure: open |

## Order

| | What | Needs |
| ---- | ---- | ---- |
| 1 | [Real checkpoints over long contexts](#real-checkpoints-over-long-contexts), and with them Native's list | Free hosts |
| 2 | The scoreboard's next rows | Free hosts |
| 3 | Portability probes; what is open of experiments A to D | Free GPUs |
| 4 | The contract, version 1; accuracy limits confirmed | 3 |
| 5 | Kernels one by one in place of MLX's in normal use, each when it is faster and right, with its scoreboard row | 4 |
