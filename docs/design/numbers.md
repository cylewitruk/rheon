# Numbers

## Who decides what is right

| Question | Decided by |
| ---- | ---- |
| What does the model compute? | The model's authors: their public code, at a fixed version |
| What do compressed weights mean? | The format. For MLX's formats, MLX's definition of a weight |
| In which order are numbers added, and where are they rounded? | rheon |

Bytes of other engines are not a goal: nobody else can check them, they hold on one kind of GPU, and they tie rheon to that
engine's choices.

## Promises

rheon promises accurate results, for supported models and settings. What anyone plugs in has the accuracy that its tests show. Equal
bytes are tested where the table says so, not promised.

| | Compared with | How closely |
| ---- | ---- | ---- |
| **Promised: accurate** | The authors' public code, at a fixed version | Within limits set per operation |
| **Tested: repeatable** | The same run on the same hardware | Every byte by default; within limits where a kernel changed on purpose |
| **Tested: moved work** | The same steps with data or work elsewhere, on a device that runs the same kernels | Every byte by default, as above |
| **Tested: consistent** | Other cuts, batches, hosts or backends | Within limits per operation; whole models are recorded |
| **Replay** | A recorded run of MLX or the reference prototype | Every byte, on the GPU it was recorded on. A test tool |

- **What may change a result.** How a prompt is cut, who shares a step, guessing ahead, the host or backend that computes a part, and a
  new kernel may change the last digits, and so a chosen token. This is most likely where two tokens, or two experts or blocks inside the
  model, score almost the same.
- **The same run** means the same input, steps, seed, settings, version and hardware, and the same split of work between devices. A
  difference is investigated, as it can reveal a race or memory that was never set. It is accepted if a kernel changed on purpose, and the
  test then compares within limits, or runs without that kernel.
- **Moved work** is compared between devices that run the same kernels. A Linux and a macOS CPU count as different devices, as their
  results [differ in the last digits](../benchmarks/routed-hosts/every-byte-on-four-hosts.md).
- **Replay** finds the first difference quickly and keeps the measured quality of the run it replays. It never decides what is
  right.
- A new default needs its own quality test; Replay's measured quality doesn't carry over to it.

## What correctness needs

These rules are exact, whatever is promised. The code is wrong without them, and no limit replaces them.

1. **A decision is made once and shared.** One rank picks experts and their weights, blocks and tokens, and sends them to the others.
   Ranks that each keep a copy of a shared sum add its parts in rank order, as [`Group`](cluster.md) does, so that their copies agree.
2. **A training step's backward pass uses the numbers of its own forward pass.** It keeps them, or computes them again to the same bytes.
   Where experts are trained, their owners compare the weights of picks by their bits, and refuse a mismatch.
3. **Stored bytes come back unchanged:** experts read from disk or from another copy, saved states, term files and saved training runs.
4. **After a rejected guess, the check's decision stands,** including the token that replaces the guess. If the state has to be rebuilt
   from the accepted tokens, its last digits may differ, and later tokens follow the rebuilt state.
5. **Values of other conversations, and later tokens, never enter a row's sums.** Other conversations may change which kernel runs, and so
   the last digits.

Ties are decided by the lower number: the lower expert id among equal router scores, the lower position among equal block scores.

## Arithmetic

`rheon_core::arithmetic` says how operations calculate where more than one way is right.

| Type | Values | Meaning |
| ---- | ---- | ---- |
| `Profile` | `Replay` (default), `Native` | Where layers round when the model's code leaves a choice. `Replay` follows the engine that runs are replayed from. `Native` is rheon's own: it rounds as seldom as the model's code or less, and a row rounds by what it reads itself, never by the rows it shares a step with |
| `WeightArithmetic` | `Stored` (default), `Rounded`, `Fused` | Which weights a product with a quantized matrix uses: as stored, rounded to the product's type first, or as stored in an order the backend chooses by the matrix alone, so that many rows equal each alone |
| `RecordArithmetic` | One `WeightArithmetic` per matrix of a record | A matrix without a choice is `Stored` |

- A model's config chooses the profile and passes it to its families; the router's rule for a single pick follows it. GLM-5's
  config, read alone, defaults to `Replay`; through the builder its family's option (`model.profile`) defaults to `Native`, as GLM-5.3-Flash's
  preset runs; Qwen3.5 is built `Native`.
- DeepSeek-V4.1's config defaults to `Replay`: its index rounds as the authors' code does, and its read weighs picks in blocks of 64,
  each weight rounded to `bf16` for its product with the value, as the authors' kernel does. `Native` scores the index in `f32` and
  reads `Wide`.
- DeepSeek-V4.1's roundings to FP8 (products' inputs, window rows) and to FP4 (entries, the index's queries and keys) are the model's
  own in both profiles: it was made with them.
- In `Native`, GLM-5's forward products are `Fused`, except those of heads' maps and the index's gate, which isn't quantized, and
  attention rounds `Once` for every row.
  Native attention that rounds `Staged` is refused (`rheon_layers::attn`).
- In `Replay`, GLM-5's products use their weights as stored.
- A model composed in code chooses its products' weights in its descriptions, which its family's spec builder makes of the profile
  ([composition](composition.md#models-composed-in-code)). Qwen3.5's, Qwen4's, Llama's and DeepSeek-V4.1's keep them stored in
  both profiles.
- Profile support depends on the operation. CUDA supports both profiles for DeepSeek-V4.1 but requires
  `Native` for recurrence and once-rounded latent reads.
- When rounding a block produces a NaN, the CPU and device kernels write the canonical quiet NaN
  (`0x7fc00000` in `f32`). This keeps zero times an infinite scale independent of the host CPU.
- *Constraint, not built:* profiles carry no version yet. Saved state and measurements that outlive a process must name the
  arithmetic, and the hardware profile, they were made with.

## Qualification

Where a row's bytes don't depend on its batch or on how its prompt is cut, the code records it. This describes the kernels of today. It is
[not a promise](#promises), and a new kernel doesn't have to keep it.

- **Exact traits** record that a family's kernels give a row the same result whatever other rows, or how many, share the
  call. `ExactOn` (`rheon-core`) is the engine-level bound; families claim `ExactLinear` (biased products too), `ExactFeedForward`,
  `ExactResidual`, `ExactMoe`, `ExactRoutes` and others in their modules of `rheon-layers`. Fixtures prove the claim; the trait only
  records it. Experts run by parts are exact where their formula takes the same steps for every call (`ExactFormula`) and the
  backend's steps are (`ExactExpertSteps`): the CPU claims them; CUDA implements the steps without claiming the trait.
- **A piece claims it too** (`ExactPiece`, `rheon-decoder`): under fixed arithmetic and the same history, the rows it writes and the
  states it updates don't depend on the rows beside it nor on how a prompt is cut, where the backend's families it runs claim theirs. A
  model composed in code is exact (`ExactModel`) where each piece it chose claims it, and its decoder (`ExactOn`) where its experts'
  part, residuals and terms do too, dense or routed. A model made by hand claims `ExactModel` itself. Arithmetic chosen by a step's
  shape isn't part of any claim: GLM-5's latent attention claims it, yet its replays round by a step's rows, so what it claims holds
  in `Native` only, per path and host.
- **Where it is claimed:** a type's claim isn't a device's qualification; tests that compare bytes are. On the CPU, `ExactOn` holds for
  Llama, Qwen3.5 and Qwen4, dense and with experts, each with cut tests that compare bytes, and for GLM-5 by its own claim. CUDA's families claim exact
  forms too. GLM-5 is `ExactOn` there by a type check. [Device tests](../status.md#gpu-correctness) cover specific paths.
  Dense Qwen4 isn't `ExactOn` CUDA, whose gated streams claim nothing. On Metal, `ExactOn` holds for models of dense weights, gated
  feeds included: Llama, Qwen3.5 and Qwen4, dense and with experts, routed on the host or by the preset's packed route, each with cut
  tests that compare bytes, and GLM-5 by a type check, its cut tests running the same products on unquantized matrices read as
  `Affine`. Not in `Affine`: a rounded product's parts depend on the number of rows, so Metal claims no `ExactLinear<Affine>`. A
  decoder with experts also asks its experts' part to claim it, its way to run (`ExactExperts`), its route (`ExactRoutes`; a packed one
  where the backend claims `ExactPackedRoutes`, as the CPU and Metal do) and its runner (`ExactRouted`), `B`'s residuals
  (`ExactResidual`) and its terms (`ExactTerm`). DeepSeek-V4.1's model isn't exact: its attention claims nothing.
- **Shared tests of the claims:** `rheon-testing`'s contract checks a backend's norms (`norms_contract!`) and feed-forward layers
  (`feeds_contract!`) row by row, byte for byte, in every kernel the backend picks; in `f32` its values give other bytes when a
  layer's sums are reversed along either width, in every shape and layout tested.
- **Tests show where bytes are equal:** for which shapes, widths and hosts. Two kinds of GPU may give the same bytes for experts and not
  for attention. Work goes where it is placed either way; what is equal is measured and reported.
- **Native on made-up GLM-5 models:** on the CPU and Metal a prompt gives the same bytes whole, cut around the 16 rows that replays
  tell apart (at 16 and at 17), checked as a draft, or decoded (`rheon-arch-glm5`'s `tests/model.rs` and `tests/devices.rs`).
- **A model in a format new to it** compiles where a backend has the layers. It counts as running once a made-up folder of it has
  run to logits within the limits, and as running a real checkpoint once one has. Today's tests of such pairs compare the tokens
  picked and the log probabilities of some of the likeliest, not yet all logits.
- **A format may carry arithmetic.** `BlockFloat` rounds a product's input where `quantization_config` says `dynamic`. DeepSeek-V4.1
  read as `Affine` leaves that rounding out and keeps those of its own code, so right is there the authors' code on the same
  weights, unpacked, without that rounding.

### How rows stay independent today

- Expert outputs are kept per pick and combined in the architecture's order, rounded at fixed points (GLM-5:
  `CombineOrder::ExpertId`, ascending id, the shared expert added last).
- A row's arithmetic is chosen by its own keys and sizes, not by how many rows share a call. `Replay` breaks this on purpose:
  GLM-5's replays round prompt chunks of more than 16 rows `Staged` and short ones by row, as the replayed engine does.

## Differences from the authors' code

GLM-5's text model was read in full against the authors' code (Transformers `glm5_next`, `eager` attention and experts, on
the CPU), on tiny made-up models, with every stage of rheon's CPU given the authors' inputs. In `f32` every stage agrees to
about `1e-5` of the row's largest value. In `bf16`, latent attention differs by noise of the same size as the authors' own
`bf16` differs from their `f32` ([measured](../../crates/rheon-arch-glm5/docs/against-the-authors-code.md)). So the measure is the distance to a
more exact answer (their `f32`, same inputs and keys), and the native profile settles each difference by it:

| Difference | Native |
| ---- | ---- |
| Latent attention: theirs expands keys and values and rounds at each stage; rheon moves the query and result through the head's matrices | Rounds `Once`, for every row: closest to the exact answer, and independent of cuts |
| Delta attention: theirs keeps unit `q` and `k` in `f32` | `f32`, as theirs |
| Block scores: theirs are `f32` | `f32`, with their two scales |
| Pooled keys: theirs round the softmax, each product and the sum | Rounded once |
| A single pick: theirs is divided by its sum when weights are normalized | Theirs |
| Exact ties: theirs takes any | The lower number |
| Division: theirs divides by lengths | Multiplies by reciprocals |
| An index without the unfinished block (`tail` off) | Refused |

Config settings rheon would otherwise ignore are read as theirs are, or refused: a latent layer that reuses the previous
layer's choice (`indexer_types`, `index_topk_*`), a decay without a lower bound, attention biases, tied embeddings, key heads
that query heads share, unknown layer types and activations other than SiLU are refused. Defaults (`index_kpool` 16,
`n_shared_experts` 1, `swiglu_limit` 10, where 0 makes products of 0) are theirs.

`Replay` stays GLM-5's config default until `Native` has qualified at real sizes, with compressed weights, over long runs and
on every backend. A regression that repeats there reopens the choice of `Once`.

### Qwen3.5 and Qwen4

Their reference is transformers (`qwen3_5_moe`; `qwen4`, `qwen4_moe`, `qwen4_exp`, and `MtpModel` for the layer that guesses). MLX is what
a real Qwen3.5 checkpoint's runs can be replayed against, and llama.cpp a comparison; neither decides. Both are built `Native`, the
distances are recorded for [Qwen3.5](../../crates/rheon-arch-qwen35/docs/against-the-authors-code.md) and
[Qwen4](../../crates/rheon-arch-qwen4/docs/against-the-authors-code.md), and rheon differs on purpose here:

| Difference | Native |
| ---- | ---- |
| Equal scores of the index's blocks: their `topk` leaves open which wins, and scores of 0 are common | The earlier block; a score that isn't a number is the worst |
| Rotation: theirs rounds `cos`, `sin` and each step to `T` | Rounds once |
| The softmax's weights: their eager attention rounds them to `T` before the values | Not rounded |
| The n-grams' gate: theirs rounds each step to `T` | `f32` through, rounded once |
| The rows of the layer that guesses: their `MtpCache` counts them from one, so that on a prompt a pair's picks reach the next pair's row, a later one | Counted from zero, so the index is causal as the trunk's is; the fixtures run theirs on a plain cache, which is too |

### DeepSeek-V4.1

Its reference is the code published with the checkpoint, `inference/model.py`, `engram.py` and `kernel.py` of
`deepseek-ai/DeepSeek-V4.1-Flash-1017` at `08c8657f02291e11b6f6b63e0e16014f8e748518`, which its README calls the reference
implementation; transformers had no `deepseek_v41` type on 2026-12-09 (5.27.0 and its main branch). It reads one prompt from place 0,
then a token a step, as its writes after place 0 assume one token; prompts cut anywhere are compared within rheon.

Where to look in it: the compressor `model.py:461-485`, the index's scores `551-558`, its picks `564-581` and candidates `584-611`, YaRN
`376-389`, the read `kernel.py:324-382`, hyper-connections' projection `model.py:953-957` and what the head reads `1271`, an expert's
weight `843-853` and the experts' sum `894-906`, the head's logits `1010-1014`, the n-gram gate `350-365`.

**Provisional:** its kernels are TileLang, for CUDA. The fixtures replace the six of them by torch functions that follow their
arithmetic, and no distance here is settled until those are
[checked against the kernels' own outputs](https://github.com/cylewitruk/rheon/issues/170).

`Replay`, which its config and its builder's family take, follows the reference, and differs here:

| Theirs | rheon's | Measured |
| ---- | ---- | ---- |
| The order of `f32` sums that their code leaves to torch, and torch's `exp`, `sin` and the like | In order from `+0`, with the system's functions | A made-up model's logits: within 10^-6 of a row's largest (one row at 2.9 · 10^-5 on another prompt). A cut of the real checkpoint's: no error in any with theirs taken in rheon's order and rheon following their picks; with their code as it is, a median of 0.10 of a row's largest on the long prompt and 0.17 on the short one |
| Exact ties of candidate blocks, entries or experts: any | The earlier | On the cut, every selection that differs is one: 1,312 rows of picks and 2 of experts |
| Which block of 64 a pick is weighed in: a prompt shorter than the window narrows the window's slots, and a decoded row whose window isn't full lists its empty slots first | A source's slots are always its picks' width, picks first, so that a row's blocks follow from the row alone | Not apart. The same for a prompt at least as long as the window, and every row decoded after it; for shorter ones a weight may round otherwise |
| The grouped output `wo_a` converted to `bf16` (`convert.py:157`), its input rounded in place (`model.py:784-789`) | A product of FP8 as stored, which rounds its input | The same values: every layer's attention to the bit |
| Routed experts converted to FP8 (`convert.py`), −0 as +0 | FP4 as stored | Exact wherever [the scales of a block are near enough](../../crates/rheon-arch-deepseek4/docs/against-the-authors-code.md#parts-alone-on-the-cpu) |

`Native` differs in two more, and its whole distance isn't measured:

| Theirs | `Native` | Measured, each apart |
| ---- | ---- | ---- |
| The index rounds each product, head weight, term and sum to `bf16` (`model.py:551-558`) | `f32` through | Each score within 0.017 of its terms' magnitude, the same choices by the score-error rule |
| The read weighs picks in blocks of 64, each weight rounded to `bf16` before its value (`kernel.py:324-382`) | `Wide` | Over the picks of `Replay`'s index, every layer's attention is, bit for bit, theirs with the kernel's weights kept in `f32`. In a made-up model that one step changes later layers enough to move greedy tokens |

The records: [a made-up model](../../crates/rheon-arch-deepseek4/docs/against-the-authors-code.md) and [a cut of the real
checkpoint](../../crates/rheon-arch-deepseek4/docs/a-cut-of-the-checkpoint.md), with how far Metal is from the CPU on both.

## Testing and conformance

| | What is compared | Where |
| ---- | ---- | ---- |
| Accurate | Every stage of made-up models against the authors' public code, in `f32` and `bf16`; compressed weights against their code on the same unpacked weights; each operation against a more exact answer; chosen experts and blocks | CPU, and the GPUs in CI |
| Accurate, long | Recurrent states after thousands of rows, scores on fixed texts, a quality test before a new default | By hand, recorded |
| Repeatable | The same run twice | Today one whole-model test and the choice of tokens. [The others](https://github.com/cylewitruk/rheon/issues/656) aren't written yet |
| Moved work | Stores, saved states, and experts or parts on another device or rank, against the same steps without them | CPU with emulated ranks, and the hardware that ships it |
| Consistent | Schedules against the same conversation read one token at a time: a prompt whole, in pieces around kernel and rounding boundaries, and decoded; each backend against the CPU | CPU with emulated ranks, and every backend. Many of these tests compare bytes today |
| Replay | Golden fixtures and captured runs, byte for byte | Only on the GPU they come from. Required on another kind of GPU, not yet established by the tests: skip only the byte assertion and report it as skipped, and still check the same inputs for accuracy, repeatability and split against whole (today the fixture helper skips the byte assertion and says so on standard error, and the other checks are each test's own) |

- **Four checks of accuracy:**

  | Check | Passes when |
  | ---- | ---- |
  | The CPU against the authors' code, stage by stage | The family's limits hold |
  | A device, or a sum split across hosts, against the CPU, operation by operation | The operation's limit holds. Another expert or block may be picked only where two scores are closer than their allowed errors added together |
  | A device against the authors' code | Its own limit holds. The two checks above don't add up to this one |
  | Whole models | [Recorded](https://github.com/cylewitruk/rheon/issues/656), without a limit |

- **A test that compares bytes is loosened only once its operation has a limit,** set before the operation is measured. It can stay until a
  kernel needs the freedom. The rules of [what correctness needs](#what-correctness-needs) are never loosened.
- **Limits** are set per operation before it is measured, and checked on inputs not used to set them. A sum of products is
  judged relative to `Σ|x·w|`, so that cancelling terms don't make it impossible, with a small absolute limit near zero.
  Against the authors' code, another pick is allowed only among candidates closer to the cut-off than the scores' allowed
  error. Equal scores give the same picks everywhere in rheon.
- **GLM-5's limits** (`rheon-arch-glm5/tests/reference.rs`): each stage within `2^-15` of the row's largest value in `f32`;
  latent attention in `bf16` on average at most 1.15 times as far from the exact answer as theirs, no row further than twice
  theirs plus `2^-6`, near-tie rows left out; the same experts; a whole `f32` run with logits within `2^-12`.
- **Qwen3.5's and Qwen4's limits** (their crates' `tests/model.rs`): the first `n` layers' logits within `n / 256` of the authors', relative
  to the larger of a logit and one, and the same picks; the layer that guesses within `5 / 256`. Metal's logits within `1 / 16` of the
  CPU's largest in `bf16`.
- **DeepSeek-V4.1's limits** (`rheon-arch-deepseek4/tests`): window rows, entries, index keys, scores and each layer's attention to the
  bit; each row's logits after each layer within 10^-6 of its largest, a row past it only with its difference traced and explained
  (none is), and the best token the same where theirs is clear; `Native`'s picks by the score-error rule. Metal's whole
  model has the CPU's routes, picks and candidates, and logits within `1 / 16` of the CPU's largest. The cut's bounds, most twice what
  another prompt measures and some with a floor or fixed (`rheon-arch-deepseek4/tests/cut.rs`, run by hand), changed their form twice after earlier ones failed
  on the prompts they check, so they [describe Metal's distance more than they test it](../../crates/rheon-arch-deepseek4/docs/a-cut-of-the-checkpoint.md#metal-against-rheons-cpu-stage-by-stage).
- Fixtures are made by `generate*.py` scripts beside each crate's tests, which import the authors' code and copy none. A
  capture is used once two captures of the same run are bitwise equal. Captured tensors of real models stay out of this
  repository.
- The CPU backend is the accuracy reference for the others. It adds in a [fixed order](backends.md#cpu-backend), which the tight
  comparison with the authors' code depends on.
- Each capability is tested on and off: on the CPU with emulated ranks for every supported combination, and on
  hardware for the combinations that ship.
- Tests run with `cargo nextest`. Device tests follow [AGENTS.md](../../AGENTS.md).
- Hardware benchmarks need exclusive use of the hosts and links under test. Every run verifies its live path early and aborts
  fast on a wrong one.

## Measure first

- The scoreboard comes before kernel work, so that work goes where time goes. `rheon-bench` times parts of models on any
  engine that takes part, checks them and compares them.
- **Baselines.** For models that fit in memory, MLX on the same machine. For the rest, the reference prototype where it can run the
  same case, else rheon's own earlier engine. A capability is judged by runs with it on and off on the same hardware, the same
  workload and the same starting cache state; what helps stays on, what doesn't is off by default.
- Its target rows (not all built yet) cover models that fit in memory, where MLX is the engine to beat, and models that don't: time per kept token,
  prompt tokens per second, p95 gaps with helpers, time to first token, peak memory per host, the largest checkpoint at a named
  speed, energy per token. Each is read against a floor from the hardware (weights ÷ memory speed, work ÷ GPU speed, missing
  bytes ÷ disk speed, messages ÷ link speed). A comparison that can't run is marked as such.
- A kernel result counts only at real sizes, with weights larger than the GPU's caches, and at the clock that real decoding
  has.
- Nothing ships that makes a row worse beyond noise, unless another gains more and that is written down.
- A model that fits in memory must pay nothing for streaming: without experts, no catalog, store, slots or router stops; with
  all experts resident, no loading, slots or waits for them.

## The harness

`rheon-bench` compares engines on one part of a model. Its *driver* reads the settings, starts the engines, decides the order and
compares; it knows no engine, model or GPU. An *engine* is a program of its own, in any language, that answers the driver on its
standard input and output, a JSON document a line (`protocol`): `hello`, `prepare` a case, `run` samples, `check` the same samples,
`bye`. In Rust it implements `Engine` and calls `serve`. `bench/`, outside the workspace, holds rheon's engines, MLX's, and the
kinds of cases, whose settings are its `*.toml` files. Neither is in a build that doesn't ask for it.

- **A case is sizes and settings,** and names no model. Everything that decides the answer is in it: formula, clamp, types, where
  weights are rounded, the order of adding up. Its `kind` says what an engine has to do; what is under `with` is the kind's own,
  passed on as it is. `sweep` makes a case of each combination of values. An engine that can't run a case says why, and is shown
  as not run.
- **Inputs are made once, by the kind's generator,** put in place whole and hashed, and every engine reads the same files. Files
  that changed end the run.
- **Right, or it doesn't count.** The kind's checker, a program that shares no arithmetic with an engine, compares samples kept
  from an untimed pass over the whole trace, so that what one sample leaves behind for the next shows. Its limit is set on other
  inputs than those it is used on. Wrong results are timed and compared with nobody. A kind without a checker is shown as not
  checked, and its times are still compared.
- **Elapsed time is what engines are compared by:** from when an engine starts on inputs that are in place until the host knows
  that the result is there, made anew for every sample. Nothing is said, written or read while samples run. An engine that
  measures more (GPU times, named pieces) is `diagnostic`, and compared with nobody. The gap between samples is recorded as it
  really was: an idle gap, not yet what decoding does.
- **A block is one data point:** two engines, one after the other, on the same samples, both orders equally often, by a seed. Its
  number is the log of the ratio of their medians; the report gives the mean's 95% interval over blocks (Student's t). *Faster* or
  *slower* is said if the whole interval is past what is worth it (`run.worth`, 5% unless set), *no difference* if none of it is,
  and otherwise that it isn't known by how much, or at all. A lost block or an unfinished run gets no verdict, so that an engine
  that fails on slow blocks doesn't win on the others.
- **An engine is compared with itself first,** which shows how many blocks and how long a warm-up the host needs.
- **The host is recorded** at the start, at the end and before each half of a block: load, memory pressure, swap, power, heat.
  With `host.max_load` a run doesn't start on a busier one, and `host.sampler` runs a command beside it. One engine is loaded at a
  time, every answer has a deadline, and nothing that a run started outlives it.
- **A run is a folder,** never changed afterwards, whose report can be made again ([its
  files](../../.agents/skills/bench-protocol/SKILL.md#results)).

Formulas and orders have names with a version. `T` is the type of activations, and everything is rounded to it where it says `T`:

| Name | Means |
| ---- | ---- |
| `swiglu-1` | `g = min(T(x · gate), T(clamp))`, `u = max(min(T(x · up), T(clamp)), -T(clamp))`, `T(T(T(silu(g)) · u) · down)`. Products are accumulated in `f32` |
| `by-id-1` | From the lowest expert id up: `sum = T(sum + T(weight · output))`, from zero |

An engine that can't do exactly that says what it does instead, and is compared with the difference in the report.
