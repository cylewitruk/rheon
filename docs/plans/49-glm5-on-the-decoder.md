# GLM-5 on the decoder

GLM-5 is the one family that isn't a `Decoder`. Its crate plans and lowers its own layers (`model.rs`, 2,348 lines) and keeps its own
state (`state.rs`, 761 lines), where Qwen4, DeepSeek-V4.1 and Llama compose `rheon-decoder`, `rheon-mixers` and `rheon-states`. What
the decoder gains doesn't reach GLM-5, and what GLM-5 has (its draft's own residual, arithmetic by shape, tokens picked on the
device) isn't the decoder's. This plan makes GLM-5 a `Decoder`, retiring its decision on the device, then tries its attention by
parts.

## Its bytes don't change

At every step, in both profiles, on the CPU and Metal. Test plumbing may change; assertions and fixtures don't, but for those of
the decision on the device, which [step 0](#0-its-decision-on-the-device-retired) retires.

- **What pins them today:** the recorded logits (`tests/devices.rs`, 16 recordings, Metal's checked only on the GPU that recorded
  them), Metal against the CPU, the recorded picks (`tests/ready.rs`), the authors' fixtures (`tests/reference.rs`, within
  tolerances), the model's CPU tests (`tests/model.rs`), cuts and ranks (`tests/engine.rs`), the builder's and the program's tests.
- **What doesn't:** the recorded logits are of a check without the guessing layer, and `ready.rs` turns drafts off. So the first
  change records, before anything moves, the draft's logits, its guesses and the tokens that follow, in both profiles on the CPU
  and Metal; every step after checks them.
- **The real checkpoint:** GLM-5.3-Flash's tokens on one host and two, as
  [#130](https://github.com/cylewitruk/rheon/issues/130) opens its folder again, recorded before step 3 and compared after it.

CUDA's suite is written as if it ran, and only compiles.

## What GLM-5 does itself

| Its own | The shared piece | What differs |
| ---- | ---- | ---- |
| Layout: two sublayers a layer, `Either` delta or latent attention, then dense or routed | `Layout`, `Either`, `NoTokens` | A part's number isn't its expert layer's |
| Embedding and head: separate matrices, the head's arithmetic stored | `Table<Copied>` | Its bounds (`BiasedLinear`, `ReadBack`) to check |
| Hyper-connections | `Shortcut = HyperConnections` | GLM-5's own rounding (DeepSeek-V4.1 carries `pre` and merges by it): a choice of the shortcut |
| Routed and shared experts, cuts, landing | `Routed` over the same `RoutedParts` | GLM-5's catalog checks, interchangeable `Parts`, optional draft experts, the arithmetic it tells serving ranks (`Routed::check` checks less) |
| Feed-forward, experts and the join's arithmetic, by the step's shape (`limits.rs`: `Fused` in Native, limits and coverage in Replay), refusing others after expert parallelism rewrites a plan | Nothing: the decoder's arithmetic is stored, and its join is given no shape | Step 2a |
| Delta attention (`DeltaAttention`) | `Recurrent` for its state | No mixer over the op (`GatedDelta` is another op) |
| Latent attention with its index (`LatentAttention`, one op per backend), rounding once in Native; in Replay, in stages for a prompt chunk past 16 rows, and otherwise once for a row whose keys the index picks and in stages for the rest | Its parts, in [step 4](#4-its-sparse-attention-by-parts) | No mixer over the op |
| Latents; the index's keys and gates of the unfinished block, and pooled keys | `Rows` over `Grown`; `Pooled`, exposing only the unfinished block (`unfinished_of`) for both | None |
| Delta's state, kept as Replay keeps it when a step is cut short (`Commit::Replay`) | `Recurrent`, whose `can_keep` is the same rule | None |
| The waiting row and pairs, decided on the host | `Paired`, the same contract | None |
| The draft: its own plain residual and weights, fed every trunk row merged | `DraftJoin`, one `Shortcut` for trunk and draft, fed every trunk row's streams | Step 2b |
| Picks on the device (`Best` after both heads), which the scheduler uses with the host deciding | Nothing: the decoder refuses plans that pick | Step 2c |
| Deciding on the device what a check keeps (`DraftInput { decided: true }`, the `DecideTokens` op, its record and `settle`), which nothing but its tests asks for | Nothing | Retired in step 0; parked in [#177](https://github.com/cylewitruk/rheon/issues/177) |
| Its exactness (`ExactOn`, with its negative doctest), adapters' terms and their addresses (`with_terms`) | A `Decoder` impl of each, which a GLM-5 alias can't add | Step 3 |

## Steps

| | What | Done when |
| ---- | ---- | ---- |
| 0 | [Its decision on the device, retired](#0-its-decision-on-the-device-retired) | Nothing decides on the device; GLM-5's pairs are `Paired`'s contract alone |
| 1 | [Its state on `rheon-states`](#1-its-state-on-rheon-states) | `state.rs` composes shared states |
| 2a | [Arithmetic by shape](#2a-arithmetic-by-shape) | The decoder asks the model, by shape, for each feed, expert and join arithmetic |
| 2b | [A draft's own residual](#2b-a-drafts-own-residual) | A draft with its own residual, fed merged rows, runs on a made-up model |
| 2c | [Picked on the device](#2c-picked-on-the-device) | The decoder plans picks, the host deciding |
| 3 | [GLM-5 as a `Decoder`](#3-glm-5-as-a-decoder) | GLM-5's crate implements `Model`, not its own architecture |
| 4 | [Its sparse attention by parts](#4-its-sparse-attention-by-parts) | Each part's result against the whole op's, in Native, equal or its cause recorded |
| 5 | [Latent keys](#5-latent-keys), a sketch | Designed only if step 4 keeps the parts |

Order: 0, then 1, then 2a, 2b and 2c in any order, then 3. 4 is independent. Each of 1, 2a, 2b and 2c is adopted alone, its default
today's behaviour, and held against Llama (dense, plain residuals), Qwen4 (indexed attention, streams, a guessing layer) and
DeepSeek-V4.1 (hyper-connections carrying `pre`, a sparse mixer, a shared expert in the sum): their plans and bytes unchanged, and
each new choice tested on a made-up model that isn't GLM-5.

### 0. Its decision on the device, retired

Before anything moves, so that GLM-5's pairs are `Paired`'s contract alone. Nothing but GLM-5's tests asks for it, and its only
numbers are from the trial program before most of today's optimizations
([the record](../../crates/rheon-arch-glm5/docs/guessing-ahead.md#the-decision-on-the-gpu)): no win shown, none disproved. A reader
who didn't propose it found every caller. The design to bring it back to the decoder, for every family that guesses, waits on two
hosts in [#177](https://github.com/cylewitruk/rheon/issues/177).

- **Gone:** GLM-5's plans for it, its record, the device's `settle`, and their tests; the `DecideTokens` op (`decide`,
  `read_decision`) and its kernels on the CPU, Metal and CUDA, with `add_row_at`, which only it uses; core's contracts that only
  it fills: `PlanCtx::deciding` and `decided`, `DraftInput`'s `decided`, `Decision`, `decide`, `tokens_after` and
  `SequenceState::settle` with its call.
- **Kept:** `BestTokens`, `Picker`, `best_token` and `NOT_A_NUMBER`, `embed_written` (the decoder's n-grams), choosing on the
  device, the host's `Draft::Decided`, `Paired`'s `Decided`, `SequenceState::settled` and `accepts`, and CUDA's best-token test.
- **Docs with it:** the execution design's *Decided on the device* and `DraftInput`'s `decided`, and its mentions in the
  ready-made parts, crates, the scheduler's README, status, the roadmap and [#159](https://github.com/cylewitruk/rheon/issues/159);
  the records' measurements stay as they are.

### 1. Its state on `rheon-states`

Latents as `Rows` over `Grown`, the index as `Pooled`, joined with `Both`; delta as `Recurrent`; the waiting row and pairs as
`Paired`. Shown by the tests above and `Paired`'s own.

### 2a. Arithmetic by shape

The model gives the decoder, for each step's shape, the arithmetic of each feed-forward, routed experts and the join; the default is
stored. The decoder checks the plan after expert parallelism's rewrites (`MoeLocal`, `Exchange`, `MoeShared`) against them, as GLM-5
does. Limits, stacking, coverage and the records' order stay the model's.

### 2b. A draft's own residual

- **Its own shortcut,** settings and weights, apart from the trunk's: the join's output, the final norm, `ResidualExit` and
  `ResidualMerge` take the draft's kind where they serve it.
- **What it's fed:** every trunk row's streams (Qwen4's), or every trunk row merged (GLM-5's), whatever the head scores. The
  waiting row's width follows what it's fed. A join reads either, by a choice that keeps Qwen4's stream join. DeepSeek-V4.1, which
  has no draft and refuses guessing with its carried merge, is a control: its plans unchanged.
- **The draft's first part,** numbered past the trunk's, is narrowed to the decoder's part numbers only when there is a draft, so a
  model of 32,768 layers without one (GLM-5's limit) still builds.
- **Tested** with nothing, the last row and every row scored, the guessing layer on.

### 2c. Picked on the device

`Best` after either head, and a draft given the step's picks (`Drive::draft`), with the host still deciding (`Drive::scoring`, the
plain scheduler's decision and cuts unchanged), as the scheduler uses GLM-5's today.

### 3. GLM-5 as a `Decoder`

- **Its mixers stay in its crate,** as DeepSeek-V4.1's `Sparse` does: `Latent` over `LatentAttention` and `Delta` over
  `DeltaAttention`, each lowered whole with today's rounding by the step's shape and place. So does its join. They move to
  `rheon-mixers` when a second family uses them.
- **Its `Model`:** the layout from `config.json`'s kinds, `HyperConnections` with its rounding, `Gated`, `Routed` with its checks,
  its draft (2b) and its arithmetic (2a). Its loader keeps the checkpoint's names.
- **Its contracts:** `ExactOn` as a conditional impl on `Decoder`, given by evidence the model supplies, its negative doctest kept;
  adapters' terms on feeds, the head and the join at the same addresses, or renamed by a decision in this step.
- **Gone:** its `Architecture` impl, plan, lowering and `Drive`; `state.rs`; the testing helpers' own types.
### 4. Its sparse attention by parts

In Native, against the whole op, each part's result and the whole:

| Part | Shared piece | What differs |
| ---- | ---- | ---- |
| Index keys | None: the LayerNorm with a bias is private to each backend | A norm with a bias in `rheon-layers` |
| Pooled keys | `PoolGated` (keys of the activations' type, offsets, from negative) | Metal's order of adding the gate's product |
| Block scores | `IndexScores` | `dim^-1/2` inside the `relu` and `heads^-1/2` on the weight, against one scale: rounds otherwise, and may pick otherwise at ties |
| Best blocks | `PickBest`, `ExpandBlocks` | The same set, in places' order where the op keeps scores' order; `ExpandBlocks` doesn't rank when every block fits |
| Reading | `AttendPicked` over the latents, one key head | Picks' order, and where the query is scaled and in what sums are kept, on each backend |
| Maps | The key map (transposed, per head), `GroupedLinear` for values, `Linear` out | None known |

- **Compared** at `k − 1`, `k`, `k + 1` and `k + block` rows (the last to drop a finished block), with a block completed over two
  steps: the caches, the scores, the picked sets and their order, and the outputs.
- **Another score and another selection** are tested against results of their own, worked independently; the whole op has none.
- **Kept** if the parts give the whole op's bytes and its speed on Metal, decode and prompts apart. Else the differences and their
  causes are recorded, and the whole op stays, as it does for Replay.

### 5. Latent keys

A sketch until step 4 keeps the parts. A `Keys` choice would carry one latent row a place for every head, each head's query into
latent space and its output out (step 4's maps). GLM-5's index needs a reading of its own: `Keys::Carried` is opaque to
`Reading::read`, and `Indexed` projects its query from `x`, averages keys, rotates and scores without weights. Positions wait for the
first model that has them.

## Not decided

| Question | For now |
| ---- | ---- |
| Do adapters' terms keep their addresses? | Kept |

## Not in this plan

Other families' latent attention; GLM-5's indexes beyond its own (another layer's picks, [plan 15](15-composable-models.md#order));
CUDA's device tests ([#170](https://github.com/cylewitruk/rheon/issues/170)).
