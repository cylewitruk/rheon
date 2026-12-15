# Experiment 1: a looped (Ouro-style) model on `rheon-decoder`

Test: `crates/rheon-decoder/tests/looped.rs`, committed locally as `be43fda` on branch `worktree-agent-a452c50e326217e71` (not pushed).
No non-test code changed, and no probe patches.

The made-up model has 2 layers (attention over all rows, then a SwiGLU feed), hidden 16, 2 heads of 8, inner 24, vocab 11, F32,
`Dense`, plain residuals. It runs as 2 passes, so 4 executions (8 parts). Pass `p`'s layer `l` writes state `p·2 + l`.

Weights are shared through test-local wrappers over public traits:

- `Shared<X>`: a `Mixer` whose weights are `Arc<X::Weights>`.
- `Looping`: a `Feed` that holds `Arc<GatedWeights>`, or with no weights passes its input through.
- `Looped`: a `ResidualKind` with `Arc` norms and a part that replaces the stream. It implements `Residual<Looped> for
  rheon_backend_cpu::Backend`, which the orphan rule allows because `Looped` is local. It delegates to `Residual<Plain>`.

The reference is the plain `Attention` / `Gated` / `Plain` model with 4 layers, where layers 2 and 3 hold separately made copies of
layers 0 and 1.

## Commands (this Mac's CPU, `rheon-backend-cpu`)

```text
cd <worktree>
CARGO_BUILD_JOBS=6 nice -n 20 cargo nextest run -p rheon-decoder --test looped      # 5 passed, 0 skipped
CARGO_BUILD_JOBS=6 nice -n 20 cargo fmt -p rheon-decoder
CARGO_BUILD_JOBS=6 nice -n 20 cargo clippy -p rheon-decoder --test looped -- -D warnings   # clean
```

## Acceptance checks

| # | Check | Result | Evidence |
| ---- | ---- | ---- | ---- |
| 1 | One set of weights for two executions | **Pass with wrappers; fail with the ready-made types** | Test `passes_hold_one_copy_of_their_layers_weights`. Parts `i` and `i+4` hold `Arc::ptr_eq` mixer, feed and norm weights, each with `strong_count == 2`. The looped model makes 15 matrices (2·7 + embedding); the copies model makes 29. The ready-made weights are owned by value and are not `Clone` (see F1). |
| 2 | Own KV state per execution (4, not 2) | **Pass** | Test `each_pass_has_states_of_its_own`. The plan's 4 `Attention` stages use states `[0]`, `[1]`, `[2]`, `[3]`, each `Writes`. A layout where pass 2 writes states 0 and 1 is refused: `plan stage 10 (Attention { sublayer: 4 … }) writes a state already written` (`rheon-core/src/ir.rs:809`). Positions are the same on every pass, because a step's mixers all read the sequence's one position. |
| 3 | Checkpoint/fork restores per-pass state | **Pass** | Test `branches_restore_every_pass`, for both the 2-pass model and the Ouro layout. Checkpoint after a 7-token prompt; the trunk decodes `[6, 5]` and the branch decodes `[8, 0]`. Each equals, bit for bit, a fresh replay of its own tokens, and the two differ from each other. |
| 4 | Bytes equal the copied-weights 4-layer model | **Pass** | Test `a_looped_model_scores_as_one_of_copied_layers`. The prompt runs in two chunks (4 + 3 tokens), then 3 tokens are decoded one by one. All 5 score vectors are bit-identical to the plain 4-layer model with copies, and they differ from a 2-layer model. |
| 5 | Ouro's between-pass norm that replaces the stream | **Not expressible with today's ready-made parts and residual kinds.** Expressible only through a custom residual kind, and only by a hack. | Test `the_norm_between_passes_replaces_the_streams`, using the custom `Looped` kind. It holds bit for bit: the stream after part 4 equals `Residual<Plain>::merge(last, stream after pass 1)`, and it differs from the input. Two-chunk prompt plus decode equals whole prompt plus decode. The result differs from the model without the norm. What is missing is described in F2. |

## Findings

Grades:

- **NF**: new functionality (expected)
- **EP**: works through an existing extension point (public API)
- **UC**: unnecessary contract requirement
- **SI**: needs a change to shared infrastructure

**F1. Weight ownership (EP, with a suggested SI convenience).**

- `Part` and `WorkOf` own the weights by value (`rheon-decoder/src/decoder/mod.rs:236-253`). The ready-made weight structs are neither
  `Clone` nor `Arc`:
  - `AttentionWeights`: `rheon-mixers/src/attention.rs:53`
  - `GroupedWeights`: `rheon-mixers/src/keys.rs:164`
  - `Product`, whose `bias` is a `B::Buffer`: `rheon-layers/src/base.rs:154`
  - `GatedWeights`: `rheon-decoder/src/feed.rs:63`
  - `PlainWeights`: `rheon-layers/src/residual.rs:110`
- `Linear::Matrix` is only `Send + Sync` (`rheon-layers/src/base.rs:56`). The CPU `Matrix` is `Clone` over an `Arc<[f32]>`
  (`rheon-backend-cpu/src/base.rs:32-42`), but the Metal and CUDA `Matrix` types are not (`rheon-backend-metal/src/base.rs:32`,
  `rheon-backend-cuda/src/matrix.rs:103`).
- The CPU `Buffer` is deliberately not `Clone` (`rheon-backend-cpu/src/lib.rs:384`). So norms and biases cannot be shared without
  copies on any backend.
- Nothing in the decoder needs owned weights: it only borrows them. A wrapper with `Weights = Arc<X::Weights>` works on every backend.
- `TableWeights` (`ends.rs:180`) and the rotation table already use `Arc`, which is a precedent.
- Suggestion: a generic `Shared<X>` for `Mixer` and for `Feed`, in `rheon-mixers` and `rheon-decoder`, rather than every looped
  family writing its own.

**F2. The stream-replacing norm (SI). This is the real gap.**

- `Plain`'s exit always adds (`rheon-backend-cpu/src/residual.rs:445-457`).
- A `Feed` sees only the normed input (`decoder/mod.rs:771-776`), so it cannot produce `norm(h)·w − h`.
- `Residual::exit` is not given the part's weights (`rheon-layers/src/residual.rs:528`). The custom kind therefore has to signal
  "replace" through its `Mix`: `Mix::Buffers(vec![])` acts as a marker.
- In the layout, the replacing part is a plain `Work::Feed(())`, so the layout cannot tell it from a feed, and `same_parts`
  (`mod.rs:1430`) checks only the kind. It also takes a part number (part 4), so pass 2's parts are 5–8 rather than 4–7.
- A real residual kind would also need a `Residual` impl in each backend crate. A family can't provide those, since a family names no
  backend (AGENTS.md).
- Needed change: a part kind in `Work` (`rheon-decoder/src/lib.rs:139`), for example `Work::Renorm`, that `plan`
  (`mod.rs:1509-1547`) lowers as a mid-trunk `ResidualExit` → `ResidualMerge { norm }` → re-`start` of the streams. All three ops
  already exist: merge at `mod.rs:1060-1083`, start at `mod.rs:747`. The norm's weights would be `Loaded.last` or the part's own.
  `accepts` and `owns` (`mod.rs:623-705`) would need to admit a mid-trunk merge.
- With `Plain`, `Loaded.last` is a by-value `B::Buffer` (`mod.rs:271`). Using it both between passes and at the head would need two
  copies, or `Arc` as in F1.

**F3. Terms and training are per part, not per weight set (SI, only if looped adapters or training are wanted).**

- `DecoderTerms.parts` has one entry per part (`mod.rs:78`, `94-109`), addressed as `parts.N.…` (`mod.rs:2049`). Training marks
  `ParamUse::Part(sublayer)` (`mod.rs:1829-1835`).
- A LoRA on shared weights would have independent slots in each execution, with no tying, and gradients would not sum across passes.
  The forward pass works.

**F4. Experts are numbered by layer, not by execution (untested; probably EP).**

- `Work::Experts(u16 layer, …)` (`lib.rs:145`), `Block::Router { layer }`, `shared_in_sum(config, layer)` and `ExpertCatalog` are all
  keyed by layer.
- A looped MoE would reuse `Experts(l)` in every pass. That shares the experts, which is what's wanted.
  `read_by_experts` (`mod.rs:1662-1716`) ties a sum to its own router through its rows, so two routers of one layer look tolerated.
- Per-layer machinery would conflate the passes: expert caches, predictors, placement and route statistics. This was not run.

**F5. Layer-index arithmetic in families (NF for a looped family's own loader).**

- The Llama loader names checkpoint tensors `model.layers.{part / 2}` (`rheon-arch-llama/src/model.rs:89`), so the loader ties a part
  to a checkpoint layer. A looped family would need its own loader, mapping part to `part % (2·layers)`.
- GLM-5, which is not on the decoder yet (plan 49 moves it there), ties its state to `sublayer / 2`
  (`rheon-arch-glm5/src/model.rs:1354`, `1360`, `2185`). That would break looping until it moves.

**F6. `Model::Config: DeserializeOwned` (UC, minor).** `lib.rs:44` makes a model composed in code deserialize its config. The test had
to use a tuple config instead of a struct, because the crate does not enable serde derive.

**F7. Nothing ties a state to a weight set (fine).** States are only numbers in `Uses`. `Decoder::with_experts` checks only that every
state has a writer (`mod.rs:410-415`), and the plan checks for a single writer. The 4 states cost 2× the KV of the 2-layer model, which
is inherent to Ouro.
