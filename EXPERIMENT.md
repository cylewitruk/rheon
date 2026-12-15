# Experiment 2: a Mamba-2-like model on `rheon-decoder`

Worktree `agent-af0b0f5852e595c93`, base `ef9c4a0`; local commit `c22d806` adds only
`crates/rheon-decoder/tests/mamba_like.rs`. No non-test code changed, no probe patches left in.
All commands ran on this Mac's CPU (CPU backend only):

```text
CARGO_BUILD_JOBS=6 nice -n 20 cargo nextest run -p rheon-decoder --test mamba_like   # 1 passed
CARGO_BUILD_JOBS=6 nice -n 20 cargo clippy -p rheon-decoder --tests -- -D warnings  # clean
cargo build -p rheon-decoder --tests   # bound probes: Feed = (), no ReadBack + Drive<Slim>
cargo nextest run ... --no-capture     # call probe: unused Slim methods made unreachable!
```

## Step 1: model and a backend of only its ops

The model `MambaLike` has `Mixer = GatedDelta` (standing in for the scan), `Feed = NoFeed` (hand-written),
`Tokens = NoTokens`, `Shortcut = Plain`, `Ends = Table` (tied: head and embedding are one `Arc`), `Join = NoDraft`,
and `E = NoExperts`. Its layout is one `Work::Mixer` per layer, each writing its own `Recurrent` state.
`Slim` wraps the CPU backend and implements only `Backend`, `Linear<Dense>`, `Embedding<Dense>`, `ssm::GatedDelta<Dense>`,
`Residual<Plain>` and `ReadBack`, with its own `Queue` and `Batch` newtypes.

**Result:** it builds and runs. A 5-token prompt and 3 decode steps, at 1 and 3 layers, give logits that are
**bitwise equal** to the same model over `rheon_backend_cpu::Backend`.

Bounds demanded beyond the ops the model runs. A probe made each unused method `unreachable!()`, and the test still
passed, so none of these is called:

| Demanded | Where required | Used here? |
| ---- | ---- | ---- |
| `M::Feed: Feed<B, Q>` | `rheon-decoder/src/decoder/mod.rs:300` (`Decoder`), `:246` (`Part`), `:259` (`Loaded`), `:72` (`DecoderTerms`), `:587` (`Architecture`), `:1206` (`Drive`) | no: no feed parts |
| `M::Tokens: TokenPart`, `M::Join: DraftJoin`, `E: ExpertPart` | same impls, `:301-303`, `:332` | no; ready-made `NoTokens`/`NoDraft`/`NoExperts` need no backend ops |
| `B: ReadBack` | `decoder/mod.rs:1204` (`Drive` only; `Architecture` path needs none) | no (no host landings); the scheduler needs it anyway (`rheon-sched-single/src/lib.rs:203`) |
| `Linear::matmul_transposed`, `Linear::shape` | required methods, `rheon-layers/src/base.rs:62,76` | no |
| `Batch::wait`, `retain(Lease<B>)`, `keep` | `rheon-core/src/backend.rs:260-267` | no; `retain` takes an expert `Lease<B>` |
| `Backend::host_completion` + `Signal` | `rheon-core/src/backend.rs:29,48` | no |
| `Batch::atomically` | `backend.rs:270` | **yes**: `Residual::step`'s default (`residual.rs:552`); no backend overrides `step` |

Wrapping friction: `GatedDeltaWeights<M, B: Backend>` (`rheon-layers/src/ssm.rs:363`) is generic over the backend,
not over its buffer type. A wrapper whose `Buffer` *is* the CPU's still can't lend its weights to the CPU's op, because
`cpu::Buffer` isn't `Clone`, so the test copies four buffers on every encode. `PlainWeights<B>` has the same shape, but
the CPU's `merge` takes `&Buffer`, which sidestepped it. `Batch::atomically` (`FnOnce(&mut Self)`) can't delegate to an
inner batch without a swap trick (a spare batch from the inner queue).

## Step 2: `NoFeed`

None exists. `grep NoFeed` finds nothing, and every `Feed` impl is a real feed or a test's `Echo`
(`tests/made/mod.rs:33`). Writing one is about 25 lines and generic over any `B: Backend, Q`. Nothing forces a real feed:

- `Model::Feed` has no bound (`lib.rs:50`). Bounds appear only on the decoder's impls, as listed above.
- Layout validation skips feeds: `check_parts` has `Work::Feed(_) => {}` (`decoder/mod.rs:1163`), and `plan` only
  pushes `Block::FeedForward` for `Work::Feed`/`Experts` parts (`:1864-1898`).
- Terms: `DecoderTerms::empty` creates feed terms only for feed parts (`:99`). `FeedSlots` is needed only for
  `from_records`/`term_records` (`:165,481`).
- `NoFeed::encode` returns `Err(Unsupported)`. It is never reached.

## Step 3: gate-then-norm, `RMSNorm(y · silu(z))`

**No** existing op or setting computes it. Gated delta does `T(gate(z) · n)` with `n = RMSNorm(y)`:

- Contract: `rheon-layers/src/ssm.rs:266-267`.
- CPU: `rheon-backend-cpu/src/gated.rs:142-157`, norm then `t.round(gate(z) * n)`.
- Metal: `rheon-backend-metal/src/gated_delta.rs:108`, which picks only the activation.

`OutputGate` (`ssm.rs:292`) chooses silu or sigmoid, not the order. Metal's `gated_norm` kernel
(`kernels/residual.metal:222`) belongs to the `GatedStreams` residual and is unrelated.

The existing ops can compose it, but not exactly:

- `Elementwise::unary(Silu)` + `binary(Multiply)` (`base.rs:603-623`), then `RmsNormOnce` with one weight row per group
  (`base.rs:471-481`, grouped weights; CPU `base.rs:1635`).
- That rounds `y·silu(z)` to `T` twice before the norm. mamba_ssm's gated-norm kernel keeps `x·silu(z)` in f32 and
  rounds once.
- In f32 this is exact. In bf16 it is off.

Smallest addition: a shared piece in `rheon-layers` named for what it does, for example a `GatedRmsNorm` op with
`order: NormThenGate | GateThenNorm`, `OutputGate`, groups, and one rounding at the end. Mamba-2's mixer would use it,
and gated delta's output could move onto it (generalize on the second use, bytes unchanged).

A setting on `GatedDeltaParams` alone wouldn't serve Mamba-2, whose scan is a different mixer anyway.

## Step 4: f32 residual stream with bf16 rows

**Not possible today.** There is one dtype for rows and streams:

- `Streams::rows`, `streams` and `stream_rows` all use `self.dtype()` (`rheon-layers/src/residual.rs:34-47`), and
  `PlainParams` has a single `dtype` (`:86`).
- `check_start` and `check_merge` (`:391-407`) size both sides from it.
- CPU `Residual<Plain>` (`rheon-backend-cpu/src/residual.rs:408-487`): `Op::Start` with one `Element`, `exit` via
  `Add::add(params.dtype, …)` (one dtype for `a`, `b` and `out`, `base.rs:376-385`), and `merge` via
  `rms_norm_once(NormParams{dtype})` (one dtype for `x` and `out`, `base.rs:390-404`).
- Metal (`rheon-backend-metal/src/residual.rs:31-112`): the `spread` kernel is templated on one scalar, `add` uses
  `params.dtype`, and the norm uses one dtype.
- No cast op exists in `rheon-layers`/`rheon-core` (searched `Cast`, `convert`).

What would change:

1. `Streams` gains a stream dtype (a default method returning `dtype()`), used by `streams()`/`stream_rows()`.
   `PlainParams` gains the setting, and `check_*` size streams by it. The decoder needs nothing else: it allocates
   through `streams()`/`rows()` (`decoder/mod.rs:743-747, 1018, 1036`). The draft's `RowTensor` reads `streams.dtype`
   (`:374`), which would follow.
2. Kernels (CPU, Metal, CUDA), each `Residual<Plain>` op:
   - `start`: widen `T`→f32.
   - `exit`: f32 + `T` → f32, a mixed add.
   - `enter`/`merge`: RMSNorm reading f32, writing `T`.

   That means new kernel variants (or a mixed-dtype `Add`/`RmsNormOnce`), not just plumbing.
3. Mamba's default `fused_add_norm` norms the f32 sum directly. Its unfused path casts the residual to the weight dtype
   before the norm, so the two reference paths differ. Pick the fused one.

## Findings, graded

| # | Finding | Grade | Where |
| ---- | ---- | ---- | ---- |
| 1 | Decoder runs a mixer-only, feedless model; bytes equal CPU over a minimal backend | (works) | `tests/mamba_like.rs` |
| 2 | No ready-made `NoFeed`; own one is trivial and nothing forces a real feed | existing extension point (a ready `NoFeed` beside `NoTokens`/`NoDraft` would be the natural addition) | `rheon-decoder/src/feed.rs:24`, `lib.rs:50` |
| 3 | `Feed`/`TokenPart`/`DraftJoin` demanded for absent part kinds | existing extension point (the no-op impls are backend-generic, so no backend cost) | `decoder/mod.rs:300,587,1206` |
| 4 | `ReadBack` demanded by `Drive` with no landings | unnecessary contract requirement (minor; serving needs it anyway) | `decoder/mod.rs:1204` |
| 5 | `Linear` requires `matmul_transposed`/`shape`; `Batch` requires `retain(Lease)` (expert-specific); `host_completion` | unnecessary contract requirement (for this model; core backend surface) | `base.rs:62,76`; `backend.rs:48,262` |
| 6 | Layer weights generic over `B`, not `B::Buffer`: backend wrappers must copy | change to shared infrastructure (optional; only hurts wrappers) | `ssm.rs:363`, `residual.rs:111` |
| 7 | Gate-then-norm grouped RMSNorm missing | new functionality (expected): shared `GatedRmsNorm` piece | `ssm.rs:266`, `gated.rs:142-157` |
| 8 | f32 residual stream with bf16 rows impossible | change to shared infrastructure: `Streams`/`PlainParams` stream dtype, plus new mixed-dtype kernels on every backend | `residual.rs:25-47,86`; cpu `residual.rs:408-487`; metal `residual.rs:31-112` |
| 9 | Mamba-2 SSD scan and its state (conv window + SSM state) | new functionality (expected): `Recurrent` state with two fixed tensors (`rheon-states/src/recurrent.rs:69`) already fits | `rheon-mixers` |
