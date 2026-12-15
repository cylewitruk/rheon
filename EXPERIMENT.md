# Experiment 4: Gemma 4 E2B — proportional rotation, per-layer inputs

Worktree `agent-a0783276a19b9775d`, local commit `d6f9a9b` (test files only; no non-test code changed, no probe patches).
All runs on this Mac's CPU (CPU backend), made-up weights. Reference read from transformers `main`:
`modeling_rope_utils.py:194-267` (`_compute_proportional_rope_parameters`), `modeling_gemma4.py:760-787` (`rotate_half`,
`apply_rotary_pos_emb`), `:1123-1133` (`emb = cat(freqs, freqs)`), `:1402-1412` (per-layer step), `:1699-1778` (per-layer inputs).

## Commands

```text
python3 -m venv venv && venv/bin/pip install numpy   # numpy 2.5.5
venv/bin/python -I crates/rheon-backend-cpu/tests/fixtures/exp_gemma/gemma_rope_ref.py crates/rheon-backend-cpu/tests/fixtures/exp_gemma/gemma_rope_ref.json
EXP_GEMMA_REF=crates/rheon-backend-cpu/tests/fixtures/exp_gemma/gemma_rope_ref.json CARGO_BUILD_JOBS=6 nice -n 20 \
  cargo nextest run -p rheon-backend-cpu --test exp_gemma_rotation --no-capture
CARGO_BUILD_JOBS=6 nice -n 20 cargo nextest run -p rheon-decoder --test exp_gemma_per_layer --no-capture
```

Files: `crates/rheon-backend-cpu/tests/exp_gemma_rotation.rs`, `crates/rheon-decoder/tests/exp_gemma_per_layer.rs`,
`crates/rheon-backend-cpu/tests/fixtures/exp_gemma/gemma_rope_ref.py`.

## A. Proportional rotation

Transformers' rule: `rope_angles = int(0.25 · 512 // 2) = 64` frequencies `1/θ^(2i/512)` (exponent over the **full** head), then
192 zeros, so `inv_freq` has 256 entries; `cos/sin` are `cat(freqs, freqs)` over all 512 channels and `rotate_half` splits at 256.
Pairs are therefore `(i, i + 256)`, `i < 64` turn, the rest are turned by angle 0 (unchanged). The numpy reference confirms it:
384 of 512 channels unchanged (24 of 32 in the scaled-down head).

Test: 2 heads, places `[0, 1, 5, 37, 1000, 8191]`, θ = 1e6, inputs U(-1, 1). Rheon path: `R::rotate` of `Rotary`/`PartialRotary`
(`rheon-mixers/src/attention.rs:391-434`) with the sizes `rotate_params` makes (`attention.rs:437-451`: first channels, `Pairs::Halves`,
`R::rotated` of them). Tolerance: the f32 bound of `rotations_are_the_authors`, `(place · 3e-7 + 3e-6) · 4` (9.8e-3 at 8191).

| Rheon arm (head 512 / head 32) | max \|Δ\| vs f64 ref | max \|Δ\| vs f32 (torch-like) ref | within |
| ---- | ---- | ---- | ---- |
| `Rotary`, full width, reference table | 4.15e-4 / 8.0e-5 | 1.19e-7 / 6.0e-8 | yes |
| `Rotary`, full width, rheon `Frequencies{dim: 512}.table()` with entries ≥ 64 zeroed | 4.15e-4 / 8.0e-5 | 1.19e-7 / 6.0e-8 | yes |
| `PartialRotary(128)`, reference's first 64 freqs | 2.20 / 1.84 | 2.20 / 1.84 | no |
| `PartialRotary(128)`, table over the quarter (`dim: 128`) | 2.33 / 1.78 | 2.33 / 1.78 | no |

- rheon's own table equals torch's f32 table exactly (max relative difference 0) once entries ≥ 64 are zeroed.
- The 4.15e-4 vs f64 is the f32 rounding of `place · f` at place 8191, which torch shares (vs the f32 emulation: ~1 ulp).
- `PartialRotary` pairs `(i, i + 64)` inside the quarter (`rotate.rs:92`), so it is wrong for Gemma whatever the table.
- Cost: the full-width form turns 256 pairs per head, 192 of them by 0 (sin/cos and the multiply still run), 4x the rotation work
  of those layers. Small next to attention itself.

## B. Per-layer input to a part that isn't attention

Made-up model (`Same<Attention, Same<Source<Rows>, PerLayer<Rows>>>`, `Plain`, `Echo` feed, `NoTokens`): part 0 `Source` writes
values 0 and 1 (`e_l = W_l · x`) and adds zeros; each of 2 layers is attention (state `l`), a feed, and `PerLayer` with
`Uses { states: [], reads: [l], writes: [] }` computing `rms(proj(gelu_tanh(gate · x) ⊙ e_l)) · norm`.

| Check | Result |
| ---- | ---- |
| Compiles and runs, 7 tokens, 84 scores | yes |
| Attention adding nothing, vs a by-hand f64 computation of the same model | max \|Δ\| 2.4e-7 |
| Attention adding, one prompt step vs row by row | bitwise equal |

1. **As a `Mixer`: works today, with zero states.** `Mixer` requires `type State: State<B>` (`rheon-mixers/src/lib.rs:110`); there is
   no "no state" type, so I invented none: the mixers are generic over a state they never use (`PerLayer<S>`, `type State = S`), which
   also satisfies `Same`'s `C::State = A::State` (`lib.rs:243`). A part with `states: []` passes the plan, `check_parts`
   (`decoder/mod.rs:1153-1157`) and lowering. What doesn't work:
   - **The token part can't write the value.** `Layout = Vec<Work<Uses, (), StateUse>>` (`rheon-decoder/src/lib.rs:98`):
     `Work::Tokens` carries one `StateUse`, no `Uses`; `TokenPart::encode` (`tokens.rs:57-66`) has no `Passed`; its stages
     `TokenStreams`/`TokenRows` have one output, the streams (`rheon-core/src/ir.rs:153-168`, `:341`); lowering binds only
     `outputs[0]` (`decoder/mod.rs:944-963`). A mixer stand-in can write values but sees no token ids (`Mixer::encode` gets `x`, the
     normed streams), so it can't look up Gemma's per-layer table. It must also join the streams (`decoder/mod.rs:1141-1146`).
   - **The per-layer step is labelled attention.** Its stage is `Block::Attention` (`decoder/mod.rs:1884`); passes that treat
     attention stages specially (tiling, parallelism; `docs/design/execution.md:112-124`) would see it as attention.
   - **It can't train**: training takes mixers of exactly one state and no passing (`decoder/train.rs:274`, `:454`).
   - **The residual doesn't fit Gemma**: `Plain` (`rheon-layers/src/residual.rs:78`) norms every part's input; Gemma's step reads
     the raw stream, post-norms its output, and scales the whole stream by `layer_scalar` (`docs/design/families.md:40`: "not built").
   - **No GELU-tanh**: composed in the test from 9 elementwise ops (`Unary`, `rheon-layers/src/base.rs:639`), each rounding to `T`
     (`families.md:45`: "not built").
2. **Smallest change for any part to read passed values.** Passing is implemented only on the mixer path:
   - declared: `Uses { reads, writes }` (`rheon-decoder/src/lib.rs:102-110`), attached only to `Work::Mixer` (`WorkOf`,
     `decoder/mod.rs:236-240`);
   - planned: `part_stages` resolves `reads`/`writes` only in its `Work::Mixer` arm (`decoder/mod.rs:1872-1897`); the feed closure
     pushes `FeedForward` with `[entered]` alone (`:1864-1870`);
   - IR: only `Block::Attention` has `passing` (`ir.rs:146-152`, kinds `:324-331`, gradients `:407-412`); `FeedForward` has none
     (`:170-176`, `:339`, `:413`);
   - lowered: `attention()` builds `Passed` from `inputs[1..]` and binds `outputs[1..]` (`decoder/mod.rs:873-907`); the feed arm uses
     `inputs[0]` (`:755-779`); `Feed::encode` takes only `x` (`feed.rs:46-55`); `accepts` checks passing for `Attention` only (`:643-658`).

   Smallest change for Gemma: let token parts write values (a `Uses`-like list on `Work::Tokens`, `passing` on `TokenStreams`/`TokenRows`,
   `&mut Passed` on `TokenPart::encode`, outputs registered in `Parts::passed`) and keep the per-layer step a stateless mixer. For any
   part: `passing` on `Block::FeedForward`, the reads resolved for feeds by the same code as mixers (extract the mixer arm's
   `read`/`insert` into one helper), `&mut Passed` on `Feed::encode` (`Passed` moves from `rheon-mixers` to wherever both import it).
   A feed reading a per-row value keeps the `Feed` contract ("rows don't depend on each other").

   **By first use, not by design**: `execution.md:82` speaks of "values a part passes to later parts", and `Uses`' doc says "values
   of the step that parts pass on"; the only users so far (DeepSeek-V4.1's index picks, `tests/passed.rs`) are mixers.
3. **Table machinery vs per-layer slices.** The gather side generalizes: `TableRows` (`rheon-core/src/table.rs:21-33`) gathers rows of
   any width by `u64` ids; `DiskRows` (`rheon-experts-ssd/src/tables.rs:41`) reads shards past the cache, with a budget, which fits
   Gemma's large per-layer table (vocab_per_layer × L·256); `table_rows`/`start_gather`/`finish_gather` (`tokens.rs:493-548`) are
   free functions a new token part can reuse, with the token ids as ids (no hashing; `TokenPart::ids` defaults to unsupported,
   `tokens.rs:73-83`). One row of `L·256` per token holds every layer's slice. The output side doesn't: a token part's output is one
   value, the streams, consumed by the next part, and it must use exactly one state (`decoder/mod.rs:952`), which Gemma's step-local
   embedding doesn't need. So L per-layer values, or one wide value the steps slice, need the change in B.2.

## Grades

| # | Finding | Grade | Where |
| ---- | ---- | ---- | ---- |
| 1 | Proportional rotation = `Rotary` full width + zero-padded table; adapter builds the table | Existing extension point | `attention.rs:391-407`, `rotate.rs:22` |
| 2 | `PartialRotary` pairs within the turned channels; wrong for proportional | (none needed; don't use it) | `rotate.rs:92` |
| 3 | Skipping the 192 zero-angle pairs needs a pairing `(i, dim/2 + i)`, `i < rotated/2`; a `Rotation` can't choose pairs | Change to shared infrastructure (optional, perf only) | `rotate.rs:76-95`, `attention.rs:437-451`, each backend's kernel |
| 4 | Stateless mixer must name a `State` | Unnecessary contract requirement (mild; generic `S` works, zero states pass) | `rheon-mixers/src/lib.rs:110`, `:243` |
| 5 | Per-layer step reading a passed value, as a mixer | Existing extension point | `decoder/mod.rs:1872-1897`, `:873-907` |
| 6 | Token parts can't write passed values, and must hold a state | Change to shared infrastructure | `rheon-decoder/src/lib.rs:98`, `tokens.rs:57`, `ir.rs:153-168`, `decoder/mod.rs:930-964`, `:1511-1527` |
| 7 | Feeds can't read passed values (mixer-only by first use) | Change to shared infrastructure | `feed.rs:46`, `ir.rs:170`, `decoder/mod.rs:755-779`, `:1864-1870` |
| 8 | A non-attention part runs as `Block::Attention` | Change to shared infrastructure (follows from 6/7; else passes misread it) | `decoder/mod.rs:1884`, `ir.rs:146` |
| 9 | Passing and stateless mixers don't train | New functionality (expected) | `decoder/train.rs:274`, `:454` |
| 10 | Gemma per-layer token part (table lookup + projected embeddings, normed, summed); reuses `TableRows`/`DiskRows` | New functionality (expected) | `tokens.rs:493-548`, `tables.rs:41` |
| 11 | Norm before and after a part, raw-stream input, `layer_scalar` | New functionality (expected): a residual kind | `residual.rs:78`, `families.md:40` |
| 12 | GELU-tanh as one op | New functionality (expected) | `base.rs:639`, `families.md:45` |
