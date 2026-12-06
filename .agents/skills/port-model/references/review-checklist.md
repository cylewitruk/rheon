# Review checklist

What review rounds of earlier ports found again and again, most common first. Check a round against it before sending it, and name
the relevant rows in the round's questions.

| Risk | Look for |
| ---- | ---- |
| A test that doesn't prove its claim | A fixture that never reaches the case (shards that never cross a boundary, a prompt inside the budget); data written but never read; a refusal test that fails for another reason; a bound looser than the plan claims; both arms of a comparison taking the same path. Break the code on purpose: the test must fail |
| Wasted work | Copies or casts per call (weights converted on every step); reading or decoding a whole cache to use part of it; a lock or an allocation per element; results computed for rows nobody reads; buffers allocated and unused |
| Overflow and early panics | Index arithmetic in `u32` or a kernel's `int` where sizes reach past it (use 64 bits for places); `slot + 1` at the end; a panic or an index before the input is validated |
| NaN, ties, ±0, ∞, subnormals | `f32::max` dropping NaN; NaN turned into 0; rounding to `bf16` creating a tie at a cutoff; a softmax of all `−∞`; 0/0 when nothing is picked; overflow near `f32::MAX`; flushed subnormals; NaN payloads compared by bits across devices |
| Docs that claim too much | "Bit for bit" without saying where; a plan that contradicts itself after a change; numbers whose workload or timing window isn't stated; text that still credits an older tool |
| Check, fork, partial acceptance, replay | Which row a partly kept check keeps; what a fork shares; a step that keeps no rows; the waiting row after a rejection |
| Causality | Change only a later token: every earlier output must stay the same. This also catches a reference that isn't causal |
| Atomic publication | Make a later state or sequence refuse to finish: every state already committed must stay where it was (recurrent states, waiting rows, grown caches), not half-advanced |
| Settings against the authors' defaults | A key the checkpoint omits taking the nearest family's default; legacy keys and their precedence; a nested configuration's fallback; a declared count of zero |
| Equal byte lengths read as the wrong thing | A dtype or shape accepted because its byte count matches (`bf16` for `f32`, 4×8 for 2×16 streams, `f16` for `bf16`, I32 for I64, a reshaped buffer). Check dtype and shape, not length |
| Feature and target gating | Code dead under one feature alone; a dependency's feature hidden by workspace unification; a Unix-only crate pulled into a generic one; a new public field breaking struct literals |
| Lifetimes, hangs, concurrency | A guard held across a wait or a shared lock; a worker's panic leaving a waiter forever; state shared between two encodings in flight; a threadgroup race; tests sharing a temporary folder; a test that can hang on its own gate |
| Composition and other families | A new mandatory bound on a shared trait; behavior that changes with placement or executor; another family's bytes changing under a shared refactor |
| Measuring | An under-occupied launch; a contiguous layout where the real one is scattered; attributed bytes reported as disk pages; no control that isolates one cause |
