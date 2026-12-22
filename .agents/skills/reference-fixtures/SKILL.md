---
name: reference-fixtures
description: Prove a rheon layer, op or model correct against the model authors' public code, with fixtures of made-up weights and the invariance tests its promises need. Use when adding a layer, op, kernel or model to rheon, writing or extending a fixture generator, choosing tolerances, or checking a device backend against the CPU.
---

# Reference fixtures

Correctness is the first of rheon's promises about numbers:

| Promise | Compared with | How closely |
| ---- | ---- | ---- |
| *Right* | The model's public reference code, at a fixed version | Within stated limits |
| *Repeatable* | The same run again: same input, settings, version and hardware | Every byte |
| *Independent* | The same conversation in rheon, read one token at a time, on one host | Every byte, on qualified paths and hosts: cuts, batches, hosts and memory change nothing |
| *Portable* (claimed per path) | rheon's CPU | Every byte |
| *Replay* (a test tool) | A recorded run of another engine | Every byte, on the GPU it was recorded on; a capture is used once two captures of the same run are bitwise equal |

Who decides what:

| Question | Decided by |
| ---- | ---- |
| What the model computes | Its authors' public code, at a pinned version; never another engine's bytes |
| What compressed weights mean | The format's own definition |
| Where values round, in which order sums run | rheon's declared arithmetic, including the profile, product weights and op-specific choices |

Profiles have no version yet. Record the actual arithmetic and hardware with saved state and measurements.
A fixture proves a numerical claim on the paths it exercises. See [qualification](../../../docs/design/numbers.md#qualification).

## Generators

- One script per fixture set, beside the tests that read it (in the crate's `tests/fixtures/`). Record the reference version and the
  environment needed to regenerate the fixture: a PEP 723 header pinning the reference libraries (`torch`, `transformers`), so `uv run`
  reproduces it. Find a generator for a comparable operation or model and follow it; to regenerate a fixture, run the script that
  produced it.
- Import the authors' modules and run them; don't re-implement the model in the script. Offline (`HF_HUB_OFFLINE=1`), one thread,
  deterministic algorithms, seeded generators.
- The docstring says what is written and why each size was chosen.
- Commit small synthetic outputs (safetensors and JSON) with the reference version. Keep captured tensors from real
  checkpoints outside the repository.
- Read local fixtures with [`rheon_testing::fixtures!`](../../../crates/rheon-testing/src/fixtures.rs). For another crate's
  fixtures use its `testing` feature and accessor, as in [the CPU backend](../../../crates/rheon-backend-cpu/src/testing.rs).

## Preserving existing bytes

Before replacing a loader or implementation, capture the working path on a made-up model. Keep this regression check
separate from the comparison with the authors' code.

- Use [`rheon_testing::baselines`](../../../crates/rheon-testing/src/baselines.rs) to collect each step's scores and retained
  state by name. Include partial acceptance and a fork where applicable. [GLM-5](../../../crates/rheon-arch-glm5/tests/baselines.rs)
  keeps separate captures per profile and backend. Enable the `baselines` feature of `rheon-testing` when using
  `baselines::writers` to name decoder states.
- **Capture and verify separately.** [`Recorded`](../../../crates/rheon-testing/src/recorded.rs) overwrites expectations
  whenever `RHEON_RECORD` is set, even to `0`. Scope it to the intended capture test on the original path. Unset it and
  repeat that path to confirm the bytes, then check the replacement against the same files. Compare safetensors by named
  tensors with `check_tensors` or `check_gpu_tensors`.
- On another GPU kind, report the skipped recorded-byte assertion. Still exercise accuracy and repeatability, and
  compare whole and split runs under fixed arithmetic. The GPU helper only handles the recorded comparison.

## Made-up models

A made-up model is the real configuration shrunk, run end to end through the authors' code:

- Keep every kind of layer and every option the checkpoint uses, in the same pattern (three delta layers, then attention, say), for
  each model type in scope.
- Keep the ratios that change indexing: query heads to key heads, value heads to key heads, streams, experts a row.
- Use sizes that catch stride and boundary bugs: shard counts that don't divide evenly (the last shorter), a prompt longer than any
  budget or window, so a later row sees more than it reads.
- Write weights as the real checkpoint names and stores them (norm conventions, stacked or one-by-one experts, shards), so the loader
  is tested too. Write the settings as a `config.json` would have them, omitting keys the checkpoint omits.
- Pick seeds with no tie at a selection's edge when the authors' pick among equal scores is implementation-defined (`topk`), and say
  so in the script.
- Record logits after each stage (`logits.{n}` after n layers), not only at the end, so a failure points at a layer.

Traps that cost earlier ports rounds:

- Casting the whole model (`model.to(bfloat16)`) also rounds buffers the authors keep in `f32`, such as rotation tables. Cast as the
  authors' own loading does.
- Read what an output means before using it: a library's `hidden_states` may hold a layer's input, or a state before the last norm or
  mix.
- Where the authors have a fast form and a step-by-step form of a recurrence (chunked against token by token), say which the fixture
  uses.
- Integer tensors (I64) may not survive every tool on the way; if the fixture stores them another way, test the real checkpoint's
  form too.

## Tolerances

Set the metric, its scale, a check that values are finite, and the bound per operation, dtype and arithmetic profile. A bound is a
claim, written in the test with its reason:

- Calibrate on inputs apart from those the test checks; measure the spread first, then set the bound and quote it in the test and in
  [numbers](../../../docs/design/numbers.md), where a family's limits are.
- Exact operations (gathers, integer work) are byte for byte. Selection is exact on identical scores with the same tie rule (two
  rheon paths, a device against the CPU); the computed scores and weights around it are compared under their own bounds.
- Against the authors' code, every pick outside the ambiguous band agrees. Inside it, a pick may be swapped only for a candidate whose
  score, with its error allowance, overlaps the cutoff (twice the bound when both scores share one absolute allowance): a near tie may
  go either way, a much worse candidate may not.
- Show that the bound discriminates: a plausible wrong variant (a full budget instead of the index's, the other gate) must fail it.
- Never widen a bound for one row without showing why that row differs (an exact tie in the reference, say), and only for that row.

Bounds earlier ports used, as examples, not defaults:

| Comparison | Metric | Bound |
| ---- | ---- | ---- |
| A made-up model's logits against the authors' code (Qwen4, CPU) | Absolute error / `max(1, abs(reference))` | First layer bit for bit, then layers/256 |
| The same, a converted checkpoint (Qwen3.5) | The same | layers/64; 1/8 for row 3 in prefixes 3 and 4 only, after an exact router tie |
| A made-up model on Metal against the CPU (Qwen4, `bf16`) | Absolute logit error, of the largest reference logit | 1/16; greedy picks agree where both rows' margins are clear |

## Invariances

Check repeatability for the same run. Test independence under fixed arithmetic on each backend that claims it.
A Replay cut that changes rounding falls outside that claim.

- **Model and state:** a prompt read whole and in pieces with uneven cuts; decoding token by token against several rows checked at once,
  kept in full and in part, then a fork; causality (a later token changes no earlier output); a sequence alone against the same
  sequence beside one of another length, its outputs and retained state byte for byte.
- **Each optional execution capability** (guessing ahead, prefetch, a store): on qualified paths with fixed arithmetic,
  require identical committed token ids on and off. Compare logits and retained state directly wherever their bytes
  are promised. Keep the checkpoint's own model options fixed.
- **Placement and parallelism:** several emulated ranks with varying counts and uneven budgets, against one.
- **Budgets, windows and blocks:** just below, at and past each edge.
- **Recurrent state** (Mamba-like, delta layers): state carried over long runs and across cuts, against one pass.
- **Unusual norms and inputs** (Gemma-like): the intermediate values and the weight convention (`w` against `1 + w`), not only logits.

## Edge cases

Write them as tests, not comments: NaN and infinite inputs; ±0; ties (which id wins); values that underflow (test subnormals with the behavior the
arithmetic profile specifies; a GPU may flush them); NaN payloads (compare NaN as NaN, not by bits, where a backend may change the
payload); a step that keeps no rows; sizes past `u32`; integer tensors in a checkpoint (I32 and I64, their shapes and byte counts);
empty and single-row inputs.

## Device tests

- Share CPU comparisons through [`rheon_testing::ops`](../../../crates/rheon-testing/src/ops.rs) and on-device
  invariance, buffer and queue tests through [`rheon_testing::contract`](../../../crates/rheon-testing/src/contract.rs).
  Use different output fills to expose unwritten bytes and values that distinguish alternative reduction orders.
- Follow `AGENTS.md`: mark them, and without the device check the test itself once with the CPU backend in the device's place. Say
  where each test ran.
- A test that waits on another thread has a deadline, and releases what it holds before asserting, so a regression fails instead of
  hanging.
- Mutation checks (breaking the code on purpose to see a test fail) prove a new bug or invariance test; never run them on a GPU
  beside timing runs.

## The real checkpoint

Where the model doesn't fit the reference's host, cut the checkpoint (a few layers, in the reference's precision, the tables it reads
remapped) and compare teacher-forced picks: each row's pick given the true earlier tokens. A free run may part at a near tie; check the
margin there before calling it a bug. Per-layer logits locate a difference. Another engine's tokens are a comparison, recorded with
its version.
