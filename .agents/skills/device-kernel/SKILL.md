---
name: device-kernel
description: Add or change a GPU kernel in a rheon backend (Metal, CUDA) for an op whose contract and CPU implementation exist - numerics under the arithmetic profile, launch and indexing rules, registering the source, format gating, device tests and measuring alternative forms. Use when implementing an op on a GPU backend, porting a kernel between backends, optimizing a kernel, or debugging a device result that differs from the CPU.
---

# A device kernel

Read [`AGENTS.md`](../../../AGENTS.md), [Numbers](../../../docs/design/numbers.md) and the relevant
[backend](../../../docs/design/backends.md) first. An op's contract is its trait in its family's module of `rheon-layers`.
Trace the arithmetic the caller selects down to the launch, including the profile, weight arithmetic and op-specific rounding.
Profiles have no version yet. Record the arithmetic and hardware alongside results.

## 1. Before writing

- **Start from the contract and CPU implementation.** If either is missing, add it first
  ([new-capability](../new-capability/SKILL.md)), with fixtures against the authors' code
  ([reference-fixtures](../reference-fixtures/SKILL.md)).
- **Look for a kernel that already does most of it** in this backend or another. Extend a suitable reduction or specialize an
  existing kernel, for example with a Metal function constant.
- **Decide what each output promises.** The authors' code decides accuracy. Compare with the CPU within the op's bounds or
  byte for byte where required (Portable paths, gathers, integer work). Separately identify what must stay byte-identical
  on the device when a call is cut or batched. Set accuracy limits before measuring and check them on held-out inputs.
- **Measure competing forms** with an independent checker ([bench-protocol](../bench-protocol/SKILL.md)). Use production
  shapes, layouts and occupancy. Rotate large weights beyond cache. Time decode and prompts separately. Check the
  crossover in the engine. A [tie in isolation](../../../docs/benchmarks/backends/shared-reads.md) can hide a decode regression.
  Keep the winner, or one per shape where measurements cross.

## 2. Where it goes

Trace a comparable kernel through the backend's `src/kernels.rs`, compilation and launch. Op families are always compiled.
Gate only code that needs a weight format's crate behind its feature (`quant-mlx`, `quant-fp`). Keep device details in the
backend. Check the assembled source and compiler options for contraction, subnormal handling and math precision.

On Metal, include template arguments and function constants in the pipeline identity. Check `needs_simd` and
`reads_addresses`. Use the existing `base::tiles` probe for 8 × 8 matrix arithmetic. Keep the pinned MLX headers intact
and follow the [patch and notice rules](../../../docs/design/backends.md#kernels).

## 3. Numerics

- **Preserve rounding points and reduction order.** Metal's safe math can still fuse a multiply and add. In rheon's own
  Metal kernels set `#pragma METAL fp contract(off)` per file and use explicit `fma` where required. Ports such as
  [`gemv_rows`](../../../crates/rheon-backend-metal/kernels/rows.metal) keep MLX's contraction under either profile.
  Compile them after the MLX headers without adding that pragma. [Replay](../../../docs/design/backends.md#replay-on-metal)
  also pins the dispatch recipe.
- **Check [CUDA](../../../crates/rheon-backend-cuda/README.md#state) support per op.** Latent attention refuses Replay,
  while index scoring handles both profiles. NVRTC contraction is off here. Use `fmaf` for fused `f32` operations.
- **Check device functions.** For CPU byte equality, share an implementation of functions such as `exp`, `log` and `tanh`
  or prove equality over the inputs used. Otherwise state and test the error bound.
- **Make selections deterministic.** Encode the tie and NaN rules explicitly so scheduling cannot decide a pick.
  For example, block scores rank NaNs last and ties by lower position. Check scores and weights against their own bounds.
- **Check exceptional values.** `max` and `min` may drop NaNs and a GPU may flush subnormals. NaN payloads can differ
  across devices. Compare NaNs by class unless the contract fixes canonical bits, then emit and test those bits.

## 4. Launches

- **Keep the arithmetic declared for each logical chunk**, including Replay's shape-dependent choices, through splits
  and batching. On independent paths, changing the tile, batch composition or buffer offset must preserve each row's bytes.
- **Validate at recording time.** Reuse operand checks from `rheon-layers`. Reject unsupported arithmetic, layouts,
  dtypes and sizes. Use `Batch::atomically` where a failed recording could leave partial work.
- **Check data-dependent indices** before use. Fail the batch on an invalid token id or pick without reading at that
  index. If the host checks a copy, consume that checked copy.
- **Check offsets before narrowing.** Include intermediate products, strides and the last row. Use 64-bit offsets or
  prove the full range fits a narrower kernel. Keep even unused lanes from forming pointers past the data. On Metal,
  express empty slices with a zero-length `View::part` so dispatch binds at the allocation's start. Ignore that address.
- **Check partial tiles.** Give each output one writer, size shared scratch for the launch and synchronize before threads
  read each other's writes. Every thread in the group must reach each group barrier, including lanes with no data.
- **Declare reads and writes**, including buffers reached through addresses. Keep them alive through completion.
  [Queue grants](../../../docs/design/backends.md#gpu-queues-rheon-queue) exclude conflicting accesses across queues and
  the host. Order dependencies with waits. Keep mutable bindings separate for encodings in flight. Metal places barriers
  by byte range, so stay within `View::bytes()` and write only to `Use::Write` buffers.
- **Keep required host waits**, including demand reads and exchanges. Extra round trips can leave the GPU idle and lower
  its clock. Match the engine's [keep-awake settings](../../../docs/benchmarks/backends/keep-awake-launch-length.md) when timing.

## 5. Tests

- **Exercise public entry points.** Reuse or extend [`rheon_testing::ops`](../../../crates/rheon-testing/src/ops.rs) for comparisons
  with the CPU. Vary dtypes, alignments, offsets, empty inputs, uneven sizes and both sides of each dispatch threshold.
  Cover ties, NaNs, ±∞, ±0 and subnormals where applicable. Use inputs that distinguish modes. Test invalid operands,
  unsupported requests and rollback after a recording error.
- **Test independence on the device.** Extend the [shared contracts](../../../crates/rheon-testing/src/contract.rs).
  Compare rows alone, together and in cuts across dispatch thresholds. Use different output fills to expose unwritten bytes.
  For order-sensitive reductions, check that reversing the sum changes some `f32` fixture bytes, as in
  [feeds](../../../crates/rheon-testing/src/contract/feeds.rs). An `Exact*` trait records the claim. Only tests qualify a path and host.
- **At the state owner**, where independence is claimed, compare output and state bytes across prompt cuts, with
  sequences together and apart, and with launches apart. Exercise forks, rejected checks and a step that fails to publish.
- **Check bounds directly** at buffer ends and padding. [Metal shader validation](../../../docs/design/backends.md#kernels)
  has missed overreads and increased threadgroup memory use. One pipeline gave wrong results under validation alone.
  Compare with an uninstrumented run.
- **Mark device tests** with `#![cfg(target_os = "macos")]` for Metal or `#[ignore = "needs a CUDA device"]` for CUDA.
  Without the device, substitute the CPU to check each test. Say where each passed. Keep device tests off
  a GPU running benchmarks.

## 6. Done

- Run Clippy on all targets with all backend features, each alone and none. Check the backend builds without the device.
- Compare with the forms replaced. Record results per [bench-protocol](../bench-protocol/SKILL.md#recording) and link
  them from [status](../../../docs/status.md). Retire losing experiments after an independent reader verifies all callers
  and the measurement showing each lost.
- Use the [review checklist](../port-model/references/review-checklist.md) for numerics, overflow, gating, concurrency and wasted work.
