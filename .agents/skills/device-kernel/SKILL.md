---
name: device-kernel
description: Implement, port, optimize or debug a Rheon Metal or CUDA kernel for an existing op. Use new-capability first if the contract or CPU implementation is missing.
---

# Device kernels

Trace the public `rheon-layers` op from its caller to the CPU implementation. Identify the selected profile,
weight arithmetic, rounding points and reduction order. Set each output's error bound against the CPU before measuring. State which
outputs [must be exact](../../../docs/design/numbers.md#what-correctness-needs), such as picks shared between ranks or values that a
backward pass computes again.

Read the relevant backend before choosing a kernel or copying compiler flags.

- [Metal](references/metal.md) covers MLX ports, contraction, bindings, tile selection and shader validation.
- [CUDA](references/cuda.md) covers per-op support, compilation and device memory.

## Implement

1. Find a comparable kernel. Trace its registration through `src/kernels.rs`, assembled source and launch.
   Gate only dependencies on weight formats behind `quant-mlx` or `quant-fp`.
2. Preserve each logical chunk's declared arithmetic through batching, including Replay's shape-dependent choices.
   For CPU-exact transcendentals, share the implementation or prove equality over the inputs used.
   Encode tie and NaN order explicitly. Check scores and weights against their own bounds.
3. Reuse operand checks from `rheon-layers`. Reject unsupported arithmetic, layout, dtype or size at recording.
   Use `Batch::atomically` if failure could leave partial work. Validate ids and picks before indexing. Fail the batch
   on invalid values. If the host checks a copy, consume that copy.
4. Check strides, intermediate products and last-row offsets before narrowing. Use 64 bits unless smaller offsets
   provably fit. Keep idle lanes from forming invalid pointers. Give each output one writer, size scratch for the
   launch and make every thread reach group barriers before reading shared results.
5. Declare reads and writes, including indirect buffers. Keep them alive through completion and mutable bindings
   separate in flight. [Grants](../../../docs/design/backends.md#gpu-queues-rheon-queue) exclude conflicting access.
   Declare waits on the batch. The queue worker commits dependent work on the host once producers succeed.
   Preserve demand reads and exchanges. Extra round trips can leave the GPU idle and lower its clock.

## Verify

- Test public calls with [shared CPU comparisons](../../../crates/rheon-testing/src/ops.rs) and
  [device contracts](../../../crates/rheon-testing/src/contract.rs). Cover unsupported modes, rollback, dtypes,
  misalignment, empty and partial tiles, both sides of dispatch thresholds, ties, ±0, infinities, NaNs and subnormals.
  Check NaNs by class unless canonical bits are required.
- Compare output and state alone, batched, at different offsets and across cuts, within the bound. Compare bytes for a repeated run,
  and where the kernel is meant to give each row alone.
  Use different fills to catch unwritten outputs. For order-sensitive reductions verify that reversing a sum changes
  fixture bytes in `f32`, as in [feeds](../../../crates/rheon-testing/src/contract/feeds.rs).
  At the state owner test forks, rejected checks and failed publication.
- Follow [device test rules](../../../AGENTS.md#working-in-this-repo). Report actual hardware coverage.
  An `Exact*` bound alone cannot qualify a device.
- When choosing implementations, [measure](../bench-protocol/SKILL.md) isolated forms and verify dispatch
  crossovers in the engine. Keep tests off a GPU being timed.
