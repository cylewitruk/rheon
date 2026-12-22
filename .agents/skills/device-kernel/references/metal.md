# Metal

## Arithmetic and dispatch

- Safe math can still fuse a multiply and add. In rheon's own kernels set `#pragma METAL fp contract(off)`
  per file and use explicit `fma` where required. The prelude doesn't set the pragma.
- For MLX ports such as [`gemv_rows`](../../../../crates/rheon-backend-metal/kernels/rows.metal), preserve MLX's
  contraction under either profile. Compile after its headers without adding that pragma. Keep pinned headers intact.
  Follow the [patch and notice rules](../../../../docs/design/backends.md#kernels).
- For [Replay](../../../../docs/design/backends.md#replay-on-metal), pin the dispatch recipe too. Check template
  arguments and function constants in the pipeline identity, grid units, logical shape, strides and offsets.
- For dense forward products test both sides of `SHARED_FROM` and `TILE` in
  [`forward_rows`](../../../../crates/rheon-backend-metal/src/base.rs), including a partial last tile.
- Check `needs_simd` and `reads_addresses`. For 8 × 8 matrix tiles reuse `base::tiles` and keep a path with the same
  arithmetic where the probe fails. Across tile changes compare each row's lane assignments, tail, shuffle tree,
  cross-group sum and final cast with the one-row path.

## Bounds and synchronization

- Concurrent dispatches place barriers by byte range. Stay within `View::bytes()` and write only to `Use::Write`
  buffers. Declare resources reached by address even if the kernel never binds them directly.
- Express empty slices as zero-length `View::part`. Dispatch binds them at the allocation's start because a buffer
  cannot be bound at its end. Never depend on an empty part's address.
- Test buffer ends and padding directly. [Shader validation](../../../../docs/design/backends.md#kernels) has missed
  overreads, increased threadgroup memory use and produced a wrong result on one pipeline. Compare with an
  uninstrumented run before attributing a difference to the kernel.
