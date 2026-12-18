# MLX kernels

Headers from [MLX](https://github.com/ml-explore/mlx) 0.32.4, commit `36969c094354086e15d2a327a9c50feb20b9cf11`, directory
`mlx/backend/metal/kernels`. The files are unmodified; `SHA256SUMS` lists them, and a test checks it. MLX's license is in
`LICENSE`. It is part of every shader source that rheon compiles, so it also ships in binaries.

To update, copy the same files from another release, update the version, commit and checksums here, and run the byte
fixtures again.

`fp_quantized.h`, `fp4.h` and `fp8.h` come from an installed 0.32.4 wheel, whose other headers match the checksums here. Their
products of small floats add otherwise than the format, so rheon only times them beside its own (`Form::Mlx`), a diagnostic.

rheon applies small patches when it loads these headers (`PATCHES` in `src/kernels.rs`), where the code isn't defined. None
changes an answer. In `quantized.h`:

- `qmv_impl`, with outputs that aren't a multiple of 4, has two SIMD groups write the same values to the same places. Now
  each output has one writer.
- `qvm_impl`, with inputs that aren't a multiple of 32, gives lanes without an input uninitialized weights, then multiplies
  them by zero. Now they start at zero.

- `qmv_impl`, `qmv_fast_impl` and `qvm_impl` form pointers past the data, for lanes without an input and after the last. Now lanes
  keep their part's pointers, and add their place where they read (`LANES` in `src/kernels.rs`). `qvm_impl` also offsets its
  pointers before it returns for columns it doesn't have; now it returns first.

In `gemv.h`:

- Both kernels move a partial tile of outputs back and store all of it. Now each output has one writer.
- `GEMVKernel` adds across SIMD groups after a barrier that only some threads reach, and that doesn't cover the memory they
  share. Now all threads reach it, and it does.
- `GEMVTKernel` has a barrier in its loop, for speed, that a partial group skips. Now it has none.

In `loader.h`, `quantized.h` and `mma.h`:

- `BlockLoader`, `QuantizedBlockLoader` and `store_result_safe` form pointers past the data in a short tile, for lanes that then
  do nothing. Now they keep the base pointer and an index, and use it in range.

In `quantized.h`, `QuantizedBlockLoader` multiplies a row's place by its bytes a pack before it divides by the values a pack, in 32
bits, so a start or a stride whose bytes fit can overflow first, at up to 8 times their size. Now it multiplies in 64 bits.

In `steel_gemm_fused.h`, the arguments for adding to another matrix are only read where they exist.

The router's scores, and the gate of a pooled index, use `gemv_t` with its matrix's rows and columns exchanged (`exchange` in `src/kernels.rs`): the same terms
in the same order, from other addresses.
