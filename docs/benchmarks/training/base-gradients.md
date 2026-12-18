# Gradients of the base families, on the CPU

**What was measured.** How far the CPU backend's backward of each base family is from two references, in `f32`: `torch`'s autograd of
the same function on the same inputs, and central differences of rheon's own forward. A distance is of the larger of the value and
one; the bound is what the test allows. No host and no revision were noted; they came with
[#46](https://github.com/cylewitruk/rheon/pull/46) and [#47](https://github.com/cylewitruk/rheon/pull/47), and
`rheon-backend-cpu/tests/backward.rs` and `backward_attn.rs` hold them. Inputs are made up, a few rows by at most 33 values. The
rotation's and token statistics' shapes beyond the first were measured on an Apple M4 Max (64 GB) at revision 72a19f1, with
[#168](https://github.com/cylewitruk/rheon/issues/168).

| Families | Against | Largest measured | Bound |
| ---- | ---- | ---- | ---- |
| Products (input and matrix), both norms, elementwise functions, SwiGLU, the feed-forward layer, plain residuals, token statistics | Autograd | 1.8e-6, for the feed-forward layer's three products | 1e-5 |
| The same, at several shapes; token statistics at five, rows 1 to 33 wide | Numerical gradients, a step of 1e-2 | 9.5e-5, for the widest product; 3.7e-5 token statistics | 1e-3 |
| Rotation, and attention's reads: plain, with a sink, with a soft cap | Autograd | 2.4e-7 | 1e-6 |
| The rotation at six shapes (heads, channels, how many turn, which and how paired, steps between places, spans), and reads of two sequences in a call, grouped heads, a window, a sink and a soft cap | Numerical gradients, a step of 1e-2 | 1.4e-5; 1.1e-5 the rotation | 1e-4 |

- **The bounds tell a wrong gradient:** a norm's without its mean's term fails 1e-3, and a read without its sink fails 1e-6.
- **Bitwise, not measured as a distance:** a contribution added in place, or by `AddGradient`, against the sum of two; a matrix's
  gradient folded over several calls against one call; a second form of that gradient, fixed blocks of rows, for two chunk lengths
  that are multiples of a block; a training read's output against the plain read's, in `f32` and `bf16`; a `bf16` read's gradients
  against those of its values in `f32`.
- **The head's statistics in blocks of rows** (`rheon-decoder/tests/head_stats.rs`): the whole chunk's statistics, rows' gradient and
  head gradient, bitwise, in `f32` and `bf16`, at two shapes and five sizes of block; both gradients within 1e-3 of numerical ones in
  `f32`, in blocks of 3.
