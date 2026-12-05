# Every affine width

`rheon-quant-mlx` reads MLX's affine format at 1, 2, 4 and 8 bits, in groups of 32, 64 or 128. MLX also writes 3, 5 and 6 bits, and
checkpoints use them: mixed conversions keep experts at 3 bits, and 5 and 6 bits sit between 4 and 8 in size and accuracy. This plan
adds them on the CPU and on Metal, for every operation that reads affine weights.

## The layout

MLX packs each row of a matrix as one stream of bits, the first value in the lowest bits: value `i` is bits `i·b` to `(i + 1)·b − 1`
of the row, read as a little-endian number. For 1, 2, 4 and 8 bits a value never leaves its 32-bit word, which is how rheon reads them
today (`32 / bits` values a word). For 3 and 5 bits, 8 values fill 3 and 5 bytes; for 6 bits, 4 values fill 3; a value may cross a
byte, and a word. MLX's kernels read them in those packs (`get_pack_factor`, `get_bytes_per_pack` in its `quantized.h`).

A row holds `cols · b / 8` bytes, and the words of a tensor are `rows × cols · b / 32`. Groups of 32 or more keep that whole for every
width. Scales and biases don't change. `cols` is taken from the number of scale groups, and a row must have exactly `(cols / 32) · b`
words, counted with checked arithmetic; other lengths are refused, and reading a row's last value never reads past it.

## What changes

| Where | What |
| ---- | ---- |
| `rheon-quant-mlx` | `AffineParams` takes 1, 2, 3, 4, 5, 6 and 8 bits. Sizes come from bits per row, not values per word. The CPU reads a value from the stream: from one byte, or two where it crosses. The crate's description of the layout says so |
| `rheon-backend-cpu` | Nothing of its own: products, embeddings and experts read values through `rheon-quant-mlx` |
| `rheon-backend-metal`, MLX's kernels | The vendored `quantized.h` already reads every width. Each kernel that rheon instantiates gets instances for 3, 5 and 6 bits, with MLX's choice of kernel for each width and shape recorded with the dispatch recipe. As in MLX, `qmv_quad` stays for widths that are powers of two: it addresses values as `32 / bits` a word. rheon chooses it today at an inner width of 128, or 64; odd widths take MLX's other kernels |
| `rheon-backend-metal`, rheon's kernels | Where they assume `32 / bits` values a word (the element-wise dequantization), or read a value from one byte (`unpacked` in the fused kernels), they read from the stream as the CPU does. The picked and routed wrappers leave unpacking to MLX's kernels: what changes there is the host's dispatch, and alignment for the fast paths, which comes from the width's pack. The fused kernels' 4-bit tile stays as it is; other widths get their own rule |

No other crate changes: a format's width is a value of its parameters, read from the checkpoint's configuration, per tensor.

## Order

| | What | Shows |
| ---- | ---- | ---- |
| 1 | `AffineParams` and reading values on the CPU | For each width and group size, with a scale of 1 and a bias of 0, the raw codes MLX packed: the first and last value of a pack, values that cross a byte and a word, a row's last value. Lengths that don't fit are refused |
| 2 | Products in both directions, embeddings and experts on the CPU | Fixtures of their own for stored products, rounded products and embeddings, as each already rounds at the other widths; within the limits of the dequantized matrix's |
| 3 | MLX's kernels on Metal at 3, 5 and 6 bits | Raw output bytes equal MLX's on the same GPU (*Replay*), at a pinned MLX revision, dispatch and device |
| 4 | rheon's own kernels, alone and through the picked and routed wrappers | Equal to MLX's kernels or the CPU, as each kernel already promises at the other widths; split and fused routes agree bitwise |
| 5 | A made-up model at 3 and at 6 bits | Runs to logits within the limits |
| 6 | The mixed Qwen3.8 checkpoint ([plan 26](26-qwen38.md), step 8) | Its first layer against the authors' code on the dequantized weights |

## Speed

A value that crosses a byte costs more work to read. Each width is timed against 4 and 8 bits on the same shapes (one row and many; an
expert's three matrices) and recorded, so a checkpoint's choice of width can be weighed with its bytes.

## Not in this plan

MLX's other modes (`mxfp4`, `mxfp8`, `nvfp4`), GGUF's formats, and CUDA ([plan 25](25-cuda.md) takes affine widths as it finds them).
