# rheon-gpu-backward

Metal, CUDA and Vulkan share the [training](../../docs/design/training.md#backward-families) operations in this crate.
Each backend records checked calls on its own queue, supplies its matrix readers and saves the normalizations
from its ordinary attention kernel. Metal and CUDA compile the same [kernel source](src/backward.h).
Vulkan binds the same calls to [GLSL](../rheon-backend-vulkan/kernels/training.comp) and
[attention gradients](../rheon-backend-vulkan/kernels/attention_back.comp).

- Dense and MLX affine products take `f32` gradients. A palette is decoded to scales and biases on the device.
- RMS backward uses the forward's inverse RMS. Metal and CUDA's warp reduction compute
  one inverse per row for the backward pass and keep the inner gradient sum in channel order.
- Matrix gradients continue their sums in row order across calls. LoRA down projections share activation loads
  in groups of up to three terms. A single term uses the same accumulation order.
- Attention reconstructs probabilities from maxima and sums. Each gradient tile visits its contributors in order.
  Contiguous cache spans are read in place. Other spans are joined on the device.
  Up to 64 rows share scaled Q·K and V·dY across tiles. Gaps skip both dots. Value-only
  gradients skip V·dY and the mean. The initial row block allows each dot plane the largest
  of 2²⁰ cells, one query row or an eighth of the requested cache gradient elements.
  Splitting rows also needs partial sums for requested key and value gradients. Within that total
  space the planner can fit more rows by dropping the sums or processing groups of key heads.
  Each group includes every query head sharing its keys and finishes before the next group starts.
  Intermediate blocks visit only the key span their rows read. Sums retain normalization precision
  until the group's last block writes or adds them.
  For a block spanning at least 1,024 keys, with key width at most 32 and no score steps,
  one thread owns each dQ channel. Both the mean and dQ traverse eight keys at a time
  with a single ordered sum. This repeats weight arithmetic across channels while sharing
  the same dots. For these reads the initial budget per plane is also at least 512 times
  the smaller of the query row count and the key span, up to the grid limit. At 16K with
  eight query heads, two K/V heads and 32 channels, each layer requests 72 MiB of scratch on Metal and Vulkan,
  or 144 MiB with CUDA’s f64 workspace. See [segmented measurements](../../docs/benchmarks/training/metal-segmented-attention.md), [query reductions](../../docs/benchmarks/training/metal-narrow-attention.md)
  and [long-context sizing](../../docs/benchmarks/training/metal-long-attention.md).
- Frozen resident SwiGLU experts replay the forward's projections, and the router pulls back score and weight gradients
  over the recorded picks. [Routed decoder fixtures](../rheon-arch-llama/tests/train/resident_moe.rs) exercise both expert
  weighting points, fused, parted and packed routes, and dense and MLX affine records. They pass on CPU, Metal and
  software Vulkan. Qualification on physical CUDA and Vulkan devices is pending.
- The [shared fixtures](../rheon-testing/src/ops/backward.rs) and [affine cases](../rheon-quant-mlx/src/testing/affine.rs)
  have run against the CPU on Metal and software Vulkan. The [Llama fixture](../rheon-arch-llama/tests/train/device.rs) checks a
  chunked update and checkpoint resume.

Run the device tests from the workspace root on the corresponding hardware.

```sh
cargo nextest run -p rheon-backend-metal -p rheon-arch-llama --all-features -E 'binary(gradients) | test(metal_update_and_resume) | test(/resident_moe::.*_metal$/)'
cargo nextest run -p rheon-backend-cuda -p rheon-arch-llama --all-features --run-ignored only -E 'binary(gradients) | test(cuda_update_and_resume) | test(/resident_moe::.*_cuda$/)'
```

See the [Vulkan checks](../rheon-backend-vulkan/README.md#check-inference-and-training) for hardware and software runs.

The [CUDA host checks](../rheon-backend-cuda/README.md#compile-the-kernels-off-device) exercise gradient kernel
bodies and the warp RMS inverse on the CPU, and compile the full translation unit to PTX. Hardware execution is still outstanding for CUDA.
