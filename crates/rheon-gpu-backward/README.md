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
  This trades repeated dot products for bounded scratch and avoids atomic adds.
- The [shared fixtures](../rheon-testing/src/ops/backward.rs) and [affine cases](../rheon-quant-mlx/src/testing/affine.rs)
  have run against the CPU on Metal and software Vulkan. The [Llama fixture](../rheon-arch-llama/tests/train/device.rs) checks a
  chunked update and checkpoint resume.

Run the device tests from the workspace root on the corresponding hardware.

```sh
cargo nextest run -p rheon-backend-metal -p rheon-arch-llama --all-features -E 'binary(gradients) | test(metal_update_and_resume)'
cargo nextest run -p rheon-backend-cuda -p rheon-arch-llama --all-features --run-ignored only -E 'binary(gradients) | test(cuda_update_and_resume)'
```

See the [Vulkan checks](../rheon-backend-vulkan/README.md#check-inference-and-training) for hardware and software runs.

The [CUDA host checks](../rheon-backend-cuda/README.md#compile-the-kernels-off-device) exercise gradient kernel
bodies and the warp RMS inverse on the CPU, and compile the full translation unit to PTX. Hardware execution is still outstanding for CUDA.
