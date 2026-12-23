# rheon-backend-cuda

**Awaiting NVIDIA device qualification.** CPU stand-ins check device test fixtures.
A scalar host fixture checks packing, rounding and selection.

It is rheon's backend for a GPU with memory of its own, there to show which backend contracts hold off shared memory, and then to
be a second place to measure speed. Use it to build for NVIDIA GPUs; don't rely on its answers until its tests have passed on one.

## Where it fits

It fills the backend slot of `Engine<…>` (the builder's `using_backend`). It implements `rheon-core`'s backend traits and the op
families of [`rheon-layers`](../rheon-layers/README.md) for its own `Backend`, binds the driver through `cudarc`, and shares what
a GPU queue does with Metal through [`rheon-queue`](../rheon-queue/README.md). The facade re-exports it as `rheon::cuda`, behind
`rheon`'s `backend-cuda` feature. [Backends](../../docs/design/backends.md#cuda-backend) owns the subject.
[The crate's documentation](src/lib.rs) has its API.

## How it is used

In the builder, as `rheon-arch-glm5/tests/backends.rs` builds GLM-5 on it (compiled there, never run), with the facade's
`backend-cuda` and `quant-mlx` features and room for its store:

```rust,ignore
use rheon::{Engine, cuda::Backend, family::Tensors, quant_mlx::Affine, safetensors::Checkpoint, settings::Layers};
use rheon_arch_glm5::family::{Glm5, REFERENCE};

let tensors = Checkpoint::read(&dir)?;
let mut ready = Engine::for_model::<Glm5>()
    .with_tensors(Tensors::new(&dir, &tensors).stored_as::<Affine>())
    .using_backend(Backend::new()?)
    .with_settings(Layers::new().toml(REFERENCE).change("store.gib=1")?.settings()?)
    .build()?;
```

## State

- **Forward paths** for GLM-5, Llama, Qwen3.5, Qwen4 and DeepSeek-V4.1. Dense weights,
  MLX affine and small floats depend on the selected features. The recurrent and once-rounded
  latent paths take Native. Index scores support both profiles and both head orders.
  Picked reads support wide and block weights, including the configured replay profile's
  BF16 numerator and unrounded denominator. Picked attention still checks picks on the host.
- **Resident routing** supports softmax with score weighting and listed dense or affine
  SwiGLU experts, including palettes. One four-byte invalid-pick flag is checked at batch
  completion. Failed batches have unspecified outputs. Partial lists use the existing host
  path in the builder. Early routing, pinned in-place combines and backward ops are absent.
- **Qualification** uses host simulations and CPU stand-ins. The five families declare
  device tests. None has run on NVIDIA hardware.
- **Measured:** nothing.
- **Open:** its device tests on a GPU, then what memory of its own changes, a real model, its profiles and a comparison
  ([#170](https://github.com/cylewitruk/rheon/issues/170)).

## Compile the kernels off device

### NVIDIA compiler and assembler

On an ARM64 host with Docker, Bash, curl, shasum and unzip, run from the workspace root.

```bash
bash crates/rheon-backend-cuda/tools/native.sh sm_86 sm_89 sm_120
```

The script verifies NVIDIA's Linux ARM64 12.8.93 compiler wheels and uses a digest-pinned
Python container with two CPUs, 2 GiB of memory and no network. Cache the wheels, Cargo
dependencies and container image for offline use. NVRTC gets the runtime's translation
unit and flags. Each target compiles twice. The script compares PTX and cubin bytes and
prints their SHA-256 digests. See `target/cuda-12.8/sm_*/1.resources` for ptxas registers,
stack and spills. Check the actual device target before profiling. Compiler reports cannot establish runtime cost.

CI runs the scalar source fixture and NVIDIA builds on an ARM64 Linux CPU. The
`cuda-compiler-reports` artifact contains flags, hashes and resource reports. The driver
loads PTX at runtime. It can generate different machine code from the offline assembler.

### Clang

From the workspace root, use an LLVM Clang built with the NVPTX target. The setup command downloads two pinned NVIDIA
archives, checks their SHA-256 digests and extracts CUDA 12.8 headers and `libdevice` under `target/`. It needs Bash,
curl, shasum and unzip. Skip setup if `CUDA_PATH` names a local toolkit. On macOS with Homebrew LLVM:

```bash
bash crates/rheon-backend-cuda/tools/ptx.sh setup
export CLANGXX="$(brew --prefix llvm)/bin/clang++"
bash crates/rheon-backend-cuda/tools/ptx.sh sm_89 > kernels.ptx
```

Once Cargo's dependencies are cached, repeat the last command offline with `CARGO_NET_OFFLINE=true`. Use the same
Clang version, toolkit and target when comparing PTX. The script sends the backend's full translation unit to Clang.
The script supplies an empty cuRAND header for Clang's wrapper because these kernels use no cuRAND functions.

Where NVRTC is installed, compile with the backend's own compiler options without opening a GPU:

```bash
cargo run --locked -p rheon-backend-cuda --example ptx -- compute_89 > nvrtc.ptx
```

Clang and NVRTC can emit different instructions. Neither build alone verifies the arithmetic.
The backend compiles for the actual device on startup.

To exercise the Qwen4 and DeepSeek-V4.1 fixtures with CPU stand-ins, run

```bash
cargo nextest run --locked -p rheon-arch-qwen4 -p rheon-arch-deepseek4 --test devices --run-ignored only -E 'test(/^reference::/)'
```

## Run on one CUDA device

Use a driver exposing CUDA 12.8 or later, and NVRTC supporting the device. From the workspace root:

```bash
bash crates/rheon-backend-cuda/tools/device-tests.sh
```

Use `list` to inventory the same selection without a device. The script runs the backend and five families' ignored CUDA
tests serially and reports the revision, toolchain, device, driver API and NVRTC versions. Run separately from benchmarks.
With two devices, also run:

```bash
cargo nextest run -p rheon-backend-cuda --all-features --run-ignored only -E 'test(memory_of_another_device_is_refused)'
```

A [dense checkpoint capture](../rheon-arch-llama/README.md#capture-logits) takes separate inputs.
[CUDA qualification](https://github.com/cylewitruk/rheon/issues/170) tracks the remaining evidence.

## To know

- **Features:** `quant-mlx` (`rheon-quant-mlx`'s `Affine`) and `quant-fp` (`rheon-quant-fp`'s `BlockFloat`). Without them it has
  `Dense` alone.
- **Loaded at run time.** The driver is loaded dynamically, so no toolkit is needed to build. `Backend::new` (or `on(ordinal)`)
  fails without a driver or device, and compiles every kernel at once with NVRTC: no fast math, no flushing to zero, no
  contraction.
- **Memory is the device's.** The host reads and writes it only by copies, and uploads are synchronous. `keep_ready` does nothing;
  `traffic` counts copies and host transfers. The default products decode paletted and escaped matrices first.
- **Experts** that miss on the device come from a cache of records in host memory (`rheon_experts::Hosted`) behind the store's
  reader; tests put it there, and the builder has no reader that does.
