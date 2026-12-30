# rheon-backend-vulkan

Linux Vulkan inference, LoRA training and expert serving. Use the [CLI](../rheon-cli/README.md#linux-vulkan)
to run or serve a standalone model, or to serve experts for a routing rank. In the
builder, select `rheon::vulkan::Vulkan::ordinal(0).inference()` for full preflight.
The backend also opens directly for Native inference.

```rust
use rheon_backend_vulkan::{Backend, Projection};

let device = Backend::inference(0)?.with_projection(Projection::Scalar);
```

`Backend::inference(index)` checks every forward pipeline before loading weights. The
index counts hardware GPUs in Vulkan enumeration order. `Backend::on(index)` opens an
expert device and creates forward pipelines on demand. Grouped expert products and
the i915 hint are opt-in through the `Vulkan` driver. Enable `quant-fp` for small-float weights.

The [device requirements](../../docs/design/backends.md#vulkan-expert-serving) include
Vulkan 1.3, coherent mapped buffers, full eight-lane subgroups and `VK_KHR_shader_fma`.
Full inference also needs 8-bit and 16-bit buffer storage. See [hardware coverage](../../docs/status.md#gpu-correctness).

## LoRA

The [training operations](../rheon-gpu-backward/README.md) support single and stacked LoRA terms
added after base rounding, with `f32` or `bf16` activations and `f32` gradients and Adam state.
Dense, affine and paletted products use the forward weight readers. Linear backward adds each
completed dot product directly to the destination. Rows with two zero loss seeds contribute
positive zero without reading the logits. Stacked gate and up adapters retain their input
projections when requested for backward.

Attention saves two `f32` values per query head and reconstructs each probability during backward.
Training pipelines compile on first use and need 16-bit buffer storage. Packed products also need 8-bit storage.
The Intel Arc tests use the production shaders with denormal preservation and explicit FMA.

## Reproduce the shaders

Run from the repository root. The build uses Python 3, glslang and SPIRV-Tools.
The CI installer uses CMake, a C++ compiler, curl, tar and shasum.

```sh
bash .github/actions/vulkan-tools/shader-tools.sh "$PWD/target/shader-tools"
export PATH="$PWD/target/shader-tools/bin:$PATH"
python3 crates/rheon-backend-vulkan/tools/reproduce.py
```

The check builds and validates every module twice in separate directories, then checks
`kernels/modules.sha256`. Use `--update` after reviewing an intentional change to sources
or tools. The device check also hashes the embedded modules to detect
stale Cargo outputs. A hash does not cover driver JIT compilation.

## Check inference and training

On Linux with a Vulkan loader and cargo-nextest, point `VK_DRIVER_FILES` at the target
ICD. Confirm its first hardware GPU with `vulkaninfo --summary`. Keep the summary and
the revision alongside the results. Run one check at a time.

```sh
bash crates/rheon-backend-vulkan/tools/check.sh device
```

This checks the production modules, layer contracts, affine bytes, all five families and standalone CLI generation and chat.
It also runs the shared CPU comparisons for gradients, the Llama update and checkpoint resume, and the
[resident MoE training cases](../rheon-arch-llama/tests/train/resident_moe.rs) for a routed update, fixed picks and affine
experts. See [device coverage](../../docs/status.md#gpu-correctness) for the production run on Intel Arc.
The two i915 DMA-BUF checks and expert timings are separate. See
[forward inference](../../docs/design/backends.md#vulkan-forward-inference) for coverage.

For a diagnostic with Mesa lavapipe, select the software ICD with `VK_DRIVER_FILES` and install
`vulkaninfo`. If lavapipe defaults to four lanes, set `LP_NATIVE_VECTOR_WIDTH=256` for eight lanes.

```sh
python3 crates/rheon-backend-vulkan/tools/software.py
```

The script reads the CPU adapter's Vulkan profile, copies the sources and builds in a separate target directory.
Only the copy admits a CPU adapter and replaces `OpFmaKHR` with `GLSL.std.450 Fma`, which can split a multiply
and add. It validates each module and verifies that reversing the changes restores the production bytes.

Drivers that advertise `shaderDenormPreserveFloat32` keep `DenormPreserve` and run the strict cases.
In the `operations` binary, reserve the `subnormal_` prefix for tests that require this capability.
On other drivers the summary lists four unsupported cases for adapter addition, masked picks, block maxima
and the SwiGLU up gradient. A successful exit means that all selected checks passed. Unsupported cases
are outside that count. The ordinary cases still compare exactly. Across the two gradient cases,
every BF16 gate is checked for both rounding modes. The affine embedding test remains hardware-only
because the software FMA can differ by one ULP. Software results establish neither GPU accuracy nor speed.

Use `--prepare NEW_DIRECTORY` to cross-compile without querying a local device. It prepares a diagnostic
without denormal preservation by default. To match a specific target, run
`vulkaninfo --json=0 -o profile.json` with its software ICD and pass `--profile profile.json` with
`--prepare`. Run the diagnostic from the prepared copy with a separate build directory.

```sh
CARGO_TARGET_DIR="$PWD/target" bash crates/rheon-backend-vulkan/tools/check.sh software
```

At startup the diagnostic checks the prepared mode against the actual adapter. If they differ, prepare
a new copy with the target's current profile.

## Measure the dense projection

After device checks, reserve an idle GPU. Build once and use a fresh output directory.

```sh
cargo build --locked --release --manifest-path bench/Cargo.toml --bin parts --bin engine
cargo run --locked --release -p rheon-bench -- run bench/vulkan-projection.toml --to "$RESULTS"
```

Compare the scalar control with itself, then with each opt-in pair schedule. One
resident BF16 matrix is reused for one-row decode and 16-row prefill. Wall time
includes recording, submission and host completion. Generation, upload and checking
kept samples against CPU bytes are outside the sample. This measures a warm projection
on GPU zero, independent of whole-model throughput. Keep the scalar default until
device comparisons establish a benefit.
