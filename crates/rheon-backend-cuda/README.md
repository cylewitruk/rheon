# rheon-backend-cuda

**Awaiting NVIDIA device qualification.** CPU stand-ins check device test fixtures.
Host simulations also execute selected CUDA source bodies with simulated lane exchanges.

It is rheon's backend for a GPU with memory of its own, there to show which backend contracts hold off shared memory, and then to
be a second place to measure speed. Use it to build for NVIDIA GPUs; don't rely on its answers until its tests have passed on one.

## Where it fits

It fills the backend slot of `Engine<…>` (the builder's `on`, for a device that `Cuda` drives). It implements `rheon-core`'s backend traits and the op
families of [`rheon-layers`](../rheon-layers/README.md) for its own `Backend`, binds the driver through `cudarc`, and shares what
a GPU queue does with Metal through [`rheon-queue`](../rheon-queue/README.md). The facade re-exports it as `rheon::cuda`, behind
`rheon`'s `backend-cuda` feature. [Backends](../../docs/design/backends.md#cuda-backend) owns the subject.
[The crate's documentation](src/lib.rs) has its API.

## How it is used

In the builder, as `rheon-arch-glm5/tests/backends.rs` builds GLM-5 on it (compiled there, never run), with the facade's
`backend-cuda` and `quant-mlx` features and room for its store:

```rust,ignore
use rheon::{Engine, builder::store::EqualSlots, cluster::{Host, gib}, cuda::Cuda, family::Tensors, quant_mlx::Affine, safetensors::Checkpoint};
use rheon_arch_glm5::family::{Glm5, Options};

let tensors = Checkpoint::read(&dir)?;
let gpu = Host::local("desk").device(Cuda::ordinal(0)).own_memory();
let mut ready = Engine::for_model::<Glm5>()
    .with_tensors(Tensors::new(&dir, tensors).stored_as::<Affine>())
    .on(&gpu)
    .with_options(Options::with_drafts)
    .with_experts(|experts| experts.cached_in(EqualSlots::with_room(gib(1))))
    .build()?;
```

On a host with several GPUs, `Cuda::uuid(uuid)` chooses one by the UUID that `nvidia-smi -L` prints, also for a Multi-Instance GPU (MIG)
instance. CUDA's numbers can change when a GPU is added.

## State

- **Forward paths** for GLM-5, Llama, Qwen3.5, Qwen4 and DeepSeek-V4.1. Dense weights,
  MLX affine and small floats depend on the selected features. The recurrent and once-rounded
  latent paths take Native. Index scores support both profiles and both head orders.
  Picked reads support wide and block weights, including the configured replay profile's
  BF16 numerator and unrounded denominator. Picked attention still checks picks on the host.
- **Resident routing** supports softmax with score weighting and listed dense or affine
  SwiGLU experts, including palettes. One four-byte invalid-pick flag is checked at batch
  completion. Failed batches have unspecified outputs. Partial lists use the existing host
  path in the builder. Early routing and pinned in-place combines are absent.
- **Training** includes [backward families](../rheon-gpu-backward/README.md) for dense and MLX affine weights, LoRA
  and Adam. Host checks exercise the gradient kernels on small inputs. Gradient and Llama update tests await hardware.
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
stack and spills. Check the actual device target before profiling. For example, this compiler
reported spills for `pick_best` on `sm_120`. Compiler reports cannot establish runtime cost.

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
The kernels request round-to-nearest square root explicitly because Clang can lower `sqrtf` to an approximate instruction.
The script supplies an empty cuRAND header for Clang's wrapper because these kernels use no cuRAND functions.

Where NVRTC is installed, compile with the backend's own compiler options without opening a GPU:

```bash
cargo run --locked -p rheon-backend-cuda --example ptx -- compute_89 > nvrtc.ptx
```

Clang and NVRTC can emit different instructions. Neither build alone verifies the arithmetic.
The backend compiles for the actual device on startup.

## Warp experts

With `quant-mlx`, select [`WarpExperts<GROUPED, FUSE>`](src/warp.rs) in the expert set's runner
slot for BF16 SwiGLU with three `Fused` 4-bit affine products. Both widths must be multiples of 256.
Each matrix may use arrays or a palette of BF16 pairs. The [arithmetic](../../docs/design/backends.md#cuda-expert-experiments)
is fixed across all four combinations. `Own` remains the default.

| Benchmark arm | Picks per weight load | Compute launches per nonempty call |
| ---- | ---- | ---- |
| `serial` | One | Three per active expert plus activation, excluding one copy per pick and any palette decoding |
| `warp` | One | Four |
| `grouped` | Up to four from one expert | Four |
| `fused` | One | Three |
| `grouped-fused` | Up to four from one expert | Three |

After the offline setup above, from the workspace root, check the CUDA source on a little-endian
host with a C++20 compiler and compare two PTX builds. Omit the target to skip PTX.

```bash
bash crates/rheon-backend-cuda/tools/check-warp.sh sm_89
```

The expert harness executes the kernel bodies serially with simulated lane exchanges and host
addresses. It checks per-pick bytes against the scalar fused order, including a 4096 × 2048
decode, partial groups and mixed palettes. Only device tests exercise kernel loading, queue bindings,
warp synchronization and GPU arithmetic.

## Compare projections, reductions and latent attention

Select one candidate on the driver, here packed projections with 32 MiB of temporary F32
scratch per call:

```rust,ignore
Cuda::ordinal(0)
    .with_candidate(Candidate::Projections)
    .with_packed_scratch(32 << 20)
```

The Linux CLI, which needs CUDA support, reads the same from its settings:

```toml
[cuda]
candidate = "projections"
packed_scratch_bytes = 33554432
```

The equivalent command-line overrides are `--set cuda.candidate=projections` and
`--set cuda.packed_scratch_bytes=33554432`. Use the lowercase table names, one at a time,
or `control` for the default.
The scratch limit only applies to packed operations with `quant-mlx`.
The expert runner is selected separately by the expert set or the benchmark arm.

`backend.clone().with_candidate(Candidate::Paired)` selects one experiment on the clone.
The original and clone share the device, kernel cache and allocation policy.
[Design and arithmetic](../../docs/design/backends.md#cuda-projection-reduction-and-attention-experiments)
describe the contracts. The control remains the default.

| Candidate | Work | Check |
| ---- | ---- | ---- |
| `Projections` | BF16 `Fused` 4-bit forward products with BF16 pairs, inputs in 256s and outputs in 8s, plus grouped dense maps in both directions | Scalar fused bytes for eligible matrices, CPU bytes for the rest |
| `Rows` | Dense forward products with shared weights across four rows, with or without bias | CPU and isolated row bytes |
| `Attention` | One warp per ordinary query head, F64 softmax sum in order | Control bytes and CPU tolerance |
| `Reductions` | Warp RMS and layer norms, greedy tokens | Numerical bounds for norms, exact tokens |
| `Index` | Parallel heads, ordered addition | CPU bytes in both profiles |
| `Stream` and `Paired` | Native latent reads, one or two heads per warp | Numerical bounds against CPU, identical bytes between schedules |

Packed preparation uses nine F32 terms per eight input elements, or 4.5 bytes of scratch
per element across all rows and groups. A 4096 × 8192 input needs 144 MiB per product.
Use `backend.with_packed_scratch(bytes)` to bound F32 preparation and intermediate buffers
per packed projection or warp expert call. One row and, for experts, one pick must fit.
Successive windows reuse the buffers on the same stream. This excludes outputs, tables,
concurrent calls and cached allocations. Set `keep_freed` and `keep_staging` separately.
Products of the same input prepare it independently. Measure peak memory alongside time.

`check-warp.sh` also runs a C++20 harness with a host thread per lane. It checks packed
and dense layouts, rounding, greedy ties and NaNs, masked keys, and a materialized
double-precision softmax reference. It simulates source code. PTX builds check code generation.

For each comparison the [device fixtures](src/candidates.rs) disable the intended entry
point once before timing. Only the candidate must fail to record. Control norms must match
the CPU exactly. For reordered norms and both attention arms (device `exp`), absolute error
divided by `1 + abs(reference)` must be at most 0.00005 for F32 and 0.008 for BF16.
These fixture bounds do not qualify a model or cross-device placement.
After the device suite passes, build and run this diagnostic pilot separately on an idle GPU.

```bash
cargo nextest run --locked --release -p rheon-backend-cuda --features quant-mlx --lib \
    --run-ignored only -E 'test(candidates::time_candidates)' --success-output immediate
```

The pilot checks both arms, alternates five warm pairs per case, and prints raw nanoseconds
from recording through host completion. It includes scratch, metadata, pick checks and any
decoding. It excludes fixture upload and result verification. Both arms share a 256 MiB
reuse budget. Separate one and sixteen rows. Confirm entry points with a device trace and
record the revision, device, driver, clocks, memory and timing spread before drawing conclusions.
These synthetic cases measure individual operations only.

To exercise the Qwen4 and DeepSeek-V4.1 fixtures with CPU stand-ins, run

```bash
cargo nextest run --locked -p rheon-arch-qwen4 -p rheon-arch-deepseek4 --test suite --run-ignored only -E 'test(/^devices::reference::/)'
```

## Run on one CUDA device

Use a driver exposing CUDA 12.8 or later, and NVRTC supporting the device. From the workspace root:

```bash
bash crates/rheon-backend-cuda/tools/device-tests.sh
```

Use `list` to inventory the same selection without a device. The script runs the backend and five families' ignored CUDA
tests serially and reports the revision, toolchain, device, driver API and NVRTC versions. Run separately from benchmarks.
The [resident MoE training cases](../rheon-arch-llama/tests/train/resident_moe.rs) cover a routed update, fixed picks and
affine experts. Host checks and PTX compilation pass. Qualification on a physical CUDA device is pending.

With two devices, also run:

```bash
cargo nextest run -p rheon-backend-cuda --all-features --run-ignored only -E 'test(memory_of_another_device_is_refused)'
```

A [dense checkpoint capture](../rheon-arch-llama/README.md#capture-logits) takes separate inputs.
[CUDA qualification](https://github.com/cylewitruk/rheon/issues/170) tracks the remaining evidence.

### Capture qualification evidence

On Linux with Python 3.10 or later, nextest, CUDA and Compute Sanitizer, choose the index reported by
`nvidia-smi` or its full GPU UUID. Omit `--device` for a single visible GPU. An explicit
choice replaces `CUDA_VISIBLE_DEVICES` for child processes only. Give each run a new directory.

```bash
runner=crates/rheon-backend-cuda/tools/qualify.py
python3 "$runner" check --device 0 --out target/cuda-check
python3 "$runner" sanitize --device 0 --out target/cuda-sanitize
```

`run.log` records the revision, commands, device, toolchain and output. Inventory columns are
index, UUID, name, compute capability, driver, total and free MiB, SM and memory clocks in MHz.
`check` runs the one-device suite above, including numerical and memory contracts. Its
`memory.csv` samples device-wide use every 250 ms and can miss short peaks. `sanitize` runs
memcheck, racecheck, synccheck and initcheck on eight positive fixtures covering candidates,
experts, fused routes, block attention, recurrence, Qwen4 and DeepSeek-V4.1. Each runs in a
fresh process. The monitor writes diagnostics to `monitor.log`.

After checking the results, on an idle device run each timing phase separately. `ops` runs
the diagnostic pairs above. `pilot` and `bench` build and run the expert comparisons below,
with two and ten blocks respectively. Inspect the self-pair and pilot before the full sweep.

```bash
python3 "$runner" ops --device 0 --out target/cuda-ops
python3 "$runner" pilot --device 0 --out target/cuda-pilot
python3 "$runner" bench --device 0 --out target/cuda-comparison
```

### Compare resident experts

After device tests pass, build once from the workspace root. Use a quiet GPU and fresh output
directories. Pilot with fewer blocks before the full [sweep](../../bench/cuda-experts.toml).

```bash
cargo build --locked --release --manifest-path bench/Cargo.toml --target-dir bench/target --bin engine --bin experts
cargo build --locked --release --target-dir target -p rheon-bench
target/release/rheon-bench run bench/cuda-experts.toml --set run.blocks=2 --to target/cuda-pilot
target/release/rheon-bench run bench/cuda-experts.toml --to target/cuda-comparison
```

The paired runs measure the whole routed block with resident, plain 4-bit weights, including
route readback, submission, task upload, combination and completion. Each arm uses the same
1 GiB reuse budget. Separate 1, 2, 8 and 32 rows. Check the reported runner, product and loads,
record the device, driver, clocks and revision, and compare the self-pair with the candidate pairs.
The independent checker tests accuracy for each arm. The serial sum order differs, so only the
four warp variants owe identical bytes to each other. This sweep does not measure cache misses,
paletted throughput or whole-model speed.

## To know

- **Features:** `quant-mlx` (`rheon-quant-mlx`'s `Affine`) and `quant-fp` (`rheon-quant-fp`'s `BlockFloat`). Without them it has
  `Dense` alone.
- **Loaded at run time.** The driver is loaded dynamically, so no toolkit is needed to build. `Backend::new` (or `on(gpu)`)
  fails without a driver or device, and compiles every kernel at once with NVRTC: no fast math, no flushing to zero, no
  contraction.
- **Memory is the device's.** The host reads and writes it only by copies, and uploads are synchronous. `keep_ready` does nothing;
  `traffic` counts copies and host transfers. The default products decode paletted and escaped matrices first.
- **Experts** that miss on the device come from a cache of records in host memory (`rheon_experts::Hosted`) behind the store's
  reader; tests put it there, and the builder has no reader that does.
