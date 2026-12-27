# rheon-backend-metal

rheon's fast path on Apple silicon: the op families as Metal kernels, MLX's vendored and rheon's own, run from shared memory. Use
it to run a model on a Mac's GPU, alone or as one of several hosts.

## Where it fits

It fills the backend slot of `Engine<…>` (the builder's `on`, for a device that `Metal` drives). It implements `rheon-core`'s backend traits and the op
families of [`rheon-layers`](../rheon-layers/README.md) for its own `Backend`; its queues are a Metal command queue each and a
worker from [`rheon-queue`](../rheon-queue/README.md). The facade re-exports it as `rheon::metal`, behind `rheon`'s
`backend-metal` feature. [Backends](../../docs/design/backends.md#metal-backend)
owns the subject: memory, queues, which kernel a product takes and Replay's rules. [The crate's documentation](src/lib.rs) has its
API.

## How it is used

In the builder, as `rheon-arch-glm5/tests/ready.rs` builds GLM-5 on it, with room for its store, and text as
`tests/text.rs` adds it on the CPU (the facade's `backend-metal` and `quant-mlx` features):

```rust,ignore
use rheon::{Engine, builder::store::EqualSlots, cluster::{Host, gib}, family::Tensors, metal::{Awake, Metal}, quant_mlx::Affine, safetensors::Checkpoint};
use rheon_arch_glm5::family::{Glm5, Options};

let tensors = Checkpoint::read(&dir)?;
let gpu = Host::local("desk")
    .device("gpu")
    .driven_by(Metal::new().with_keepalive(Awake::LAUNCH))
    .host_memory();
let mut ready = Engine::for_model::<Glm5>()
    .with_tensors(Tensors::new(&dir, tensors).stored_as::<Affine>())
    .on(&gpu)
    .with_options(Options::with_drafts)
    .with_experts(|experts| experts.cached_in(EqualSlots::with_room(gib(1))))
    .with_text()
    .build()?;
```

## State

- **Built:** every forward family of `rheon-layers` but experts written as steps (`ExpertSteps`), for `Dense` and, by feature,
  MLX's affine format and blocks of small floats; both arithmetic profiles, *Replay* (MLX's or the reference prototype's bytes, on
  the GPU class they were recorded on) and *Native*; routes that stay on the device; paletted matrices read in place, escaped ones
  read in place or decoded first.
- **Training** includes [backward families](../rheon-gpu-backward/README.md) for dense and MLX affine weights, LoRA
  and Adam. A chunked Llama update and resume run on Metal.
- **Exact:** `ExactLinear<Dense>`, `ExactGroupedLinear<Dense>`, `ExactFeedForward<Dense>`, `ExactMoe` and `ExactMoeRouted` for
  `Dense` and `Affine`, the residuals, and the attention and recurrent families for `Dense`. `ExactLinear<Affine>` isn't claimed: a rounded product's parts
  depend on the number of rows.
- **Tested** on Apple silicon hosts and on CI's hosted Macs: against MLX's outputs (`tests/fixtures`), against the CPU within its
  tolerance, against bytes recorded on one GPU class (`tests/fixtures/recorded`, checked only there). The families' crates run their made-up
  models on it (`tests/devices.rs` in each); it dev-depends on none. Real checkpoints run on it: GLM-5.3-Flash and Qwen4-35B-A3B on one host or two, and
  DeepSeek-V4.1-Flash-1017 by token ids on one ([status](../../docs/status.md#what-runs)).
- **Measured:** launches, products, palettes, escaped matrices and rows in place
  ([backends' records](../../docs/benchmarks/backends/README.md)); DeepSeek-V4.1's pieces with
  [its family](../rheon-arch-deepseek4/README.md#measured).
- **Open:** tiled products for prompt speed ([Qwen4's plan](https://github.com/cylewitruk/rheon/issues/314)); kernels
  compiled ahead of time and waits on the device ([roadmap](../../docs/roadmap.md#remaining-work-by-area)).

## To know

- **macOS only.** The crate compiles to nothing elsewhere. Kernels need macOS 15 and SIMD groups of 32; those that read matrices
  by address need tier-2 argument buffers. They are compiled at run time, when first used.
- **Features:** `quant-mlx` (`rheon-quant-mlx`'s `Affine`) and `quant-fp` (`rheon-quant-fp`'s `BlockFloat`). Without them it has
  `Dense` alone. `testing` gives its fixtures to other crates' tests.
- **Tests**, as the crate, are `#![cfg(target_os = "macos")]`; five, measurements and one that needs a checkpoint, are
  `#[ignore]`d. On CI a test that reaches Metal is tried again, as hosted GPUs fail launches under load (`.config/nextest.toml`).
  Under Metal's shader validation, two limits are known ([backends](../../docs/design/backends.md#kernels)).
- **Refused** when the command is recorded, never swapped for another kernel: arithmetic the backend can't do, and for blocks of
  small floats, transposed and biased products, embeddings, rounded weights and inputs that aren't rounded.
- **MLX's MIT notice** is part of every kernel source compiled, so it ships in binaries; MLX 0.32.4's headers are vendored
  unmodified and checksummed (`vendor/mlx`).
- **`Metal` tunes what it opens.** `with_keepalive` keeps the GPU's clock up while the host works, with launches of the length asked
  for, at a cost in power, until the engine ends (`Backend::keep_awake`, whose `Awake::finish` says why a launch failed);
  `with_escaped_decoded_from` and `with_freed_kept` trade memory and launches for speed; `with_gpu_times` writes every command buffer's
  GPU times to a file, for diagnostics.
