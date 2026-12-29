# rheon-backend-cpu

rheon's reference backend: every op family on the host's cores, in `bf16` or `f32`. Use it to run a model anywhere, to check a GPU
backend's forward and backward results, and to train adapters.

## Where it fits

It fills the backend slot of `Engine<…>` (the builder's `on`, for a device that `Cpu` drives). It implements `rheon-core`'s backend traits and the op
families of [`rheon-layers`](../rheon-layers/README.md) for its own `Backend`; memory it divides into blocks tracks its uses with
[`rheon-queue`](../rheon-queue/README.md)'s `access`. A model's bounds name the families it needs; this backend has all of them.
The facade re-exports it as `rheon::cpu`, behind `rheon`'s `backend-cpu` feature.
[Backends](../../docs/design/backends.md#cpu-backend) owns the subject. [The crate's documentation](src/lib.rs) has its API.

## How it is used

In the builder, as `rheon/tests/ranks.rs` builds the made-up routed model (the facade's `backend-cpu` and `testing` features), with
room for every expert:

```rust,ignore
use rheon::{Dense, Engine, builder::store::EqualSlots, cluster::Host, cpu::Cpu, family::Tensors, safetensors::Checkpoint, testing::MadeUpRouted};

let tensors = Checkpoint::read(&dir)?;
let cores = Host::local("desk").device(Cpu).host_memory();
let mut ready = Engine::for_model::<MadeUpRouted>()
    .with_tensors(Tensors::new(&dir, tensors).stored_as::<Dense>())
    .on(&cores)
    .with_experts(|experts| experts.cached_in(EqualSlots::with_slots(12)))
    .build()?;
```

Or by its families directly, as `tests/layers.rs` and `rheon-testing`'s `device` module call them:

```rust,ignore
use rheon_backend_cpu::Backend;
use rheon_core::{
    Backend as _, Completion as _, DType, Dense, DenseMatrix, Queue as _, TensorDesc, TensorView, WeightArithmetic,
};
use rheon_layers::base::Linear;

let bytes = |values: &[f32]| -> Vec<u8> { values.iter().flat_map(|v| v.to_le_bytes()).collect() };
let backend = Backend::new();
let weights = bytes(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
let view = TensorView::new(TensorDesc::new(DType::F32, [3, 2]), &weights)?;
let matrix = Linear::<Dense>::matrix(&backend, &DenseMatrix::new(view)?.into())?;
let x = backend.upload(&TensorView::new(TensorDesc::new(DType::F32, [1, 2]), &bytes(&[1.0, -1.0]))?)?;
let mut out = backend.alloc(&TensorDesc::new(DType::F32, [1, 3]))?;
let queue = backend.new_queue()?;
let mut batch = queue.batch();
Linear::<Dense>::matmul(&backend, &mut batch, DType::F32, WeightArithmetic::Stored, &matrix, &x, &mut out)?;
queue.commit(batch).wait_host()?;
```

## State

- **Built:** every forward family of `rheon-layers`, for `Dense` and, by feature, MLX's affine format and blocks of small floats;
  both arithmetic profiles, *Replay* and *Native*; experts written as steps (`ExpertSteps`, run `ByParts`), which Metal lacks; and
  the backward families (`LinearGrad`, `AttendBack`, `FeedForwardBack`, `ResidualBack`, `AdamStep` and the rest) that training
  uses.
- **Tested** on the CPU, locally and on CI: against the model authors' public code through fixtures, and as the reference that
  Metal's and CUDA's tests compare with (`rheon-testing`'s `ops`); it keeps `rheon-testing`'s contract of buffers, queues and
  completions, but for an overwrite of its own: a batch holds the memory its commands use, between its waits. Its `testing` feature gives other crates'
  tests its fixtures (`testing::fixtures`). Every made-up model runs whole on it. On a cut of DeepSeek-V4.1's real checkpoint its
  logits are the authors' without error where their `f32` sums are taken in rheon's order and it follows their picks (its own
  differ at exact ties), against their code with its kernels replaced by torch functions
  ([the record](../rheon-arch-deepseek4/docs/a-cut-of-the-checkpoint.md)).
- **Measured:** products and a layer of routed experts when [computing eight outputs at a time](../../docs/benchmarks/backends/cpu-outputs-together.md);
  gradients and updates ([training records](../../docs/benchmarks/training/README.md)); against the authors' code in
  each family's records ([benchmarks](../../docs/benchmarks/README.md)).
- **Open:** whether *Portable*, the CPU's bytes on every tested GPU, becomes a profile
  ([the arithmetic contract](https://github.com/cylewitruk/rheon/issues/274)).

## To know

- **Features:** `quant-mlx` (`rheon-quant-mlx`'s `Affine`) and `quant-fp` (`rheon-quant-fp`'s `BlockFloat`). Without them it has
  `Dense` alone.
- **A GPU matches it within per-op tolerances.** It fixes where a product rounds, but doesn't copy a GPU's order of sums or its
  `exp`, which aren't portable; equal bytes are claimed only on paths whose tests show them
  ([numbers](../../docs/design/numbers.md#promises)).
- **The number of cores doesn't affect results.** Large products are divided into tiles of outputs, which a pool of threads computes.
  Attention and hyper-connections are divided by rows. One thread computes each output or row.
- **Refused** when the command is encoded: `Rounded` weights, but for affine matrices with `bf16` scales and `bf16` rows.
- Rows may start at any byte (`row_align` is 1). A matrix with a palette gets its scales and biases decoded when it is
  loaded, and an escaped matrix gets all its values decoded. Experts' other matrices are read where they are stored.
