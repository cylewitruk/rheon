# rheon-quant-mlx

MLX's affine weight quantization as a rheon format: a matrix's packed values with a scale and a bias per group, read from a
checkpoint's files, held against its tensors, and computed on the host as the reference that devices are checked against. Use it
to run checkpoints that MLX quantized, or to quantize weights in that format.

## Where it fits

`Affine` is a `QuantFormat` of `rheon-core`: the `Q` of the op families' `Linear<Q>` and the format a checkpoint's tensors are
read in. It reads a config's quantization block, and a builder makes it from a folder's files (`FromFiles`). Each backend reads it
behind its `quant-mlx` feature, as does the facade (`rheon::quant_mlx`); `rheon-experts-ssd` writes its paletted copies. It
depends on `rheon-core` alone, besides `half` and `serde`. [Crates](../../docs/design/crates.md#layer-families) says how formats
meet the families; [the crate's documentation](src/lib.rs) has the layout.

## How it is used

A model's tensors read as affine (`rheon-arch-glm5/tests/builder.rs`, with the facade's `backend-cpu` and `quant-mlx` features):

```rust,ignore
use rheon::{Engine, builder::store::EqualSlots, cluster::{Host, gib}, cpu::Cpu, family::Tensors, quant_mlx::Affine, safetensors::Checkpoint, settings::Layers};
use rheon_arch_glm5::family::{Glm5, REFERENCE};

let tensors = Checkpoint::read(&dir)?;
let cores = Host::local("desk").device("cores").driven_by(Cpu).host_memory();
let mut ready = Engine::for_model::<Glm5>()
    .with_tensors(Tensors::new(&dir, tensors).stored_as::<Affine>())
    .on(&cores)
    .with_settings(Layers::new().toml(REFERENCE).settings()?)
    .with_experts(|experts| experts.cached_in(EqualSlots::with_room(gib(1))))
    .build()?;
```

A config's block (`tests/config.rs`), and quantizing and reading back (`tests/quantize.rs`):

```rust,ignore
use rheon_quant_mlx::{Affine, AffineParams, AffineWeight};

let format: Affine = serde_json::from_str(r#"{"bits": 4, "group_size": 64, "a.b": {"bits": 8, "group_size": 32}, "c": false}"#)?;

let params = AffineParams::new(4, 64)?;
let q = params.quantize(&values, cols)?;
let read = AffineWeight::new(&weight, &scales, &biases, params)?.dequantize();
```

## State

- **Built:** 1, 2, 3, 4, 5, 6 and 8 bits in groups of 32, 64 or 128, each row one stream of bits; per-matrix entries and matrices
  left unquantized; stacks of experts; [paletted](../../docs/design/experts.md#palettes) scales and biases
  (`AffineLayout::Paletted`); a quantizer; products in both directions and embeddings on the host, with stored or rounded weights.
- **Tested** on the CPU: the layout, the codes MLX packed, and products against what MLX computes, on a GPU, for one row and many
  (`tests/fixtures`, 2 to 8 bits; 3 to 6 bits in groups of 64 for rounded weights); paletted products bitwise equal to
  the plain matrix's. The backends hold their products to these, Metal on Apple silicon and CUDA with the CPU in the device's place
  only. Its `testing` feature gives other crates' tests its fixtures (`testing::fixtures`).
- **Measured:** paletted copies, on GLM-5.3-Flash and Qwen4 ([experts' records](../../docs/benchmarks/experts/README.md)), and
  palettes decoded before products on Metal ([backends' records](../../docs/benchmarks/backends/README.md)).

## To know

- **Refused, by name:** widths and group sizes it doesn't read, modes other than `affine`, and an entry it can't read; the error
  names the setting or matrix.
- **Whether a matrix is quantized, its tensors say.** Without a config entry, a quantized matrix's bits and group size follow from
  its tensors' shapes and its columns, but for a paletted one's.
- **Layout, not arithmetic:** a paletted or escaped matrix gives the plain matrix's bytes in every product. A palette's index is
  at most 25 bits wide; a matrix with more distinct pairs than that indexes can't be paletted.
- `Rounded` weights are those MLX's GPU kernels use for products of several rows; which a product takes is the model's choice.
