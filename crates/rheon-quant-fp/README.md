# rheon-quant-fp

Weights in small floats with block scales as a rheon format: FP8 (E4M3) matrices with an E8M0 scale per block, FP4 (E2M1) experts
with an E8M0 scale per run of a row, the rounding of a product's input in blocks, and tables of rows stored that way. Use it to
run checkpoints stored like DeepSeek-V4.1's.

## Where it fits

`BlockFloat` is a `QuantFormat` of `rheon-core`: the `Q` of the op families' `Linear<Q>`, made from a config's
`quantization_config` (`FromFiles`). `ScaledRows` reads a table of such rows behind `rheon-core`'s `TableRows`, as DeepSeek-V4.1's
n-gram tables are. Each backend reads it behind its `quant-fp` feature, as does the facade (`rheon::quant_fp`), whose `deepseek4`
feature turns it on. It depends on `rheon-core` alone, besides `half` and `serde`. [The crate's documentation](src/lib.rs) has the
layouts and the order of a product's sums.

## How it is used

As `tests/checkpoint.rs` reads a matrix of a checkpoint in DeepSeek-V4.1's stored form:

```rust,ignore
use rheon_core::{HostMatrix as _, QuantFormat as _};
use rheon_quant_fp::{BlockFloat, BlockLayout};

let format: BlockFloat = serde_json::from_str(&file.metadata()["quantization_config"]).unwrap();
let matrix = format.matrix(&file, "layers.0.attn.wq_a", None).unwrap();
assert_eq!(matrix.layout(), BlockLayout::Fp8 { block: [32, 32], offset: 0, inputs: format.inputs });
let values = matrix.values().unwrap();
```

## State

- **Built:** FP8 matrices with scales per block of rows and columns, rows of one that start inside a block, FP4 experts,
  unquantized matrices beside them; inputs rounded to E4M3 in blocks before a product, as `dynamic` activations ask; tables of
  scaled rows.
- **Tested** on the CPU against DeepSeek-V4.1's public code (`tests/fixtures/generate.py`): decoded values, the model's three
  roundings in blocks and their packing here; products against the same fixture in the CPU's and Metal's tests (Metal on Apple
  silicon); CUDA's against the CPU, with the CPU in the device's place only. Tables of rows are tested where they are read
  (`rheon-experts-ssd`, `rheon-arch-deepseek4`). Its `testing` feature gives other crates' tests its fixtures (`testing::fixtures`).
- **Measured:** products of small floats on Metal, with DeepSeek-V4.1's family
  ([products on Metal](../rheon-arch-deepseek4/docs/products-on-metal.md)).
- **Open:** NVFP4 and other block formats are planned, not built ([crates](../../docs/design/crates.md#crate-layout)).

## To know

- **What it reads:** `quant_method` `fp8`, `fmt` `e4m3` if named, `scale_fmt` `ue8m0`, `activation_scheme` `dynamic`, a
  `weight_block_size`, and an optional `expert_dtype` of `fp4` or `fp8`. Anything else is refused, naming the setting.
- **A product adds as the reference does:** each run of products that share both scales, then times the input's scale and the
  weights'. A product that doesn't round its input is that of the decoded values.
- **Refused:** escaped matrices, which are the dense format's. On Metal, transposed and biased products, embeddings, rounded
  weights and inputs that aren't rounded are refused too.
