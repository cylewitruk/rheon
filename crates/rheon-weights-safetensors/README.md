# rheon-weights-safetensors

Safetensors files and checkpoints for rheon: read into memory, memory-mapped, or only their headers; and written, whole or not at
all. Use it to give a model its weights from a folder of `*.safetensors` shards, or to write such files.

## Where it fits

`Safetensors` (one file) and `Checkpoint` (a folder's shards, by its `model.safetensors.index.json` or every `*.safetensors` file)
implement core's `TensorSource` and `Listed`, which models, formats and expert readers take. `Places` reads only the headers, for
readers that read the files themselves, as `rheon-experts-ssd`'s `Disks` and `DiskRows` do. The writers (`write`, `save`,
`save_new`, `replace`, `Streaming`) and `Staging`, a folder published by one rename that replaces nothing, serve fixtures,
migrations and contiguous copies.

It depends only on `rheon-core`; the facade re-exports it as `rheon::safetensors`, and the builder, the program, the families'
tests and `rheon-experts-ssd` use it. A source of one's own implements core's `TensorSource` instead, as
[`examples/foreign-expert`](../../examples/foreign-expert/tests/runs.rs)' `Weights` does. Where its weights go is decided by
[Composition](../../docs/design/composition.md#builder); expert records by [Experts](../../docs/design/experts.md).

## How it is used

From [`tests/files.rs`](tests/files.rs):

```rust,ignore
use rheon_weights_safetensors::{Checkpoint, Safetensors};

let file = Safetensors::read(&path)?;
let tensor = file.get("x");
// SAFETY: nothing changes the shards while the mapping lives.
let checkpoint = unsafe { Checkpoint::map(dir) }?;
```

The rest is in [the crate's documentation](src/lib.rs).

## State

Built, and tested on the host alone (no backend), in `tests/files.rs` and unit tests: reading and mapping agree; malformed
headers, repeated keys, gaps, overlaps and indexes that reach outside their folder are refused; written files read back, aligned.
The program maps real checkpoints through it. Nothing is measured of it alone.

## To know

- **Mapping is `unsafe`:** the caller promises the files don't change while mapped. Reading copies them and is safe.
- **Types rheon has no `DType` for** (FP8, FP4, E8M0 scales, `I64`) are kept as their bytes (`raw`), with the format's type name.
- **A file is checked once, when opened:** its header, and that its tensors cover the data without gaps or overlaps. A checkpoint
  refuses a tensor in two shards or not in the shard its index names.
- **Publishing a folder needs a rename that never replaces,** which macOS and Linux have; elsewhere `rename_new` refuses.
- It uses `unsafe` for mapping and for those renames' system calls.
