# rheon-experts-ssd

Reads experts' records straight from a checkpoint's files on disk, past the system's file cache, from one copy or several; writes
and verifies contiguous copies of them; and reads rows of tables stored in shards. Use it when a model's experts don't all fit in
memory, or to make reading them faster.

## Where it fits

- **`Disks`** is a `Reader` (`rheon-experts`' trait) over the sources added to it: folders of safetensors files (`Safetensors`:
  the checkpoint, a plain mirror, a rank's folder) and contiguous copies (`Contiguous`), each checked against the catalog. The
  builder's caches read from it unless told otherwise, their sources named by `Disks::of`. To read otherwise, implement `Reader`
  (and the builder's `MakeReader`): [`choices.rs`](../rheon/tests/choices.rs)' `InMemory` puts a `Hosted` tier in front of
  `Disks`.
- **`contiguous`** writes a copy (`write`, `write_with`), checks it from its headers (`check`) and reads it all against its source
  (`verify`, `verify_model`); `rheon migrate` and `rheon verify` reach them through the facade. Copies may be paletted or escaped.
- **`DiskRows`** is core's `TableRows` read from disk: Qwen4's n-gram tables.

It depends on `rheon-core`, `rheon-experts` and `rheon-weights-safetensors` (for `Places`, the shards' headers alone). The facade
re-exports it as `rheon::experts_ssd`. [Experts](../../docs/design/experts.md#expert-streaming) and its [contiguous
copies](../../docs/design/experts.md#contiguous-copies) own the subject.

## How it is used

From [`tests/disks.rs`](tests/disks.rs): a checkpoint and a mirror of it on another disk, read by whichever is less busy.

```rust,ignore
use std::sync::Arc;

use rheon_backend_cpu::Backend;
use rheon_experts::OnDemand;
use rheon_experts_ssd::{Disks, Safetensors};

let model = Safetensors::open(dir)?;
let mirror = Safetensors::open(copy)?.of(&model)?;
let disks = Disks::new(Arc::clone(&catalog)).with(model)?.with(mirror)?;
let store = OnDemand::new(Arc::new(Backend::new()), 2, disks)?
    .with_pieces(piece)
    .with_workers(threads)?;
```

`Source::open(dir)` opens a folder as a contiguous copy if it holds a manifest, else as safetensors files. The rest is in
[the crate's documentation](src/lib.rs).

## State

Built: reads past the cache, whole-block reads, several sources, a failed read retried on each other source, contiguous,
paletted and escaped copies, verification, table rows. Tested on the CPU backend on macOS, and on Linux in CI with direct reads. Measured on Apple silicon hosts:

| Record | What |
| ---- | ---- |
| [Aligned reads](../../docs/benchmarks/experts/aligned-reads.md) | Whole-block reads: 24% off what requests wait, 15% more tokens a second on two hosts |
| [Contiguous copies](../../docs/benchmarks/experts/contiguous-copies.md), [Qwen4's](../../docs/benchmarks/experts/copies-qwen4.md) | Writing times; decode and prompt from a copy against the checkpoint |
| [Whole records](../../docs/benchmarks/experts/whole-records.md) | One read a record against one a part: slower, so off |
| [A second disk](../../docs/benchmarks/experts/reading.md#a-second-disk) | A mirror on a serving host's second disk |
| [Paletted](../../docs/benchmarks/experts/paletted-two-hosts.md) and [escaped](../../docs/benchmarks/experts/escaped-experts.md) copies | Room, decode and prompt against plain copies |
| [Table rows](../rheon-arch-qwen4/docs/reading-table-rows.md) | Qwen4's n-gram rows read from shards |

Open: Linux's direct reads are built and tested, and off until
[a Linux host measures them](https://github.com/cylewitruk/rheon/issues/127);
[identity](https://github.com/cylewitruk/rheon/issues/123), to show a source standing in for a failed read holds the same
bytes.

## To know

- **Unix only:** the crate is empty elsewhere. Reads skip the file cache on macOS only (`F_NOCACHE`); whole-block reads are on
  only on Apple silicon, and a shard that refuses them is read as asked from then on. `Disks::reads` counts reads by how they were
  made.
- **It uses `unsafe`,** for the system calls and the aligned buffers of whole-block reads.
- **Copies are refused, not trusted:** an unknown manifest version, codec or encoding, a shard that differs from its manifest, or
  sources whose origins contradict (`of`). Opening reads headers only; only `verify` reads every byte, and without checksums the
  same change to source and copy isn't seen.
- **A failed read is read again** from each other source holding the expert, the least busy first; an error of the request
  itself isn't. `Reads::failed` counts each source's failures.
- `whole_records` is off unless set: it was measured slower.
