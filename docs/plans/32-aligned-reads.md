# Aligned expert reads, and what contiguous copies leave room for

Streamed experts are read in pieces as whole blocks, from the checkpoint or from copies laid out for such reads.

**Built, and measured on Apple silicon.** [Reads of whole blocks](../design/experts.md#expert-streaming), on there;
[sources](../design/experts.md#expert-streaming) composed one by one and [contiguous
copies](../design/experts.md#contiguous-copies), with `rheon migrate` and `rheon verify`; [recording and
replay](../design/experts.md#recording-and-replay). The records are [indexed](../benchmarks/experts/README.md): aligned reads,
contiguous copies, whole records, the replay against live runs.

What follows is open.

## Linux's direct reads

`Disks` can open each shard again with `O_DIRECT` on Linux, with the alignments `statx` reports, and falls back to a read as
asked where they are unknown, or refused at open or by a read. That is built and tested in CI on Linux, musl's build checked, and
off (`aligned::ON`): until it is on, reads there go through the system's cache.

- **Measured** on a Linux host with [plan 25](25-cuda.md)'s GPU, three arms timed apart: the bytes as asked, buffered; whole
  blocks, buffered; and whole blocks, direct. First the replay, then the engine, alternating, the same token ids, with the decode
  window and the ranges. The counters (`Reads`) show which path ran.
- **No setting.** They stay on only if they are faster in the engine there, and slower nowhere; otherwise they go. With them on,
  the design's statements that reads skip the cache only on macOS change ([experts](../design/experts.md#expert-stores),
  [crates](../design/crates.md)).

`bench`'s `reads` runs on macOS only, as the engine whose store it builds does. So the replay there needs a store built on CUDA
first.

## What a copy leaves room for

The manifest's version and codec are there so that later layouts need no new mechanism. None is planned yet:

- **Reads straight to the GPU,** such as GPUDirect Storage on CUDA: a record in one aligned range. Metal's loading queue was
  tried, and [dropped](../benchmarks/experts/metals-loading-queue.md) as scattered reads were slower.
- **Mapping records as GPU buffers** without a copy, at start-up or for models that fit. This needs records on page boundaries,
  which that path would qualify: 16 KiB covers Apple silicon's page.
- **Layouts shaped for the kernels,** such as tiles in the order a kernel reads them: a new format with kernels of its own.

## Smaller things left

- **A whole migrated GLM-5.3 folder decoding alone,** with the token ids of the original. A rank's migrated folder with its
  unmigrated peer [gave them](../benchmarks/experts/contiguous-copies.md#on-every-disk-and-on-both-ranks).
- **Where decoding starts on a serving rank,** exactly: the routing rank's mark, matched to the first decoded exchange that the
  serving rank answers. Today it is inferred.
- **Why a new copy reads so much faster** than the checkpoint's old shards on one external disk, also with aligned reads
  ([6.2 against 3.2 to 3.5 GB/s](../benchmarks/experts/aligned-reads.md#before-building)): its age, allocation or order.
- **Why whole records are [slower](../benchmarks/experts/whole-records.md).**
- **The tool with checksums on one thread,** timed to the disk of its [other three
  timings](../benchmarks/experts/contiguous-copies.md#on-every-disk-and-on-both-ranks).
