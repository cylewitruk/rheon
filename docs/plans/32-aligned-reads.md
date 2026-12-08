# Aligned expert reads, and contiguous copies

Streamed experts are read in pieces from the checkpoint's shards, straight into slots ([plan 6](06-loading-experts.md#reading)). This
plan reads every piece as whole blocks, and adds an opt-in copy of a checkpoint's experts that is laid out for such reads. Neither
changes a byte that a slot holds. On Linux it is how [plan 25](25-cuda.md)'s reads from disk get past the system's cache.

## Why: measured

**What was measured.** A replay of decode on the serving rank of the two-host GLM-5.3-Flash engine, 4 bits (the public MLX
conversion: 43 shards whose headers hash to sha256 `6a121bcd…`), on an Apple silicon host with an internal NVMe disk and an external
one in a PCIe enclosure. The recording is of the reference workload (a 283-token prompt, 128 tokens, guesses on), from a profiling
build based on PR #29's branch (`0338b78`, binary sha256 `017ea2f8…`) with buffered trace events.

**What the replay does.** It holds the expert loads of decode as the store queued them (1,342 needed and 5,091 guessed, over 14.5 s),
at their recorded times. For each request it reconstructs the loads that request waited for, as the latest queued load of each
expert it found unloaded: those it issued, and guesses it pulled forward. It runs the store's rules: 12 threads, 512 KiB pieces, needed loads first, each piece from the less busy copy, past the file
cache.

**What the replay leaves out.** Arrival times are fixed, so a faster read doesn't bring the next request sooner. There are no slot
leases, no evictions and no abandoned guesses. The recording's 3,351 experts map onto 600 sampled ones. The program stays outside this
repository (step 1's replay replaces it, below); the source that ran the first table's round hashes to sha256 `f1e118a2…`, the second's and
the single-disk figures' to `b94177e2…`.

**How to read the numbers.** Of 3,180 decode requests, 1,370 waited for a load; the latencies are theirs, from the request to its last
expert usable. Each number is the median of three runs, with the range in parentheses, the file cache purged before each.

| Comparison (same round) | Request p50 ms | Request p90 ms |
| ---- | ---- | ---- |
| The checkpoint's shards, today | 3.13 (3.12–3.25) | 6.28 (5.95–6.51) |
| The same shards, each piece read as its enclosing 4 KiB-aligned range, then copied into place | 2.41 (2.39–2.43) | 4.97 (4.34–5.08) |

| Comparison (same round) | Request p50 ms | Request p90 ms |
| ---- | ---- | ---- |
| The checkpoint's shards, today | 3.15 (3.13–3.18) | 5.93 (5.91–5.93) |
| A new copy, each expert's tensors together, unaligned | 2.31 (2.28–2.37) | 4.35 (4.24–4.61) |
| The same new copy, each expert at a 16 KiB boundary | 1.72 (1.59–1.74) | 3.17 (2.95–3.50) |

On one disk at a time (300 experts all needed, read in the order the new copies were written, 512 KiB pieces), from the shards to
the aligned new copy: internal 6.03 (5.93–6.05) → 6.50 (6.46–6.52) GB/s, external 3.21 (3.12–3.23) → 6.23 (6.21–6.29) GB/s.

- **Alignment pays on the same files.** Over-reading to 4 KiB took 23% off the median and 21% off p90.
- **Alignment pays on new files too.** Between the two new copies, written the same way and differing in alignment, it took 25% off
  the median and 27% off p90.
- **New copies carry more than layout.** The new copies are also freshly written, each in a file of its own; in the single-disk runs
  they were read in their write order. The shards are none of that. On the external disk the shards read at 3.2 to 3.5 GB/s even
  with aligned reads, against 6.2 for the new copy. That gap is real; its cause (age, allocation, order) is not measured. Step 6
  compares two new copies, so it [measures the layout](#measured-a-contiguous-copy) apart from it, not the gap itself.
- **Fewer reads gave no consistent gain.** On the new copies, merging an expert's small scale and bias tensors, or reading the whole
  expert in 512 KiB pieces (27 reads instead of 30), was within or behind the spread. On the shards only 12% of pairs can merge (29.7
  reads instead of 30), with no difference.
- **Larger pieces were mixed.** On the shards, 1 MiB pieces were slightly faster (3.10 / 5.38 ms). On new copies, 1 to 4 MiB pieces
  were slower; 4 MiB, tried on new copies only, was slowest.
- **Per-disk tuning didn't clearly win.** Six threads a disk with 512 KiB and 1 MiB pieces tied today at the median and was faster at
  p90 (5.61 ms) on the shards, and slower on the aligned copy. Every other arrangement was slower. So were 24 threads.

These are reads alone, under fixed arrivals. What they are worth in tokens a second is what steps 3 and 6 measure.

## Aligned reads

`Disks` decides how to read each piece for each open shard:

- **The alignments.** Two per shard: one for memory, one for file offsets and lengths.
  - On Linux, those `statx` reports for direct reads, only where its mask says they were filled. The read-specific offset alignment
    is used where the kernel reports one that isn't zero; otherwise the general one.
  - On macOS, 4 KiB for both: `F_NOCACHE` needs none, and 4 KiB was faster than 16 KiB on the shards.
  - Where the effective alignments are unknown or zero: no direct reads on that shard.
- **Straight into the slot.** Used when, at the moment of the read, the destination address that `write_with` hands over is a
  multiple of the memory alignment, and the file offset and length are multiples of the offset alignment. Nothing else counts: Metal
  lends shared memory, CUDA lends pinned staging, the default writer lends a `Vec`, and none of them promises an alignment.
- **Through a buffer.** Otherwise:
  - the enclosing blocks are read into a buffer the reading thread owns, and the piece's bytes are copied into place;
  - the buffer is aligned and freed when it grows and when the thread ends;
  - whole parts are read in bounded windows.
- **The descriptors.** Each shard keeps the buffered descriptor whose header was checked. On Linux it also opens a direct one
  (`O_DIRECT`) on the same file, checked to be the same file, once Linux's aligned reads are on (step 3); until then `Disks` opens
  none there.
- **When direct reads are refused,** at open or by a read (`EINVAL`), that shard reads buffered, the exact range straight into the
  slot, as today.
- **Short and failed reads.**
  - An enclosing read succeeds once what it returned covers the piece, even if the file ended inside the last block.
  - It retries an interrupted read, and fails at an end of file that comes before the piece is covered.
  - It never issues an unaligned remainder on a direct descriptor. If a direct read returns short, before the piece is covered and not
    at the file's end, the rest of the piece is read through the buffered descriptor.
  - A genuine error fails the load, after all its other writers have finished, as now.
- **Never past the piece.** A read writes only its piece's place in the slot; rounded bytes stay in the buffer.
- **Counted.** Reads straight in, through the buffer and buffered; bytes asked for and bytes read.
- **No setting.** Aligned reads stay on a platform only if step 3 measures them faster in the engine there, and slower nowhere. Then
  they are always on there. Otherwise they go. Apple silicon is measured first; Linux's direct reads are qualified on a Linux host
  with [plan 25](25-cuda.md)'s GPU before they are on there.

## Contiguous copies

An opt-in tool writes a copy of a checkpoint's experts with each expert's record as one range:

- **Still safetensors.** Any safetensors reader can load it.
  - Tensor names, types, shapes and bytes are the catalog's. For a checkpoint whose experts are slices of stacked tensors, the copy's
    names are the catalog's own per-expert names, so a copy needs no stacks.
  - Padding tensors, below, are visible to ordinary readers.
- **Laid out as a slot.**
  - Each record starts on a 16 KiB boundary: this trial's choice, covering Apple silicon's page as well as 4 KiB blocks. Later paths
    (below) qualify their own.
  - Its tensors are at their places in the record layout: the catalog's tensors zipped with the record layout's parts, each at the
    record's start plus its part's offset.
  - The JSON header is padded with spaces so that 8 bytes plus the header end on a boundary.
  - The format allows no gaps. Any gap, inside a record (parts align to 16 bytes) or between records, is a `U8` padding tensor, named
    under a reserved prefix and checked against every real name and `__metadata__`. GLM-5.3's expert tensors are whole multiples of
    16 KiB and need none.
  - The header limit is checked after padding, and shards end at record boundaries.
  - An index file (`model.safetensors.index.json`) names each tensor's shard, for readers of several shards.
- **Experts, and optionally the rest.** A copy holds the catalog's experts, or a subset, whole: for a rank that owns only some ([plan
  3](03-expert-parallel.md)). With the model's other weights and files too, it is a whole model folder ([migrating](#migrating)).
- **What it says about itself.** A manifest, a file beside the finished shards, holds:
  - the layout version, the alignment and the codec ("none");
  - the exact experts held;
  - each copy shard's name, length and header hash;
  - its origin: the shards of the checkpoint its weights came from, each's name, length and header hash ([origins](#sources-composed));
  - with checksums, which are off unless asked for (`Writing::checksums`, the examples' `--checksums true`): each copy and origin
    shard's whole-file checksum, and each record's, over its canonical bytes: the record as `RecordLayout::pack` lays it out, gaps
    zeroed (a reused slot's gaps may hold old bytes, so a slot isn't hashed as it stands). A manifest holds all of these or none;
    one with some is refused. The manifest stays at version 1: both shapes are of it. Writing GLM-5.3's experts with them took 26 minutes, hashing every byte several times on one core,
    where copying the checkpoint's files to the same disk took 4; step 4 times the tool with and without them.

  An unknown version or codec, or a declared expert that is missing, is refused.
- **Written alongside, never in place.** The tool never changes the checkpoint.
  - It takes an advisory lock for the destination (a lock file beside it, `flock`) and holds it for the whole run, so one writer at a
    time works on a destination. The system releases the lock when its process dies.
  - It writes into a staging folder of its own, named so that discovery and the engine never look in it, on the destination's file
    system. Each run's is new, named in the lock file before it is made, and holds a file proving this run made it.
  - With checksums it reads every shard back against them. It writes the manifest last, syncs every file, then syncs the staging
    folder.
  - It publishes the folder with one rename that refuses to replace anything (`renameat2` with `RENAME_NOREPLACE` on Linux,
    `renamex_np` with `RENAME_EXCL` on macOS), then syncs the parent. There is no check-then-rename to race.
  - It refuses an existing destination. A failure it handles (out of space, a read error, a failed rename) removes the staging
    folder. A process that dies leaves one behind. The next run for the destination removes the one the lock file names, under the
    lock, so never while its writer lives (a dead process holds no lock), and only if it proves it was made so, or is empty. No other
    folder is touched, and a lock file this tool didn't write is refused.
  - It needs free space for the copy alongside the checkpoint: the experts' bytes, padding, headers, the index and the manifest, and
    with weights the other weights' shards and the copied files.
- **Where it lives.** A library function in `rheon-experts-ssd`, with a writer in `rheon-weights-safetensors` that takes tensors in a
  given order and streams them to files. Today's `write` sorts them and builds the file in memory. Each ready-made engine offers the
  tool for its model (`migrate`, `verify_experts`), building the catalog from its folder alone, so that folder must describe every
  expert; the examples run it as the roles `migrate` and `verify`.
- **In parallel.** Shards are independent files, so the tool writes several at once: each of `Writing::threads` threads (the
  examples' `--threads N`; unless told, the machine's available parallelism, never more than there are shards) takes the next shard
  and writes it whole, reading its records through `Disks`; each holds one record and its I/O buffers. The files and the manifest
  are the same for any number of threads; the manifest lists shards in order. A thread's failure, or one the system won't start,
  stops the others before their next record, and the run fails as any failure does. Progress hears record counts in order.

### Migrating

The tool becomes a migration: from a source folder to a new one, as a spec says. The examples' role `copy` becomes `migrate`.

- **The spec** is a `[migrate]` table of the engine's settings: from a settings file (`--settings FILE`), changed with `--set
  migrate.KEY=VALUE`; `--checksums` and `--threads` are shorthands for `--set` of theirs, applied in command-line order with it.
  - `experts`, a list of `[layer, expert]`, or `experts_of`, a folder whose experts are taken (such as a rank's current folder; it
    must be readable where the migration runs, or its list exported first); naming both is refused. Neither means every expert the
    source holds. Then `exclude` is taken out. An expert named that the source doesn't hold is refused.
  - `weights`: whether the model's other weights and files go too, off unless asked.
  - `checksums`, `threads`, `shard_gib`, as above.
- **Which tensors are experts.** The source's tensors are sorted before anything is selected: those the architecture names as
  experts (every routed expert of every layer, draft layers' included, whether or not the engine guesses), and the stacked tensors
  that hold them, by the source's stack rules, are experts'; padding tensors from an earlier migration are dropped; everything else
  is the model's other weights. An expert not selected is left out whole. Two experts' tensors sharing one name stay refused.
- **With weights,** the other weights are written byte for byte, of any type the reader takes, into plain safetensors shards of their
  own after the experts', in name order; the source shards' metadata, as one (metadata that differs between them is refused), goes
  into every shard's header, the experts' too. The whole source is checked for stacked experts first, whatever experts are chosen. The
  source's other files are copied: every regular file under the folder, links to files followed, links to folders skipped, except
  safetensors files, an index, a manifest, and this tool's lock, staging and owner names (`.rheon-copy` stays this run's); each folder
  made is synced before publishing. The destination is then a model folder: an engine loads it as its model, and with no
  `store.sources` named reads its experts from it, opened as contiguous. Only sources whose experts are named per expert, as GLM-5.3's
  are, are migrated with weights: a stacked source, or Qwen with experts in a folder of their own, is refused, as the destination
  can't yet say how its experts are quantized.
- **One index, two shard lists.** The index names every tensor of the destination once: experts', padding and the other weights'.
  The manifest lists the experts' shards (`shards`) and the other weights' (`weights`, empty if absent, as in copies made before)
  apart; open checks the index against both, and record alignment and padding only in the experts'.
- **What it says, and verify.** The manifest records the experts' origin, as before, and with weights a `model` section, there for
  every migration with weights, its lists empty or not: the folder migrated (its shards: names, lengths, header hashes), the other
  weights' shards, and the copied files (names and lengths), with checksums when asked for, each weights shard then read back against
  its checksum. Open refuses an expert's record outside the experts' shards, and an expert's tensor or padding in the other weights'.
  `of` compares experts' origins. Verify, given the source folder, also requires the destination's other tensors' names and other
  files' paths to be exactly those the source yields, then compares every other tensor (type, shape, bytes) and every copied file (its
  recorded length, then byte for byte) with it, and checks the model's checksums when there are any. `verify_model`, which the
  examples' role `verify` uses when `migrate.weights` is set, refuses a copy without a `model` section, and a source other than the
  folder it was migrated from (its recorded shards, and their checksums where recorded). A declared expert that a catalog doesn't
  name, such as a layer that guesses an engine leaves off, is the copy's and isn't read; open checks the rest.
- **A rank's folder** is written where the whole checkpoint is, since the catalog needs every expert described: `experts_of` the
  rank's current folder or its placement's list, `weights` on; then moved to the rank. The format overhead measured for experts
  (0.017%) says nothing yet of a whole folder's.

## Copies that differ

Today every folder in `store.copies` must have the same headers as the checkpoint. Copies get their own places instead:

- **Plain mirrors** keep today's check: their parsed places equal the checkpoint's (header metadata aside). Step 8 [composes
  sources](#sources-composed) instead of naming copies of a checkpoint.
- **Contiguous copies** are checked on open, structurally:
  - the manifest is whole, of a known version and codec;
  - each copy shard's length and header hash match it;
  - the source identity it names matches the checkpoint's shard names, lengths and header hashes;
  - the experts it declares are exactly those its shards hold, both ways, and each matches the catalog.

  A copy whose structure doesn't match is refused. The experts a copy is chosen for are its declared, validated ones.
- **What open can't check.** Open reads headers, not payloads. A copy of a different checkpoint with identical headers and lengths
  passes, and so does a copy or a source whose payload changed in place. Copies, like plain mirrors today, assume their files don't
  change after they are written. The tool's verify mode checks every copied record: the copy is checked as on open; the source given,
  opened as its kind, must name the copy's origin exactly, shard for shard; each declared record must equal its canonical bytes read
  from that source (through its stacks if plain, gaps zeroed), so the source must hold every expert the copy does; and the padding
  between records must be zeros. For a copy written with checksums, the copy's whole-file checksums and the records' must match too,
  and the origin's whole-file checksums when the source given is the origin itself; inherited ones, checked against a parent, are only
  its claims. Without checksums, a change to a tensor of the source that wasn't copied, or the same change to the source and the copy,
  isn't seen.
- **Reading.** Pieces are cut from the record layout, or from the whole record ([below](#whole-records)), the same for every copy.
  Each piece goes to the least busy of the copies holding its whole expert, and only the file range is that copy's.
- **What `Disks` holds:** an expert if any copy holds it whole. A copy holding part of an expert is refused. Each rank's copies must
  together hold the experts its placement gives it.

## Whole records

A contiguous copy holds each record as one range laid out as the slot, so it can be read as one. A GLM-5.3 expert is 27 × 512 KiB:
three 4 MiB weights, each with a 256 KiB scale and bias. Cut by parts it is 30 pieces, the six small tensors one each; cut as one
range, 27, each pair of small tensors sharing a piece. From a contiguous copy that is 27 file ranges; from the checkpoint up to 30, as
a piece holding a pair reads a range per tensor unless the two lie side by side there. A short read can add a call to any of them. The
replay that ruled merged reads out ([above](#why-measured)) read a different program's copies under one workload's fixed arrivals;
this step measures it in rheon, under that workload and under random loads.

- **Which experts.** At open, `Disks` notes the experts some copy holds in one run: every part in one file, in the layout's order,
  each at the same distance from the first as in the slot. A contiguous copy holds all of its experts so; a checkpoint whose
  tensors happen to lie so counts too. For those, one run covers the record, from the first part's start to the last one's end.
  Other experts keep their parts.
- **Runs, beside parts.** `Reader` gains `runs(key)`, the ranges of the slot the store reads in pieces, and `read_run_into(key, run,
  at, to)`. By default they are its parts and `read_into`, so every other reader, the host-memory tier included, is unchanged, and
  so is everything that numbers tensors by part (the copy writer, the checker). The store cuts its pieces from runs. Between the
  parts a run joins, the slot then holds anything, as a reused slot's gaps already may. With pieces off (`with_pieces(0)`), a run is
  one thread's read.
- **From each copy.** A piece picks one copy, the least busy holding the expert, and keeps it, counted busy, until its last call.
  From that copy it reads the parts the piece overlaps, each clipped to the piece, joining neighbours that lie forward in one file at
  the same distance apart as in the slot; a join reads the bytes between them too (a contiguous copy's padding, zeros). Each call is
  an aligned read of its own slice of the piece, with its own buffering, short-read and fallback handling. So a piece is one call
  from a copy that holds the record in one run, and from the checkpoint one call per part it overlaps there.
- **A setting for comparisons.** `store.whole_records`, so that arms differ only in it: off unless set, as [step 7
  measured](#measured-whole-records).
- **Counted.** Reads are counted per copy (calls and bytes), as well as by kind, so that logical pieces and actual calls are told
  apart.
- **Random loads.** A mode of `bench`'s `reads` program drives a store built as the engine builds it, from the same folder and
  settings, with random requests instead of a recording. A request is one layer, drawn uniformly, and the model's experts per token,
  distinct, drawn uniformly from those the disks hold, asked for together at demand priority, waited for together, then released; one request at a time.
  Seeded, with the same seed and counts in every arm. Each run starts in a new process with an empty store and the file cache
  purged. A fixed number of requests, the same prefix in every arm, warms the store untimed; then a fixed number are timed. It
  reports, over the timed requests: the share of experts found loaded, loads completed, the p50 and p90 of every request's wait,
  bytes a second, and calls and bytes per copy.

## Sources, composed

`Disks` is built from the sources it reads, each opened as what it is, instead of from a checkpoint that is always read and copies
of it:

```rust
let model = Safetensors::open(&experts_dir)?;
let disks = Disks::new(catalog)
    .with(Contiguous::open(&external)?.of(&model)?)?
    .with(Contiguous::open(&internal)?.of(&model)?)?;
```

- **`Safetensors`:** a folder of safetensors files: the checkpoint, a plain mirror, or a rank's folder holding some experts. Its places
  come from its own headers, slices of stacked tensors through the stacks it is given. When added, each expert is checked against
  the catalog: one whose tensors are all there, as the catalog says, is held; one wholly absent isn't; one with only some is refused.
- **`Contiguous`:** a contiguous copy, checked when added against its manifest and the catalog, as in [copies that
  differ](#copies-that-differ).
- **Origins.** Each source knows the checkpoint its weights came from, its origin, as that checkpoint's shards: names, lengths and
  header hashes, and whole-file checksums where known. A safetensors folder is its own origin. A contiguous copy's is the one its
  manifest records, in its `source` field as before. The copy tool opens what it copies as a source of its kind (a contiguous one
  checked first, stacks for plain ones only) and records that source's origin: copying a contiguous copy records the origin that
  copy names, not its files, so a copy of a copy names the checkpoint the first was made from. With checksums, the origin's
  whole-file checksums are taken from the original's files, or inherited from a parent that holds them all; copying a parent
  without them, with checksums, is refused, naming the original as what to copy from. Without checksums they are left out.
- **`of(reference)`: no known contradiction.** It refuses a shard that both origins name with a different length, header hash, or
  whole-file checksum where both know one. Otherwise it passes: equal origins, one naming shards the other lacks (a rank's folder
  holding some of the checkpoint's shards), or origins with no shard in common (a folder sharded otherwise, by another tool), which
  leave only the catalog check. A folder re-sharded by another tool that reuses the original's file names for other contents is
  refused, though its weights may be the same. The ready-made engines check every pair of their sources this way, not only each
  against the expert folder, so two that each pass against it can't contradict each other.
- **What the checks promise.** They are structural. The catalog check checks the catalog's tensors a source holds; `of` refuses
  origins that contradict. Neither proves equal weights: a fine-tune of the same architecture, in files of other names, passes both.
  Sources holding the same expert are assumed to hold the same bytes, and the copy tool's verify mode is what reads them.
- **Alike once added.** Each added source is its shard files, the places of the experts it holds, a busy count and its read
  counters, in one ordered list; `with` converts each kind into that, so reads need no `dyn`. A piece goes to the least busy source
  holding its expert, the first added on a tie. Each expert has one list of runs over all sources (whole if any source holds it in
  one run); the file ranges a piece reads, and the counts and bytes, are per source, in the order added.
- **Only what is added is read.** The checkpoint is a source like any other; left out, experts are read from the others alone. The
  model's other weights are loaded as before.
- **Ready-made engines.** `store.sources` names the folders experts are read from, in that order: each opened as contiguous if it
  holds a manifest and as safetensors otherwise (an unreadable or invalid manifest is an error; only an absent one means
  safetensors), plain ones with the engine's stacks, and each other than the engine's own expert folder checked with `of` against
  it. If none are named, the engine's expert folder: the model's, or Qwen's separate folder of quantized experts. Each engine checks
  when it is built that its sources hold the experts its placement gives it, the single-host engine included. `store.copies` is
  refused, saying to name `sources` instead, the expert folder first.
- `Disks::open` and `open_stacked`, which took a checkpoint and copies, go.

## What a copy leaves room for

The manifest's version and codec are there so later layouts need no new mechanism. None of these is in this plan:

- **Reads straight to the GPU:** Metal's I/O queue, which was tried and dropped because scattered reads were slower (idea 13), and
  GPUDirect Storage on CUDA. Both read a record in one aligned range.
- **Mapping records as GPU buffers** without a copy, at start-up or for models that fit. This needs records on page boundaries, which
  that path would qualify.
- **Compression,** lossless, with a codec the manifest names. Not measured yet: a measurement records its codec and settings, the
  sample and its bytes, and the checkpoint.
- **Layouts shaped for the kernels,** such as tiles in the order a kernel reads them. That is a new format with kernels of its own.

## The replay

Step 1's replay drives rheon's own store, not a copy of its rules, so each later step shows up in it without being written twice. It
gives a new baseline from the real store, calibrated against a live recording; the tables above stay the private load replay's.

**Recording** (`OnDemand::with_recording`). It keeps, by one monotonic clock and in sequence:

- **Every call that pins:** `request_for` with its layer, experts in order, rows, each expert's uses and priority; `stay` and `kept`
  with their arguments; the calling thread.
- **Each call's outcome:** for each lease returned, its expert and the load it is bound to when the store reserves it, and whether
  that load had already ended when the call began; or the call's error (`Pinned` too).
- **Retries.** A caller that retries (`needed`, in `rheon-parallel-expert`) opens a request scope (a thread-local id in `rheon-core`),
  noting whether it retries a call that finds no room (it does while it guesses).
  Calls in one scope are one request, its attempts numbered, and its last attempt's outcome is the request's, a `Pinned` at the
  deadline included. A call outside any scope, such as a guess, is a request of its own.
- **Releases, per lease.** Each lease returned carries a tag (`LeaseTag` in `rheon-core`, a field that only a recording sets), and
  the moment its last clone is dropped is recorded. That covers the guesser replacing, releasing or letting go of a guess, and a
  backend keeping demand leases until its batch is done, with no hook in either.
- **Loads, by an id of their own:** when the store issues one (its expert and priority), when it first commits to reading it (once
  `goes_on` has decided to go on, before the read; or, with no threads that read, when the request reads it itself), and how it
  ends: loaded, failed, or abandoned (before any read, or after some). An expert may be loaded many times; a load may end
  during the call that issued it.
- **Where decoding starts.** An engine that knows marks it: the routing rank, or one host alone. A serving rank doesn't know. Its
  boundary is inferred, and labelled so: after the last demand request with more rows than a decoded step (two). A prompt whose last
  chunk has two rows or fewer moves it early; a prompt with no longer request leaves it unknown, and then the replay reports the
  whole run, not decoding alone. An exact boundary would take the routing rank's marker, matched to the first decoded exchange the
  serving rank answers; that is not in this step.

The ready-made engines turn it on with a setting naming the file (`store.record`), off unless set; the file's format is rheon's own,
versioned. A recording holds expert numbers only, and stays outside this repository ([plan 6](06-loading-experts.md#replay)).

**Live waits come from the recording itself:** a request waits from its first attempt until the last load its leases are bound to
ends, by the load's own end time. It waits zero only if every one of those loads had ended when the call began.

**Replay** (`bench/`, a program of its own):

- **Construction.** It builds the catalog and the store through the same narrow constructor the ready-made engine uses, with the
  same settings, and no recording file. Its own calls are recorded in memory, so that the live run and the replay are measured by
  the same code.
- **Calls.** It makes the recorded calls at their recorded times, the prompt's first, so decoding starts from a store in the same
  state.
- **Releases.** It releases each lease at its recorded time. A guess released before its load starts is released then, so the store
  may abandon it as it did live. Only a demand request's leases wait for their loads, as the batch that read them did.
- **Retries.** A request that succeeds at an attempt that failed live skips its remaining attempts. One that fails `Pinned` where it
  succeeded live is retried as the caller does, if its recorded scope says the caller retries (letting go of held guesses, with the
  caller's deadline), while scheduled releases go on. Guesses are held again once such a caller's request succeeds. Each difference in outcome is counted.
- **Leases the recording doesn't have.** A lease returned in the replay but not live, from a guess that got more room, say, is
  released with the last of its call's recorded releases, or at once if the live call returned none. The run counts them, and is
  flagged as diverging.
- **Timing.** Loads are watched through clones of their completions, holding no lease, on threads of their own, so a slow load never
  delays a later call. A load's end is its own time, not when a watcher woke. Times stay as recorded; a clock that reacts is plan 6's.
- **Reports,** for decoding's requests, next to the recording's own numbers:
  - the share that waited, and p50 and p90 of their waits;
  - loads issued, read, abandoned and failed, and `Pinned` retries;
  - bytes read from each copy over the whole run.
- **Calibrated.** A recording and its replay are compared on those numbers, and repeated live runs give their spread. A difference
  a later step measures within that discrepancy, or within the spread, is inconclusive.
- **A byte checker,** in a pass of its own, not timed:
  - at the moment the store commits to reading a load (as above, after `goes_on` and before the read, or in the request that reads
    it itself), it hands the checker a lease on it (`Fill::lease`), once. The checker holds it until the load ends and is checked, so a guess its caller let go of is still checked before
    its slot is reused, and a guess abandoned before any read is abandoned as in the timed pass;
  - each load that succeeded is compared, part range by part range, with the record built from the checkpoint through `SourceReader`,
    independently of `Disks`;
  - a mismatch fails the run, and so does a set of checked loads that differs from the set that succeeded, or is empty.
- **Generic core.** It is generic over the backend and the store. Tests run it on the CPU, with a made-up checkpoint and recordings
  that a generator makes, small enough that experts are evicted and slots reused, with one guess released before its first read
  (abandoned, and not checked) and one after its read starts (read, and checked), in both passes.

### Measured: the replay against live recordings

Built. Two-host GLM-5.3-Flash, the reference workload (a 283-token prompt, 128 tokens, guesses on), recording on the serving rank,
engine build sha256 `94a2ed92…`, replay build sha256 `08cc51af…` (both from this step's final source). Three recorded runs, each
replayed three times on the serving rank with its own settings, the file cache purged before each. Decoding's 3,180 requests for
experts needed now; a request waits from its first attempt to the end of the last load its leases are bound to. Times in ms; p50
and p90 are of requests that waited; a replay's ranges are over its three repeats.

| Recording | Side | Waited | Wait p50 | Wait p90 | Mean over all | Loads issued | Abandoned |
| ---- | ---- | ---- | ---- | ---- | ---- | ---- | ---- |
| 1 | Live | 41.4% | 2.84 | 4.83 | 1.295 | 6,434 | 630 |
| 1 | Replay | 43.1–43.9% | 2.92–3.02 | 5.08–5.78 | 1.406–1.542 | 6,554–6,572 | 797–855 |
| 2 | Live | 43.3% | 2.85 | 4.94 | 1.344 | 6,440 | 824 |
| 2 | Replay | 44.0–44.7% | 2.85–2.90 | 5.07–5.38 | 1.386–1.453 | 6,505–6,521 | 880–949 |
| 3 | Live | 43.1% | 2.86 | 5.09 | 1.369 | 6,426 | 812 |
| 3 | Replay | 43.6–44.1% | 2.87–2.88 | 4.97–5.05 | 1.382–1.410 | 6,510–6,528 | 866–877 |

- **Live runs** spread 41.4 to 43.3% in how often a request waited, and 1.295 to 1.369 ms in the mean wait (6%).
- **The replay against its own recording,** over the nine pairs:
  - +0.5 to +2.4 points in how often a request waited;
  - +1.0 to +19.1% in the mean wait: +1.0 to +8.1% for recordings 2 and 3, +8.6 to +19.1% for recording 1, whose live run was
    the slowest (131 ms a token) and waited least;
  - +7 to +36% in guesses abandoned;
  - up to 10% between a recording's own repeats (recording 1; 5% and 2% for the others).

  Two earlier series, with builds before this step's review fixes, gave −2.6 to +5.0% and +4.2 to +11.1% in the mean wait. The
  replay waits somewhat more than live, so it doesn't stand in for live waits. Later steps compare arms within the replay,
  alternating on the same recordings; a recording's own repeats spread up to 10% in the mean wait, so a smaller difference needs
  more repeats before it counts.
- **Every timed replay went as recorded:** nothing retried, sooner, failed, gave up, unmatched, missing or skipped, and every load
  issued had ended before it was counted. From the first copy each read 98.2 to 101.8 GB, against 98.7 to 101.1 live; from the
  second, 58.8 to 61.0 against 58.6 to 60.0.
- **Its calls came on time:** 0.26 to 1.15 ms late at p90, 5.4 to 7.5 ms at p99, 8.1 ms at most.
- **The checking pass found every load it read whole:** 6,872, prompt included. It isn't the timed run: it keeps each load until
  checked, which leaves less room, so it gives a request up after 50 ms rather than the caller's 5 s (451 were), and skips guesses
  that come while guesses are paused (11,209 of 11,378). The live run read 11,385 loads. It is judged by what it checks, not by
  what it waits.
- **Recording showed no consistent slowdown.** Runs alternating recording off and on: 109.8, 106.8, 114.0 against 131.4, 107.1,
  110.1 ms a token, the same token ids and drafts in all six (expert counters and bytes read vary from run to run). The medians are within 1 ms. The 131.4 is one slow run, as was a
  117 in an earlier series.
- **The serving rank's boundary** was inferred, as planned, and fell where the 3,180 decoding requests begin.

### Measured: aligned reads in the replay

Step 2, paired within the replay. Each of the three recordings above replayed by the step-1 replay (sha256 `08cc51af…`, the
checkpoint read as asked) and by one with aligned reads (sha256 `2777710d…`), alternating in ABBA order twice, four runs of each
arm per recording, on the serving rank, the file cache purged before each. Times in ms; p50 and p90 are of requests that
waited; ranges over the four runs.

| Recording | Reads | Waited | Wait p50 | Wait p90 | Mean over all |
| ---- | ---- | ---- | ---- | ---- | ---- |
| 1 | As asked | 43.1–43.4% | 2.86–2.94 | 5.07–5.39 | 1.398–1.454 |
| 1 | Aligned | 40.2–40.5% | 2.30–2.36 | 4.04–4.64 | 1.060–1.142 |
| 2 | As asked | 43.9–44.7% | 2.85–2.91 | 4.97–5.29 | 1.399–1.433 |
| 2 | Aligned | 40.8–41.1% | 2.32–2.37 | 4.06–4.30 | 1.067–1.129 |
| 3 | As asked | 43.7–45.1% | 2.86–3.02 | 5.04–5.41 | 1.386–1.528 |
| 3 | Aligned | 40.6–41.3% | 2.29–2.37 | 4.05–4.30 | 1.055–1.128 |

- **Aligned reads took 24% off the mean wait** (medians −23.5, −23.8 and −24.5%), and of requests that waited, 18.9 to 19.8% off
  p50 and 19.4 to 19.6% off p90. Every aligned run waited less than every run as asked, on all three recordings.
- **Every piece went through the buffer:** none met all three alignments for a read straight into its slot. Rounding read 0.9%
  more bytes than asked.
- **Every replay went as recorded,** with no divergence, and every load issued had ended before it was counted; calls came 0.23 to
  1.19 ms late at p90.

### Measured: aligned reads in the engine

Step 3 on Apple silicon. The two-host GLM-5.3-Flash engine, the reference workload, each host reading its experts from its own
disks: step 1's build (sha256 `94a2ed92…`, reads as asked, built from `e9d9c08` with step 1's review changes uncommitted) against one with
aligned reads (sha256 `03041676…`, built from `c835181`, the same tree, with step 2's changes uncommitted), the same build on both
hosts in each run. Two sets of eight
runs, arms alternating (ABBA twice, then BAAB twice), the serving rank's file cache purged before each. The decode window leaves
out the first eight computing rounds, then divides the time by the tokens made.

| Reads | Set | ms a token | Median | Tokens a second | Prompt s |
| ---- | ---- | ---- | ---- | ---- | ---- |
| As asked | 1 | 108.9–121.2 | 111.3 | 8.25–9.19 | 13.8–16.6 |
| Aligned | 1 | 96.0–111.4 | 99.9 | 8.98–10.41 | 12.8–13.8 |
| As asked | 2 | 106.2–120.8 | 115.3 | 8.28–9.41 | 13.5–14.5 |
| Aligned | 2 | 97.0–102.0 | 98.3 | 9.81–10.31 | 12.6–13.3 |

- **Aligned reads decoded more tokens a second:** 11% more at the first set's medians, and 15% over all sixteen runs (98.3
  against 112.8 ms). Seven of eight aligned runs were faster than every run as asked; one (111.4 ms) fell inside their range.
  Prompts took 13.1 against 13.8 s at the median, their ranges overlapping.
- **The same token ids** in all sixteen runs, and the same drafts: 54 of 73 checked right, in 74 computing rounds.
- **Counters show the path:** on both hosts every piece went through the buffer, none straight into its slot and none read as
  asked, with 0.9% more bytes read than asked.
- **Not counted:** a set before the second was stopped when another job's timed runs started on the routing rank's host; its
  two runs, one of each arm, failed with Metal out of memory. The second set ran while another job compiled and tested on that
  host, arms alternating.
- **So aligned reads are on on Apple silicon.** Everywhere else `Disks` reads as asked until a host there measures them. Linux's
  direct reads are built and tested in CI on Linux, and wait for a Linux host with plan 25's GPU.

### Measured: a contiguous copy

Steps 5 and 6 on Apple silicon, aligned reads in every arm. On the serving rank, the checkpoint stays on the internal disk, and the
external one holds one of two newly written copies: a plain mirror of the checkpoint's files (169 GiB, copied in 3 min 43 s), or a
contiguous copy of all 12,384 experts written by the tool (41 shards, 164 GiB, 26 min 19 s, reading every record back). Both
arms read the same experts from the same two disks, each piece from the less busy one. Builds from `c835181` with this plan's
changes uncommitted: the engine sha256 `96216bb3…`, the replay `899864df…`.

**In the replay** (step 5): the three recordings above, each replayed with either copy, alternating in ABBA order twice, four runs
of each arm per recording, the file cache purged before each. Times in ms; p50 and p90 are of requests that waited; ranges over the
four runs.

| Recording | Copy | Waited | Wait p50 | Wait p90 | Mean over all | Bytes asked of the copy |
| ---- | ---- | ---- | ---- | ---- | ---- | ---- |
| 1 | Plain | 40.2–40.5% | 2.34–2.35 | 4.08–4.16 | 1.072–1.098 | 35.3–35.5% |
| 1 | Contiguous | 39.1–39.5% | 1.97–2.11 | 3.80–4.32 | 0.926–1.004 | 41.8–42.0% |
| 2 | Plain | 41.0–41.7% | 2.32–2.44 | 4.11–4.47 | 1.072–1.165 | 35.2–35.7% |
| 2 | Contiguous | 40.2–40.5% | 2.18–2.23 | 3.94–4.10 | 1.013–1.035 | 37.7–38.4% |
| 3 | Plain | 40.8–41.4% | 2.31–2.36 | 4.07–4.28 | 1.064–1.127 | 35.2–35.4% |
| 3 | Contiguous | 39.9–40.6% | 2.13–2.19 | 3.94–4.33 | 1.007–1.039 | 37.9–39.6% |

- **The contiguous copy waited less:** −12.4, −9.4 and −6.0% in the mean wait at the medians. Every contiguous run waited less
  than every plain run, on all three recordings, but two of the three differences are within the 10% that a recording's repeats
  spread, so by the rule above they are observations rather than a measured size.
- **Its pieces went straight into their slots:** 38 to 42% of pieces, those read from the copy, against none from the plain
  mirror; the rest went through the buffer. Rounding read 0.5% more bytes than asked, against 0.9%. More of the bytes were asked
  of the contiguous copy; the counters don't time each copy's reads.
- **Every timed replay went as recorded.** A checked pass of each arm on recording 1 (untimed, so it gave up and skipped as
  described above) found every load it read whole (6,688 and 6,818) equal to the checkpoint's bytes.

**In the engine** (step 6): the two-host engine, the reference workload, the same build on both hosts, 16 runs, arms alternating (ABBA
twice, then BAAB twice), the serving rank's file cache purged before each. A check of the routing rank's host every 15 seconds saw no
other build, test or review during the runs, and none ran a model when they started.

| Copy | Runs | ms a token | Median | Tokens a second | Prompt s | Bytes asked of the checkpoint, the copy (GB) |
| ---- | ---- | ---- | ---- | ---- | ---- | ---- |
| Plain | 1–8 | 97.7–98.4 | 98.2 | 10.17–10.23 | 12.8–12.9 | 102.7–103.6, 55.8–56.5 |
| Contiguous | 1–8 | 94.9–95.7 | 95.4 | 10.45–10.53 | 12.6 | 95.1–98.0, 62.6–65.3 |
| Plain | 9–16 | 96.1–98.2 | 96.5 | 10.19–10.41 | 12.6–12.7 | 102.4–103.6, 55.9–56.5 |
| Contiguous | 9–16 | 95.6–97.6 | 96.7 | 10.24–10.46 | 12.6–12.7 | 97.7–100.1, 59.8–62.8 |

- **The contiguous copy was 2% faster at the pooled median,** 95.7 against 97.9 ms a token over all sixteen runs. In the first eight
  every contiguous run was faster than every plain one; in the second eight the ranges overlap, and the contiguous median was 0.2 ms
  slower. Prompts took 12.58 against 12.75 s at the median.
- **Layout, not freshness:** both copies were newly written, so this separates the layout's effect. What freshness alone is worth
  isn't measured: the new plain mirror's 97.9 ms a token and step 3's 98.3 with the old one come from other builds and sessions.
- **The same token ids** in all sixteen runs, and the same drafts as step 3: 54 of 73 checked right, in 74 computing rounds.
- **So contiguous copies stay opt-in.** In these runs they took 6 to 12% off the replay's wait and 2% off decode time at the pooled
  median, for a second copy of the experts on disk and a write of about half an hour.

### Measured: whole records

Step 7 on Apple silicon, one build in each comparison with `store.whole_records` off against on (the replay and random loads sha256
`495d0016…`, the engine `67836508…`, both from `c835181` with this plan's changes uncommitted). The serving rank's checkpoint on its internal disk and the
contiguous copy on its external one; the file cache purged before each run.

**In the replay**, as in step 5 (ABBA twice per recording); times in ms:

| Recording | Whole records | Waited | Wait p50 | Wait p90 | Mean over all |
| ---- | ---- | ---- | ---- | ---- | ---- |
| 1 | Off | 39.6–40.1% | 2.17–2.22 | 4.05–4.13 | 1.015–1.034 |
| 1 | On | 39.9–40.3% | 2.25–2.28 | 4.13–4.19 | 1.042–1.065 |
| 2 | Off | 40.0–40.6% | 2.11–2.18 | 3.99–4.37 | 1.009–1.022 |
| 2 | On | 40.2–40.6% | 2.20–2.30 | 4.05–4.23 | 1.035–1.059 |
| 3 | Off | 40.1–40.4% | 2.11–2.18 | 3.91–4.14 | 1.002–1.023 |
| 3 | On | 40.2–40.5% | 2.25–2.29 | 4.09–4.38 | 1.041–1.072 |

Whole records waited longer: +3.4, +2.8 and +4.1% in the mean wait at the medians, every run with them above every run without,
within the 10% repeat spread, so observations. They made 8.5% fewer calls to the copy, as planned.

**Under random loads** (500 requests warming the store, then 2,000 timed, eight experts each; six blocks, orders counterbalanced):
whole records off read 9.02–9.64 GB/s (median 9.30), on 8.17–9.57 (9.38), the ranges overlapping; the mean wait was 9.72 against
9.64 ms. A plain mirror in the copy's place read 8.43–8.65 GB/s (8.50), its mean wait 10.64 ms: the contiguous copy, whole records off,
read 9% more a second, every such run above every plain one. A fifth of the experts asked for were found loaded in every arm.

**In the engine** (16 runs alternating, ABBA twice then BAAB twice; no model run on the routing rank's host when they started, and
no build, test or review seen there by a check every 15 seconds): off 95.4–97.8 ms a token (median 96.1), on 96.5–102.9 (98.0); prompts 12.90 against 12.99 s at the median. The same token ids
in all sixteen. An earlier set, run while another job built and tested on that host, isn't counted.

So whole records stay off unless asked for. Why they are slower isn't measured; one guess is that the scale and bias tensors' smaller
pieces let threads turn to what is needed sooner.

### Measured: copies on every disk, and on both ranks

Step 8. The serving rank's model folder the external plain folder (its internal checkpoint deleted), its sources both contiguous
copies, external first, against the external plain folder and the internal contiguous copy; whole records off on the serving rank.
The engine build as in step 7; the replay and random loads sha256 `6ecf9350…`, from the same tree.

**The migrate tool**, writing GLM-5.3's experts (164 GiB) from the external disk to the internal one, through publishing: one thread
without checksums 1 min 56 s (peak memory 237 MB), the default threads 1 min 40 s (460 MB), the default with checksums 7 min 11 s
(470 MB). The tool with checksums on one thread had taken 26 min 19 s, to the external disk. A rank's folder for the routing rank,
its 6,665 experts and the model's other weights and files (94 GiB), took 3 min 42 s and verified in full.

**In the replay** (as in step 5); times in ms:

| Recording | Serving rank's sources | Waited | Wait p50 | Wait p90 | Mean over all |
| ---- | ---- | ---- | ---- | ---- | ---- |
| 1 | Plain external, contiguous internal | 40.2–40.5% | 2.27–2.30 | 3.98–4.03 | 1.042–1.058 |
| 1 | Contiguous on both | 38.9–40.0% | 1.98–2.17 | 3.89–4.05 | 0.921–1.012 |
| 2 | Plain external, contiguous internal | 40.3–40.9% | 2.28–2.31 | 3.95–4.05 | 1.024–1.067 |
| 2 | Contiguous on both | 40.4–40.7% | 2.17–2.20 | 3.94–4.13 | 1.016–1.029 |
| 3 | Plain external, contiguous internal | 40.0–40.8% | 2.26–2.29 | 3.99–4.06 | 1.029–1.055 |
| 3 | Contiguous on both | 39.8–40.4% | 2.14–2.17 | 3.90–4.01 | 0.993–1.006 |

Contiguous on both waited 7.9, 2.5 and 4.5% less at the medians, the ranges apart on two recordings, within the 10% repeat spread,
so observations; every read went straight into
its slot, with no bytes over those asked. **Under random loads** (twelve runs alternating) it read 9.09–9.75 GB/s (median 9.14)
against 8.87–8.89 (8.88), its mean wait 9.89 against 10.18 ms. Both disks served expert bytes in every run, the internal 59–65% of them.

**In the engine**, two sets of 16 runs, the serving rank's arms alternating; first with the routing rank's own re-sharded folder,
then with that folder replaced by its rank's contiguous migration (a before and after, half an hour apart; whole records off for it,
which can't apply to the plain folder before); no model run on the routing rank's host when they started, and no build, test or
review seen there by a check every 15 seconds:

| Routing rank's folder | Serving rank's sources | ms a token | Median | Tokens a second |
| ---- | ---- | ---- | ---- | ---- |
| Re-sharded, plain | Plain external, contiguous internal | 96.0–98.7 | 97.2 | 10.13–10.42 |
| Re-sharded, plain | Contiguous on both | 95.8–98.3 | 97.2 | 10.18–10.43 |
| Contiguous | Plain external, contiguous internal | 95.5–98.0 | 95.8 | 10.20–10.47 |
| Contiguous | Contiguous on both | 95.0–95.7 | 95.3 | 10.44–10.52 |

- **With both ranks contiguous, decode was 2% faster than with the routing rank's plain folder,** 95.3 against 97.2 ms a token, a
  difference seen before and after, not alternating; its eight runs spread 0.7 ms. On the routing rank every piece went straight
  into its slot (none before), with no bytes over those asked (0.9% before): the counters show the change, not how much of the time
  it accounts for. Prompts took 12.74 against 13.00 s at the median.
- **The serving rank's external source made little difference:** the medians equal with the plain routing folder, 0.5 ms apart
  with the contiguous one, the ranges overlapping in both sets.
- **The same token ids** in all thirty-two runs, and the same drafts as before.

So contiguous copies stay opt-in, for the disk room and the minutes they take, and are worth it where expert reads matter.

### Measured: Qwen4 `bf16`, one host and two

Qwen4-35B-A3B in `bf16` (revision `849378c8`), through `rheon::ready::qwen4`, built from `9aa435c`, the same build in every arm; the
checkpoint 113.6 GB, of which 41.0 GB are n-gram tables kept on disk, so it runs from about 73 GB. Aligned reads in every arm.

**One host,** an Apple silicon host with 48 GB, `store.gib = 24` (about 40% of the experts), everything read from an external NVMe disk
but C's second copy. Arms: A the checkpoint; B a contiguous copy (62 GB, 3 min 49 s to write); C that copy and a second one on the
internal disk, as `store.sources`. Three runs an arm, the order rotated each round, each from an empty store. Decode over the last
128 of 512 tokens after a 33-token prompt; prompt speed on the 2,266-token prompt, warmed.

| Arm | ms a token (range) | Tokens a second | Prompt tokens a second (range) | Reads straight, through the buffer |
| ---- | ---- | ---- | ---- | ---- |
| A, the checkpoint | 85.6 (85.3–86.0) | 11.68 | 54.4 (54.3–54.7) | 0, all |
| B, one contiguous copy | 80.4 (78.5–83.1) | 12.44 | 65.8 (65.6–66.0) | all, 0 |
| C, the copy on two disks | 65.9 (64.6–68.1) | 15.18 | 95.9 (95.7–96.0) | all, 0 |

- **The copy decoded 6.1% faster than the checkpoint and read prompts 21% faster; on two disks, 23% and 76%** (B to C: 18% and 46%).
  Every range apart. The same bytes read in every arm (93.7 GB a decoding run); C's split between its disks about 45 to 55%.
- **The same 512 token ids in all nine runs, and the same 32 in the prompt runs.** Peak memory 32.0 to 32.5 GB in every arm.

**Two hosts,** that host as the serving rank and one with 64 GB as the routing rank, `bf16` split 52/48, its layer that guesses on,
stores of 33 and 31 GiB. Arms: A each rank's checkpoint; B contiguous copies (the routing rank's on its disk; the serving rank's on its
two). Three runs an arm, alternating.

| Arm | Ready (preloaded) | ms a token, preloaded | Prompt tokens a second, preloaded | ms a token, not preloaded (all 512) | Prompt of 33, not preloaded |
| ---- | ---- | ---- | ---- | ---- | ---- |
| A, checkpoints | 17.3 s (17.2–17.5) | 20.9 (20.5–21.2) | 365.5 (365.0–366.1) | 33.5 (32.8–34.7) | 2.55 s |
| B, contiguous copies | 12.7 s (12.5–13.2) | 20.8 (20.7–20.9) | 364.4 (363.3–365.1) | 29.6 (29.3–29.8) | 1.67 s |

- **Preloaded, the copies start 27% sooner and decode and read prompts alike:** nothing is read once the stores hold every expert.
  Not preloaded, they decode 12% faster over the whole reply and read the prompt 35% faster while the stores fill.
- **The same token ids in each set, and the same guesses** (239 of 271 right over 512 tokens).

## Order

| | What | Shows |
| ---- | ---- | ---- |
| 1 | Recording in the store, and the replay (built, [measured](#measured-the-replay-against-live-recordings)) | A new real-store baseline from a recording of the reference workload, calibrated against that recording and repeated live runs; a mismatching byte, or none checked, fails a run. Steps 2 and 5 then measure their comparisons with it, paired within the replay; steps 3 and 6 measure tokens a second in the engine |
| 2 | Aligned reads in `Disks` (built, [measured in the replay](#measured-aligned-reads-in-the-replay)) | Every piece's bytes equal the exact read's. Covered: misaligned destinations, zero-length pieces, an end of file inside a block, a short direct read before the piece is covered, direct reads refused at open and at a read, an interrupted read. Adjacent pieces read at once keep guard bytes, and one failing leaves its siblings' bytes. On macOS and Linux |
| 3 | Aligned reads in the engine, per platform (Apple silicon [measured](#measured-aligned-reads-in-the-engine): faster, so they stay on; Linux not yet) | On Apple silicon, the two-host engine: tokens a second against today, alternating runs, with ranges and the decode window; the same token ids. On a Linux host, its own arms: exact buffered, aligned buffered and direct, timed apart. Counters show which path ran |
| 4 | The ordered, streaming writer, and the tool (built) | A copy round-trips through rheon's reader and an independent safetensors reader. Covered: irregular parts with padding, stacked sources, padding-name collisions, a manifest of an unknown version, one missing a declared expert, and one omitting an expert its shards hold. A run killed before publishing leaves no destination, and the next run makes the copy; one killed after publishing leaves it complete, and the next run refuses it as existing. Two runs for one destination at once: the second waits for the lock. Checksums off unless asked for: a copy without them carries no sums and verifies byte by byte against the source, through its stacks, padding between records included; one with them as before; a manifest with some sums is refused, and one written before this change still opens and verifies. A record or its padding changed in place, in the copy or in a copied tensor of the source, fails verify either way. Written with one thread and with several, the files and manifest byte for byte the same; a failure in one thread fails the run and leaves no staging folder. Migrating: an experts list, `experts_of` a folder holding some, `exclude`; a spec naming both lists, or an expert the source lacks, refused; experts' tensors sorted from the rest by the architecture's whole inventory, a draft layer's and a stack's included, an earlier migration's padding dropped; with weights, every other tensor (an `I64` one included) and file (a nested one, a linked one) and no source shard or index, one index over both shard lists, the weights' shards checked on open, a stacked or separate-folder source refused; verify fails for a changed other tensor, a changed config, a missing nested file, and a weight left out of both the manifest and the index; a remigration keeps its own owner file. On hardware: a whole GLM-5.3 migration decodes alone, and a rank's migrated folder decodes with its unmigrated peer, the same token ids as the original in both. Timed on the serving rank, the same source and disk, one thread against the default, with checksums and without, each through publishing, with peak memory |
| 5 | Copies that differ in `Disks` (built, [measured in the replay](#measured-a-contiguous-copy)) | One expert's pieces read through differently laid-out copies; disjoint subsets; slot bytes equal across copies. A structural mismatch fails open; a payload-only change, of the copy or of a copied tensor of the source, passes open and fails verify (without checksums, one to a tensor that wasn't copied isn't seen) |
| 6 | Copies on the serving rank's disks ([measured](#measured-a-contiguous-copy): 2% faster at the pooled median, so contiguous copies stay opt-in) | Tokens a second, alternating runs between two newly written copies, with step 3's figures beside them; the same token ids. The copies, one in the checkpoint's own layout and one contiguous and aligned, with the same disks, read order and copies to choose from: they separate a new file's speed from its layout's. Bytes served by each source are reported |
| 7 | Whole records from a copy that holds them in one run (built, [measured](#measured-whole-records): slower, so off unless set) | One expert's pieces cut from its run and read from a contiguous copy and from a scattered checkpoint (pieces crossing parts, source parts reversed and in two shards, a nonzero offset), adjacent pieces forced onto different copies: every tensor's bytes in the slot equal `SourceReader`'s, and guard bytes outside each piece are kept. A short direct call that completes through the buffered fallback succeeds; a call that fails fails its load, its siblings' guards kept. An expert only a scattered checkpoint holds keeps its parts and calls. A copy written from a checkpoint whose experts lie in one run verifies, the padding in its files zeros. Measured with one build, `store.whole_records` off against on, the contiguous copy on the serving rank's external disk and the checkpoint on its internal one: the replay as in step 5; random loads with three arms (a plain mirror; the contiguous copy, off; on), the pair that differs only in the setting deciding, orders counterbalanced over six blocks; the two-host engine, alternating, the same token ids. The repeat-spread rule applies |
| 8 | Sources, composed (built, [measured](#measured-copies-on-every-disk-and-on-both-ranks): 2% faster with both ranks contiguous, before and after) | `Disks` from sources added one by one: an expert held only by a source left out isn't held, and nothing is read from that source; disjoint contiguous subsets together hold both; a plain mirror sharded otherwise is held, with `of` or without; `of` refuses a source whose origin names a shard the reference's does with another length, header hash, or known whole-file checksum, including a re-sharded folder reusing the original's file names, and passes equal origins, one naming shards the other lacks (a folder holding some of the checkpoint's shards, a difference in a shard it lacks unseen), and origins with no shard in common (a folder sharded otherwise); the engines refuse two sources contradicting each other; a copy written from a contiguous copy records that copy's origin, passes `of` against the original checkpoint, and verifies against either, refused if the parent lacks an expert it holds or its manifest is malformed; a subset child; all four parent and child checksum combinations, a checksummed child of a parent without checksums refused; a joined piece served by a scattered source; sources added in reverse order swap the tie; read counts and bytes attributed per source in the order added; Qwen's separate expert folder as the default source and reference, with a plain mirror and a contiguous copy; settings with `sources` omitted, named, and with `copies` (refused); a single-host build missing an assigned expert fails when built. On the serving rank, first: the non-shard files of the external plain mirror compared with the checkpoint's, its shards against the source checksums of a manifest written with checksums (or byte for byte with the checkpoint), the engine loaded once from it, and the contiguous copy verified in full with it as the source; then the internal checkpoint deleted, the contiguous copy copied to the internal disk and verified in full. Then, with the model's folder the external plain mirror, one build, `whole_records` pinned, the same placement and workload: `sources` the external and internal contiguous copies, in that order, against the external plain folder and the internal contiguous copy; alternating, in the replay, under random loads and in the two-host engine, the same token ids. Calls and bytes reported by disk, both disks serving expert bytes in each arm; the repeat-spread rule applies. This measures the external disk's expert source, plain against contiguous, with the internal contiguous copy kept; not what a second disk adds |

## Tests

- *Same answers:* the tensors' bytes in slots, and the engine's token ids, the same with aligned reads, from every kind of copy, by
  parts or whole records.
- The cases in steps 2, 4, 5, 7 and 8 run in CI. Those that need `O_DIRECT` run on Linux, on a file system that takes it; a refusal, at
  open and at a read, is injected, and a musl build is checked.

## Not in this plan

- **Merged reads of the checkpoint's scattered tensors, larger pieces, per-disk threads or piece sizes:** no consistent gain was
  measured. Whole records from copies that hold them in one run are step 7.
- **Experts used together side by side** ([plan 6](06-loading-experts.md#the-ideas), idea 14): a copy keeps each expert together;
  ordering experts by use goes further and has nothing measured.
- **What a copy leaves room for,** above.

When this plan's steps land, the design's statements that reads skip the cache only on macOS (`design/experts.md`,
`design/crates.md`, `design/ready-made.md`) and that records stay in the checkpoint change with them.
