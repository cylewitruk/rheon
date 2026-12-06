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
  separates it.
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
  (`O_DIRECT`) on the same file, checked to be the same file.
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
- **Only experts.** A copy holds the catalog's experts, or a subset, whole: for a rank that owns only some ([plan
  3](03-expert-parallel.md)). Other weights stay in the checkpoint.
- **What it says about itself.** A manifest, a file beside the finished shards, holds:
  - the layout version, the alignment and the codec ("none");
  - the exact experts held;
  - each copy shard's name, length, header hash and whole-file checksum;
  - each record's checksum, over its canonical bytes: the record as `RecordLayout::pack` lays it out, gaps zeroed (a reused slot's gaps
    may hold old bytes, so a slot isn't hashed as it stands);
  - the source's identity: each source shard's name, length, header hash and whole-file checksum, computed while the copy is written.

  An unknown version or codec, or a declared expert that is missing, is refused.
- **Written alongside, never in place.** The tool never changes the checkpoint.
  - It takes an advisory lock for the destination (a lock file beside it, `flock`) and holds it for the whole run, so one writer at a
    time works on a destination. The system releases the lock when its process dies.
  - It writes into a staging folder of its own, named so that discovery and the engine never look in it, on the destination's file
    system.
  - It reads every record back against the source, checks every shard, writes the manifest last, syncs every file, then syncs the
    staging folder.
  - It publishes the folder with one rename that refuses to replace anything (`renameat2` with `RENAME_NOREPLACE` on Linux,
    `renamex_np` with `RENAME_EXCL` on macOS), then syncs the parent. There is no check-then-rename to race.
  - It refuses an existing destination. A failure it handles (out of space, a read error) removes the staging folder. A process that
    dies leaves one behind. The next run for the destination removes it, under the lock, so never while its writer lives: a dead
    process holds no lock.
  - It needs free space for the copy alongside the checkpoint: the experts' bytes, padding, headers and the manifest.
- **Where it lives.** A library function in `rheon-experts-ssd`, with a writer in `rheon-weights-safetensors` that takes tensors in a
  given order and streams them to files. Today's `write` sorts them and builds the file in memory. Each ready-made engine offers the
  tool for its model, and the examples gain a flag that runs it.

## Copies that differ

Today every folder in `store.copies` must have the same headers as the checkpoint. Copies get their own places instead:

- **Plain mirrors** keep today's check: their parsed places equal the checkpoint's (header metadata aside).
- **Contiguous copies** are checked on open, structurally:
  - the manifest is whole, of a known version and codec;
  - each copy shard's length and header hash match it;
  - the source identity it names matches the checkpoint's shard names, lengths and header hashes;
  - the experts it declares are exactly those its shards hold, both ways, and each matches the catalog.

  A copy whose structure doesn't match is refused. The experts a copy is chosen for are its declared, validated ones.
- **What open can't check.** Open reads headers, not payloads. A copy of a different checkpoint with identical headers and lengths
  passes, and so does a copy or a source whose payload changed in place. Copies, like plain mirrors today, assume their files don't
  change after they are written. The tool's verify mode reads everything: it recomputes the whole-file checksums of the source and
  the copy, and every record's, and refuses on any difference.
- **Reading.** Pieces are still cut from the record layout, the same for every copy. Each piece goes to the least busy of the copies
  holding its whole expert, and only the file range is that copy's.
- **What `Disks` holds:** an expert if any copy holds it whole. A copy holding part of an expert is refused. Each rank's copies must
  together hold the experts its placement gives it.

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
- **Retries.** A caller that retries (`needed`, in `rheon-parallel-expert`) opens a request scope (a thread-local id in `rheon-core`).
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
  succeeded live is retried as the caller does (letting go of held guesses, with the caller's deadline), while scheduled releases go
  on. Each difference in outcome is counted.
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
engine build sha256 `0ccbc1f8…`. Three recorded runs, each replayed three times on the serving rank with its own settings, the file
cache purged before each. Decoding's 3,180 requests for experts needed now; times in ms; a replay's ranges are over its three
repeats.

| Recording | Side | Waited | Wait p50 | Wait p90 | Mean over all | Loads issued | Abandoned |
| ---- | ---- | ---- | ---- | ---- | ---- | ---- | ---- |
| 1 | Live | 42.7% | 2.85 | 4.90 | 1.333 | 6,437 | 804 |
| 1 | Replay | 43.6–43.7% | 2.87–2.90 | 4.98–5.21 | 1.397–1.404 | 6,504–6,522 | 891–912 |
| 2 | Live | 42.6% | 2.87 | 4.93 | 1.339 | 6,432 | 797 |
| 2 | Replay | 43.7–44.4% | 2.85–2.96 | 5.09–5.51 | 1.394–1.488 | 6,513–6,537 | 891–961 |
| 3 | Live | 42.9% | 2.83 | 4.97 | 1.338 | 6,436 | 813 |
| 3 | Replay | 43.9–44.5% | 2.86–2.94 | 5.09–5.25 | 1.409–1.461 | 6,513–6,536 | 890–952 |

- **Live runs agree with each other** within 0.5% on the mean wait, and with the engine's own marks (1.29 to 1.30 ms from commit,
  about 45 µs after the call).
- **The replay runs a little slow:**
  - waits 1 to 1.5 points more often, and 4.5 to 8% longer on the mean;
  - abandons about 11% more guesses;
  - spreads up to 7% between its own repeats.

  A difference a later step measures within the replay is inconclusive below about that.
- **Every replay went as recorded:** no request retried, sooner, failed or unmatched. It read as many bytes from each copy as the
  live run (99.5 and 58.9 GB, against 99.6 and 59.1).
- **Its calls come on time:** 0.4 ms late at p90, 5.2 ms at p99, 8.1 ms at most.
- **The checking pass checked every one of the 9,949 loads that succeeded,** prompt included, and found them whole. Holding each
  load until checked made 2,219 requests wait for room, so that pass isn't timed.
- **Recording costs nothing measurable.** Runs alternating recording off and on: 109.2, 119.0, 114.2 against 109.5, 108.4,
  108.6 ms a token, the same tokens and counters in all six.
- **The serving rank's boundary** was inferred, as planned, and fell where the 3,180 decoding requests begin.

## Order

| | What | Shows |
| ---- | ---- | ---- |
| 1 | Recording in the store, and the replay (built, [measured](#measured-the-replay-against-live-recordings)) | A new real-store baseline from a recording of the reference workload, calibrated against that recording and repeated live runs; a mismatching byte, or none checked, fails a run. Steps 2 and 5 then measure their comparisons with it, paired within the replay; steps 3 and 6 measure tokens a second in the engine |
| 2 | Aligned reads in `Disks` | Every piece's bytes equal the exact read's. Covered: misaligned destinations, zero-length pieces, an end of file inside a block, a short direct read before the piece is covered, direct reads refused at open and at a read, an interrupted read. Adjacent pieces read at once keep guard bytes, and one failing leaves its siblings' bytes. On macOS and Linux |
| 3 | Aligned reads in the engine, per platform | On Apple silicon, the two-host engine: tokens a second against today, alternating runs, with ranges and the decode window; the same token ids. On a Linux host, its own arms: exact buffered, aligned buffered and direct, timed apart. Counters show which path ran |
| 4 | The ordered, streaming writer, and the tool | A copy round-trips through rheon's reader and an independent safetensors reader. Covered: irregular parts with padding, stacked sources, padding-name collisions, a manifest of an unknown version, one missing a declared expert, and one omitting an expert its shards hold. A run killed before publishing leaves no destination, and the next run makes the copy; one killed after publishing leaves it complete, and the next run refuses it as existing. Two runs for one destination at once: the second waits for the lock |
| 5 | Copies that differ in `Disks` | One expert's pieces read through differently laid-out copies; disjoint subsets; slot bytes equal across copies. A structural mismatch fails open; a payload-only change, of the source or the copy, passes open and fails verify |
| 6 | Copies on the serving rank's disks | Tokens a second against step 3, alternating runs, the same token ids. Two newly written copies, one in the checkpoint's own layout and one contiguous and aligned, with the same disks, read order and copies to choose from: they separate a new file's speed from its layout's. Bytes served by each source are reported |

## Tests

- *Same answers:* slot bytes, and the engine's token ids, the same with aligned reads and from every kind of copy.
- The cases in steps 2, 4 and 5 run in CI. Those that need `O_DIRECT` run on Linux, with a file system that takes it and one that
  refuses it.

## Not in this plan

- **Merged reads, larger pieces, per-disk threads or piece sizes:** no consistent gain was measured.
- **Reading only from copies,** leaving the checkpoint unread for experts: it would need a setting, and nothing measured asks for it.
- **Experts used together side by side** ([plan 6](06-loading-experts.md#the-ideas), idea 14): a copy keeps each expert together;
  ordering experts by use goes further and has nothing measured.
- **What a copy leaves room for,** above.

When this plan's steps land, the design's statements that reads skip the cache only on macOS (`design/experts.md`,
`design/crates.md`, `design/ready-made.md`) and that records stay in the checkpoint change with them.
