# Aligned reads of experts

**What was measured.** Reads of each piece of an expert as whole 4 KiB blocks against reads of the bytes as asked, past the file
cache: first by a program of its own, then in [the replay](../../design/experts.md#recording-and-replay) of the store's
recordings, then in the engine. The workload throughout is **the reference workload** on the two-host GLM-5.3-Flash engine, 4
bits: a 283-token prompt, 128 tokens, guesses on. It [led to](../../design/experts.md#expert-streaming) aligned reads being on on
Apple silicon.

## Before building

A replay of decode on the serving rank of the two-host GLM-5.3-Flash engine, 4 bits (the public MLX conversion: 43 shards whose
headers hash to sha256 `6a121bcd…`), on an Apple silicon host with an internal NVMe disk and an external one in a PCIe enclosure.
The recording is of the reference workload (a 283-token prompt, 128 tokens, guesses on), from a profiling build based on PR #29's
branch (`0338b78`, binary sha256 `017ea2f8…`) with buffered trace events.

**What the replay does.** It holds the expert loads of decode as the store queued them (1,342 needed and 5,091 guessed, over 14.5
s), at their recorded times. For each request it reconstructs the loads that request waited for, as the latest queued load of each
expert it found unloaded: those it issued, and guesses it pulled forward. It runs the store's rules: 12 threads, 512 KiB pieces,
needed loads first, each piece from the less busy copy, past the file cache.

**What that replay leaves out.** Arrival times are fixed, so a faster read doesn't bring the next request sooner. There are no
slot leases, no evictions and no abandoned guesses. The recording's 3,351 experts map onto 600 sampled ones. The program isn't in
this repository; the source that ran the first table's round hashes to sha256 `f1e118a2…`, the second's and the single-disk
figures' to `b94177e2…`.

**How to read the numbers.** Of 3,180 decode requests, 1,370 waited for a load; the latencies are theirs, from the request to its
last expert usable. Each number is the median of three runs, with the range in parentheses, the file cache purged before each.

| Comparison (same round) | Request p50 ms | Request p90 ms |
| ---- | ---- | ---- |
| The checkpoint's shards, read as asked | 3.13 (3.12–3.25) | 6.28 (5.95–6.51) |
| The same shards, each piece read as its enclosing 4 KiB-aligned range, then copied into place | 2.41 (2.39–2.43) | 4.97 (4.34–5.08) |

| Comparison (same round) | Request p50 ms | Request p90 ms |
| ---- | ---- | ---- |
| The checkpoint's shards, read as asked | 3.15 (3.13–3.18) | 5.93 (5.91–5.93) |
| A new copy, each expert's tensors together, unaligned | 2.31 (2.28–2.37) | 4.35 (4.24–4.61) |
| The same new copy, each expert at a 16 KiB boundary | 1.72 (1.59–1.74) | 3.17 (2.95–3.50) |

On one disk at a time (300 experts all needed, read in the order the new copies were written, 512 KiB pieces), from the shards to
the aligned new copy: internal 6.03 (5.93–6.05) → 6.50 (6.46–6.52) GB/s, external 3.21 (3.12–3.23) → 6.23 (6.21–6.29) GB/s.

- **Alignment pays on the same files.** Over-reading to 4 KiB took 23% off the median and 21% off p90.
- **Alignment pays on new files too.** Between the two new copies, written the same way and differing in alignment, it took 25%
  off the median and 27% off p90.
- **New copies carry more than layout.** The new copies are also freshly written, each in a file of its own; in the single-disk
  runs they were read in their write order. The shards are none of that. On the external disk the shards read at 3.2 to 3.5 GB/s
  even with aligned reads, against 6.2 for the new copy. That gap is real; its cause (age, allocation, order) is not measured.
  [Two newly written copies](contiguous-copies.md) measure the layout apart from it, not the gap itself.
- **Fewer reads gave no consistent gain.** On the new copies, merging an expert's small scale and bias tensors, or reading the
  whole expert in 512 KiB pieces (27 reads instead of 30), was within or behind the spread. On the shards only 12% of pairs can
  merge (29.7 reads instead of 30), with no difference.
- **Larger pieces were mixed.** On the shards, 1 MiB pieces were slightly faster (3.10 / 5.38 ms). On new copies, 1 to 4 MiB
  pieces were slower; 4 MiB, tried on new copies only, was slowest.
- **Per-disk tuning didn't clearly win.** Six threads a disk with 512 KiB and 1 MiB pieces tied 12 for all disks at the median and
  was faster at p90 (5.61 ms) on the shards, and slower on the aligned copy. Every other arrangement was slower. So were 24
  threads.

These are reads alone, under fixed arrivals.

## In the replay

Paired within the replay. Each of [three recordings](replay-against-live.md) replayed by the replay's first build (sha256
`08cc51af…`, the checkpoint read as asked) and by one with aligned reads (sha256 `2777710d…`), alternating in ABBA order twice,
four runs of each arm per recording, on the serving rank, the file cache purged before each. Times in ms; p50 and p90 are of
requests that waited; ranges over the four runs.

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

## In the engine

The two-host engine on Apple silicon, each host reading its experts from its own disks: the recording build (sha256 `94a2ed92…`,
reads as asked, built from `e9d9c08` with review changes uncommitted) against one with aligned reads (sha256 `03041676…`, built
from `c835181`, the same tree, with the aligned reads uncommitted), the same build on both hosts in each run. Two sets of eight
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

Not measured: Linux's direct reads, which are built and tested in CI and off until [a host there](https://github.com/cylewitruk/rheon/issues/127)
measures them.
