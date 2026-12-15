# Reading rows of n-gram tables from shards

**What was measured.** The time to read the rows of Qwen4's n-gram tables that a step asks for, straight from the files that hold
them, alone: no model, no experts read beside it, nothing kept in memory (`bench/table.toml`).

Made-up shards in the checkpoint's layout: tables of 256-byte rows, one padded matrix split into 128
files, fully written, each row's bytes a function of its place and the seed; then the checkpoint's own tables, read where its
safetensors files hold them. Reads are as `rheon-experts-ssd`'s: `read_exact_at` on files read past the system's cache (`F_NOCACHE`,
read-ahead off), from a pool of threads, a row resolved to its shard by its place. Files are dropped from the system's cache before a
case, so that pages read by an earlier case or a copy aren't served from memory.

- *Sizes:* tables of 62,500, 1,000,000 and 4,000,000 rows (256 MB to 16 GB in all), then the checkpoint's 16 tables of near
  10,000,000 rows each (their sizes distinct primes, the matrix padded; 41 GB) to confirm. The shards are made once per size and kept
  across engines.
- *Samples:* a decoding row (one draw per table, 16 rows), a check of 4 rows, a prompt chunk of 512 rows (8,192 table rows); places
  drawn evenly from a seed, one trace for every engine. Even draws are a baseline of little locality, not the worst case; popular
  n-grams weren't sampled.
- *Engines:* reads of the row's 256 bytes, or of the 4 and 16 KiB around it aligned to the file's offsets (two where a row crosses
  one); 1, 4 and 16 threads.
- *Reported:* p50 and p95 time until all of a sample's rows are in, table rows a second, the bytes read, and the disk bytes the
  system charges the process (`proc_pid_rusage`, `ri_diskio_bytesread`) per table row. Those are bytes the system counts, not pages or
  the drive's own reads, and are reported as such.

All 60 cases read every byte right (against a plain read of the same place). On an Apple silicon host's internal SSD, the checkpoint's
tables, p50 (p95):

| Engine | A decoding row (16) | A check (64) | A prompt chunk (8,192) | Table rows a second, chunk | Disk bytes charged a table row, chunk |
| ---- | ---- | ---- | ---- | ---- | ---- |
| 256 B, 1 thread | 1.64 ms (1.76) | 6.74 ms | 880 ms | 9,300 | 16,642 |
| 256 B, 4 threads | 0.47 ms (0.52) | 1.81 ms | 231 ms | 35,500 | 16,642 |
| 256 B, 16 threads | 0.25 ms (0.33) | 0.64 ms | 66.7 ms | 122,800 | 16,642 |
| 4 KiB, 16 threads | **0.175 ms (0.21)** | **0.45 ms** | **45.6 ms (46.7)** | **179,600** | 4,357 |
| 16 KiB, 16 threads | 0.25 ms (0.32) | 0.65 ms | 66.7 ms | 122,800 | 16,642 |

- Disk bytes are those the system charged the process, the median of six blocks. On this workload, reads of 256 bytes were charged
  16,642 bytes a table row, as many as reads of 16 KiB, and took as long. Reads of 4 KiB aligned to the file asked for 4,352 bytes a
  row and were charged 4,357; they are the fastest everywhere: 0.684× the time of 256-byte reads for a prompt chunk (0.683 to 0.685),
  and about 0.7× for a decoding row and a check.
- Threads pay until 16 (swept for 256-byte reads only): one thread is 6.5× slower than 16 for a decoding row, 13× for a chunk.
- The working set changes nothing that matters: from 256 MB of made-up tables to the checkpoint's 41 GB, times have no trend with size
  and stay within 17% of each other in every engine (4 KiB, 16 threads: 0.16 to 0.18 ms a decoding row, 45.2 to 45.9 ms a chunk).
- So the engine reads 4 KiB windows from 16 threads ahead of need, the fastest measured here. A decoding row's 16 rows cost about
  0.18 ms if none is in memory, against a whole token's budget of milliseconds; a chunk of 512 prompt rows costs about 46 ms alone.
  How much of that stays visible beside the layers before the n-gram layer, and beside experts read from the same disk, this doesn't
  say.

No chip, memory or revision was noted beyond that; it came with [#23](https://github.com/cylewitruk/rheon/pull/23). What gathers wait
for inside the engine is in [status](../../../docs/status.md#latest-numbers).
