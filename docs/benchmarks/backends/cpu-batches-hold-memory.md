# The CPU's batches holding their memory

**What was measured.** What it costs the CPU backend that a batch holds the memory its commands use between its waits
([backends](../../design/backends.md#cpu-backend)): batches on `rheon-queue`'s worker, each part granted its buffers before it runs,
against the build before, where each command locked a buffer only while it touched it. The ignored tests of
`crates/rheon-backend-cpu/tests/grants.rs`, in release, run the same on both builds:

- **Small commands:** a batch of 32 additions of 64 `f32` values, into 32 outputs, committed and waited for; 2,000 batches after 200
  not counted.
- **A layer of a token's step:** in `f32`, a norm, a product of 2,048 by 2,048, the residual added, another product and addition;
  300 batches after 20.
- **Queues reading shared buffers:** four queues, each fed by a thread started for the run, commit 50 batches of 8 additions that read
  the same two buffers of 65,536 values and write their own; 30 runs after 3, each run's time including its threads' start and end.

Measured on an Apple M4 Max (64 GB), source `3aee711` (before) and `68ff2b0` (after), three runs a build, builds alternating, at the
lowest priority beside other work (load average 4 to 7). Each case's outputs are read after its timing, not timed: the last run's
outputs were the same bytes in every run of both builds.

**Columns:** the p50 and p95 of each case's time, a batch (a run of all four queues for the last case), over the three runs: their
lowest to highest.

| Case | Before: p50 | Before: p95 | After: p50 | After: p95 |
| ---- | ----: | ----: | ----: | ----: |
| 32 small commands | 10.6 to 12.0 µs | 12.8 to 13.8 µs | 14.1 to 14.4 µs | 15.8 to 17.7 µs |
| A layer of 2,048 | 4.210 to 4.211 ms | 4.23 to 4.24 ms | 4.217 to 4.219 ms | 4.24 to 4.24 ms |
| Four queues reading shared buffers | 10.20 to 10.30 ms | 10.40 to 10.70 ms | 10.39 to 10.46 ms | 10.92 to 11.06 ms |

**Where the small commands' time goes.** Two controls of the after build, alternating with it, three runs each, p50: without taking
the grants, 12.6 to 13.0 µs; also without merging the uses into wanted grants, 11.3 to 11.7 µs; the after build 14.0 to 14.5 µs in
those runs. Of the 3 µs a batch of 32 commands costs, about 1.5 µs is taking and ending the grants (34 buffers, each a memory of its
own), 1.2 µs merging what the commands use, and the rest, recording the uses and running on `rheon-queue`'s worker, within the spread
of the build before.

What it shows: about 0.1 µs a command. A layer's step is 0.2% slower (7 µs of 4.2 ms, every run), batches of many tiny commands
about 30%, and four queues of small reads 1 to 2%. Readers on different queues don't wait for each other: the queues' time rose by
what their commands' grants cost, not by their running one after another. Not measured: a whole model's step on the CPU, and
memories shared by many buffers (rows in place, blocks), whose grants are taken at once. Raw results: the run logs of 2026-12-19,
kept outside the repository.
