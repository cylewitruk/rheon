# Where decode's time goes

Qwen4-35B-A3B `bf16` decoding on an Apple M4 Pro (48 GB), on `main` at `a1e5fa9`: from every command buffer's GPU times, the time a
token spends inside the engine's command buffers and idle before them, its launches and buffers; then what a launch costs on that
GPU alone (`launch_cost`). Diagnostic runs, one an arm: no comparative verdict. Status gave earlier figures of this with no record.

## A token's buffers

**Test.** `rheon run` at `a1e5fa9` (sha256 `95a12535…`) with `--set host.gpu_times=FILE`, which writes each command buffer's
commit, its GPU start and end, its launches, and what it waited for before it could run (`waited`). The setup of E0 and E1 in
[`bf16` streamed and 4 bits held](../../../crates/rheon-arch-qwen4/docs/streamed-and-held-on-one-host.md): Qwen4-35B-A3B
(`Qwen/Qwen4-35B-A3B@849378c8`) from escaped copies on two disks, `store.gib=24`, the preset `qwen4`, `01-short.qwen4.tok` (33 ids),
512 greedy tokens; one run with the layer that guesses on, one with it off. One Apple M4 Pro (48 GB), nothing else running, the
file cache purged first.

**Method.** A window of N × `ms_after_8` (N = 128 or 400) ending at the last buffer's end, standing in for the last N tokens'
time, over the queue that runs the step (the keep-awake launches aren't traced); per token is per N. Per token: the time with a
buffer on the GPU, launches, buffers and of them those that waited, and the GPU's idle gaps before each buffer, split by whether
that buffer waited (its `waited` list not empty: work not done yet when the host reached it, such as experts still being read or
n-gram rows) or not.

**Baseline.** Status's earlier figures, guessing on, over a window of 400 tokens' time: 53.4 ms a token, 25.4 in buffers (1,505 launches in 23
buffers), 24.7 idle before buffers that waited and 3.3 before others; guessing off 68.3 ms, 37.0 in buffers, 25.5 and 5.8. Their
build and trace aren't kept, so the launch count may count another unit.

**Columns.** After 8: `ms_after_8`, ms a token. In buffers: ms a token with a buffer on the GPU. Launches and buffers: a token's.
Idle before waiting buffers, before others: ms a token. Busy: in buffers over the window. Window: N × after 8.

| Run | After 8, ms a token | Window | In buffers, ms | Launches | Buffers (waiting) | Idle before waiting buffers, ms | Idle before others, ms | Busy |
| ---- | ---- | ---- | ---- | ---- | ---- | ---- | ---- | ---- |
| Guessing on | 40.01 | 128 | 25.84 | 749 | 24.7 (8.7) | 9.56 | 4.61 | 64.6% |
| Guessing on | 40.01 | 400 | 25.18 | 730 | 24.0 (8.9) | 10.43 | 4.41 | 62.9% |
| Guessing off | 50.94 | 128 | 35.23 | 1,340 | 44.2 (9.4) | 8.93 | 6.78 | 69.2% |
| Guessing off | 50.94 | 400 | 34.40 | 1,308 | 43.2 (9.9) | 9.93 | 6.61 | 67.5% |

Both runs give the ids of the untraced runs (`ffef6a8d`), 239 of 271 guesses right with guessing on, and their times are within 1%
of the untraced medians (40.01 against 39.86, 50.94 against 50.54 ms a token); one run each, so tracing's cost isn't measured.
Peak 32.6 and 32.2 GB.

A token's launches with guessing on (window 128): `gemv` 211; `gated_norm`, `gated_low` and `gated_up` 46 each;
`gemv_listed_escaped`, `swiglu` and `gated_inject` 45 each; `unary` 29; `embed_dense` 24; `combine`, `scale_rows` and `add` 22
each. A buffer starts on the GPU a median of 17 µs after its commit; the median gap between buffers is 202 µs on, 167 µs off.

## A launch's cost

Metal's ignored test `launch_cost` (`crates/rheon-backend-metal/src/base.rs`, its library's test binary built at `a1e5fa9`, sha256
`eac19aa0…`), alone on the same host: one command buffer of N `gemv` launches of one row, 32 × 32 `bf16`, each launch reading the
one before (a barrier between) or none doing so; medians of 30 rounds after 5. GPU time is the buffer's time on the GPU, and its
share a launch; commit to done is the host's wait from commit to completion.

| Launches | Chained: GPU µs (a launch) | Chained: commit to done, µs | Independent: GPU µs (a launch) | Independent: commit to done, µs |
| ---- | ---- | ---- | ---- | ---- |
| 1 | 11.5 (11.50) | 119.8 | 3.3 (3.33) | 130.1 |
| 10 | 70.6 (7.06) | 188.9 | 3.7 (0.37) | 131.7 |
| 100 | 685.2 (6.85) | 868.2 | 16.3 (0.16) | 207.3 |
| 1,000 | 3,010.0 (3.01) | 3,554.3 | 254.7 (0.25) | 3,853.6 |

## What it shows

- **With guessing on, a token spends about 26 ms in buffers and 14 idle.** Over the window of 400, the time in buffers is level
  with the earlier 25.4 (25.2), and the idle time before buffers that waited fell from 24.7 to 10.4 ms. What idle remains splits
  about 2 : 1 between buffers that waited (mostly for reads) and the others (the host's own gaps).
- **Guessing off takes 1.8 times the buffers and launches a token** (one token a step instead of about 1.9) and 35 ms in buffers;
  its idle time is about the same as with guessing on (about 16 ms), more of it before buffers that didn't wait.
- **Among 10 to 1,000 launches, one that reads the one before costs about 3 to 7 µs of GPU time, an independent one 0.2 to 0.4
  µs,** and a buffer's commit to done at least about 120 µs. Its kept output holds these medians only. At about 750 launches a token, most of them dependent, launches plausibly cost a few of the
  26 ms in buffers; not isolated here.

Not measured yet: the time in buffers by layer, the same on GLM-5.3-Flash or DeepSeek-V4.1, and launches fused against apart on
this path. Raw results: `remeasure-2026-12-20/prof`.
