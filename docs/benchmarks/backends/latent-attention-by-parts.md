# GLM-5's latent attention by shared parts

A step of GLM-5's latent attention layer, with its index, on Metal, three ways: `original`, the backend's whole op before it moved
onto shared parts; `whole`, the same op after the move; and `parts`, the layer composed of the shared parts. The bar for `parts` to
replace the whole op: in every case but the timed-only ones, against `original` and against `whole`, the upper end of the 95%
interval of its time over theirs, unrounded, under 1.05. It wasn't met: 52 of the 112 comparisons are over it, in 35 of 56 cases; in
15 of the 52 the interval straddles 1.05, so they fail the bar without showing a slowdown of more than 5%.

## Setup

Measured on an Apple M4 Pro (48 GB), macOS 27.3, on 2026-12-16 (3 h 36 min). `original` is built at `cbca65f`, `whole` and `parts`
at `f63d35f` (the build measured lacked two unrelated earlier changes, Metal's pipeline labels and an export, with the layer's code
the same), each with the bench added beside this record (`bench/glm5-latent.toml` says how); the run's files don't record them, as
the bench then didn't. Made-up weights of GLM-5.3-Flash's sizes (its `config.json` at revision `46a050b`): hidden 4,096, 64 heads,
query and value 256, latent 512, query rank 1,536, index 32 heads × 128, `topk` 2,048 in blocks of 4; stored `bf16` or in MLX's 4
bits, but the index's gate (128 × 4,096), which is `bf16` in both; both arithmetic profiles, Native and Replay. Held caches are in
segments of 4,096 rows with the step's rows in a buffer of their own, but in the [adjacent](#decode-caches-adjacent) cases.

A sample is one step: encoded into one command buffer, committed and waited for on the host, timed on the host's clock. Every engine
keeps the GPU awake, with two launches of about 500 µs always under way on a queue of their own, and 1 GiB of freed memory. Each
case runs five pairs: `parts` against `original`, `parts` against `whole`, and each arm against itself (A/A controls). A pair is 6
blocks of both its sides, which side goes first drawn for each block, with a 1 s pause before each side; a side is 20 warm-up
samples, then 50 timed, back to back.

Columns of every table: the case's settings; each arm's ms, the median of its block medians over every block it ran in the case (18
for `original` and `whole`, 24 for `parts`); `parts` / `original` and `parts` / `whole`, the time of `parts` over the other's, the
geometric mean of the 6 blocks' ratios of medians with its 95% interval (Student's t on their logarithms), above 1 slower; and the
verdict: *Pass* when both upper ends, unrounded, are under 1.05, else which baselines it is over. Ratios are shown rounded to 3
decimals. (The bench's own report judges the same intervals by another threshold, 1/0.95.)

The A/A controls say how far a ratio of equals strays: of 186, the median upper end is 1.004 and the 90th percentile 1.039; 22 reach
outside 0.95 to 1.05.

Answers: before timing, each engine's outputs and cache writes for every set of rows were compared by bytes with `original`'s: equal
in all 62 cases.

## Decode, one row

One sequence, one row a step, at each history: 2,047 and 2,049 bring the sequence to 2,048 and 2,050 places, `topk` and just past
it; 4,096 starts a block of the index. Baselines `original` and `whole`; columns as [above](#setup).

| History | Weights | Profile | `original` | `whole` | `parts` | `parts` / `original` | `parts` / `whole` | Verdict |
| ---- | ---- | ---- | ---- | ---- | ---- | ---- | ---- | ---- |
| 2,047 | `bf16` | Native | 2.03 | 2.44 | 2.22 | 1.094 (1.003 to 1.194) | 0.914 (0.838 to 0.996) | Over `original` |
| 2,047 | `bf16` | Replay | 1.53 | 1.51 | 1.70 | 1.116 (1.113 to 1.120) | 1.128 (1.122 to 1.135) | Over both |
| 2,047 | 4 bits | Native | 1.00 | 1.08 | 1.07 | 1.066 (1.048 to 1.084) | 0.998 (0.947 to 1.051) | Over both |
| 2,047 | 4 bits | Replay | 0.75 | 0.72 | 0.92 | 1.230 (1.210 to 1.250) | 1.263 (1.243 to 1.283) | Over both |
| 2,049 | `bf16` | Native | 2.50 | 2.11 | 2.47 | 0.983 (0.974 to 0.992) | 1.169 (1.160 to 1.178) | Over `whole` |
| 2,049 | `bf16` | Replay | 2.05 | 2.04 | 2.48 | 1.202 (1.187 to 1.217) | 1.216 (1.208 to 1.225) | Over both |
| 2,049 | 4 bits | Native | 1.39 | 1.14 | 1.52 | 1.167 (1.072 to 1.270) | 1.200 (1.033 to 1.393) | Over both |
| 2,049 | 4 bits | Replay | 1.09 | 1.04 | 1.52 | 1.399 (1.364 to 1.436) | 1.441 (1.399 to 1.484) | Over both |
| 4,096 | `bf16` | Native | 2.54 | 2.53 | 2.46 | 0.966 (0.963 to 0.968) | 0.973 (0.963 to 0.982) | Pass |
| 4,096 | `bf16` | Replay | 2.54 | 2.53 | 2.47 | 0.978 (0.965 to 0.992) | 0.982 (0.970 to 0.994) | Pass |
| 4,096 | 4 bits | Native | 1.50 | 1.46 | 2.01 | 1.279 (1.134 to 1.443) | 1.317 (1.160 to 1.494) | Over both |
| 4,096 | 4 bits | Replay | 1.50 | 1.47 | 2.01 | 1.249 (1.105 to 1.412) | 1.260 (1.086 to 1.462) | Over both |
| 32,768 | `bf16` | Native | 3.55 | 3.17 | 3.55 | 0.999 (0.998 to 1.000) | 1.112 (1.068 to 1.157) | Over `whole` |
| 32,768 | `bf16` | Replay | 3.56 | 3.04 | 3.14 | 0.891 (0.855 to 0.929) | 1.070 (1.019 to 1.124) | Over `whole` |
| 32,768 | 4 bits | Native | 3.03 | 2.01 | 2.52 | 0.833 (0.832 to 0.833) | 1.257 (1.256 to 1.259) | Over `whole` |
| 32,768 | 4 bits | Replay | 2.51 | 2.52 | 2.52 | 1.002 (0.994 to 1.010) | 1.001 (1.000 to 1.002) | Pass |
| 128,000 | `bf16` | Native | 7.07 | 5.57 | 6.06 | 0.854 (0.844 to 0.863) | 1.084 (1.079 to 1.089) | Over `whole` |
| 128,000 | `bf16` | Replay | 6.61 | 5.46 | 5.56 | 0.841 (0.838 to 0.843) | 1.027 (0.995 to 1.059) | Over `whole` |
| 128,000 | 4 bits | Native | 6.03 | 5.04 | 5.07 | 0.857 (0.827 to 0.887) | 1.013 (0.995 to 1.032) | Pass |
| 128,000 | 4 bits | Replay | 6.01 | 4.53 | 4.54 | 0.756 (0.754 to 0.758) | 1.003 (1.001 to 1.004) | Pass |

## Decode, four sequences

Four sequences of one row each, at a history of 32,768 each. Baselines and columns as [above](#setup).

| Weights | Profile | `original` | `whole` | `parts` | `parts` / `original` | `parts` / `whole` | Verdict |
| ---- | ---- | ---- | ---- | ---- | ---- | ---- | ---- |
| `bf16` | Native | 9.65 | 7.54 | 8.04 | 0.823 (0.805 to 0.841) | 1.083 (1.055 to 1.111) | Over `whole` |
| `bf16` | Replay | 10.1 | 7.12 | 7.54 | 0.765 (0.745 to 0.786) | 1.040 (1.003 to 1.078) | Over `whole` |
| 4 bits | Native | 9.64 | 6.62 | 7.54 | 0.782 (0.782 to 0.783) | 1.136 (1.106 to 1.166) | Over `whole` |
| 4 bits | Replay | 8.66 | 6.43 | 7.04 | 0.782 (0.743 to 0.823) | 1.101 (1.084 to 1.118) | Over `whole` |

## Prompts

One sequence, a chunk of 16, 17 or 512 rows, after no history and after 32,768 rows. Baselines and columns as [above](#setup).

| History | Rows | Weights | Profile | `original` | `whole` | `parts` | `parts` / `original` | `parts` / `whole` | Verdict |
| ---- | ---- | ---- | ---- | ---- | ---- | ---- | ---- | ---- | ---- |
| 0 | 16 | `bf16` | Native | 2.56 | 2.56 | 2.56 | 1.001 (0.999 to 1.004) | 1.001 (1.000 to 1.003) | Pass |
| 0 | 16 | `bf16` | Replay | 2.05 | 2.03 | 2.22 | 1.087 (1.083 to 1.091) | 1.091 (1.084 to 1.097) | Over both |
| 0 | 16 | 4 bits | Native | 2.65 | 2.65 | 2.73 | 1.038 (1.023 to 1.054) | 1.035 (1.007 to 1.065) | Over both |
| 0 | 16 | 4 bits | Replay | 2.99 | 3.00 | 3.17 | 1.058 (1.054 to 1.063) | 1.059 (1.054 to 1.063) | Over both |
| 0 | 17 | `bf16` | Native | 3.76 | 3.75 | 3.75 | 0.997 (0.995 to 0.999) | 0.998 (0.997 to 1.000) | Pass |
| 0 | 17 | `bf16` | Replay | 3.18 | 3.16 | 3.35 | 1.050 (1.046 to 1.055) | 1.065 (1.053 to 1.077) | Over both |
| 0 | 17 | 4 bits | Native | 3.11 | 3.11 | 3.11 | 1.000 (0.997 to 1.003) | 1.000 (0.999 to 1.001) | Pass |
| 0 | 17 | 4 bits | Replay | 3.22 | 3.22 | 3.42 | 1.062 (1.058 to 1.065) | 1.061 (1.058 to 1.064) | Over both |
| 0 | 512 | `bf16` | Native | 75.5 | 74.8 | 74.5 | 0.986 (0.981 to 0.991) | 0.999 (0.995 to 1.003) | Pass |
| 0 | 512 | `bf16` | Replay | 68.7 | 68.4 | 78.9 | 1.149 (1.141 to 1.157) | 1.151 (1.147 to 1.154) | Over both |
| 0 | 512 | 4 bits | Native | 80.3 | 80.3 | 79.4 | 0.988 (0.988 to 0.989) | 0.990 (0.988 to 0.993) | Pass |
| 0 | 512 | 4 bits | Replay | 95.0 | 95.1 | 105 | 1.110 (1.108 to 1.112) | 1.109 (1.108 to 1.110) | Over both |
| 32,768 | 16 | `bf16` | Native | 9.72 | 20.8 | 10.4 | 1.068 (1.067 to 1.070) | 0.501 (0.495 to 0.508) | Over `original` |
| 32,768 | 16 | `bf16` | Replay | 18.3 | 11.2 | 8.19 | 0.449 (0.448 to 0.450) | 0.730 (0.728 to 0.732) | Pass |
| 32,768 | 16 | 4 bits | Native | 10.0 | 21.5 | 10.7 | 1.069 (1.060 to 1.077) | 0.500 (0.494 to 0.505) | Over `original` |
| 32,768 | 16 | 4 bits | Replay | 19.2 | 12.1 | 9.14 | 0.470 (0.464 to 0.476) | 0.753 (0.750 to 0.755) | Pass |
| 32,768 | 17 | `bf16` | Native | 11.4 | 22.5 | 11.9 | 1.039 (1.035 to 1.044) | 0.530 (0.528 to 0.532) | Pass |
| 32,768 | 17 | `bf16` | Replay | 10.6 | 9.28 | 7.53 | 0.713 (0.711 to 0.715) | 0.813 (0.810 to 0.816) | Pass |
| 32,768 | 17 | 4 bits | Native | 10.9 | 21.8 | 11.4 | 1.034 (1.028 to 1.041) | 0.520 (0.516 to 0.525) | Pass |
| 32,768 | 17 | 4 bits | Replay | 10.6 | 9.28 | 7.56 | 0.715 (0.715 to 0.716) | 0.820 (0.810 to 0.831) | Pass |
| 32,768 | 512 | `bf16` | Native | 252 | 628 | 317 | 1.257 (1.256 to 1.259) | 0.508 (0.501 to 0.514) | Over `original` |
| 32,768 | 512 | `bf16` | Replay | 249 | 220 | 168 | 0.672 (0.666 to 0.678) | 0.761 (0.760 to 0.761) | Pass |
| 32,768 | 512 | 4 bits | Native | 257 | 632 | 309 | 1.201 (1.200 to 1.203) | 0.490 (0.485 to 0.495) | Over `original` |
| 32,768 | 512 | 4 bits | Replay | 275 | 247 | 194 | 0.707 (0.706 to 0.707) | 0.784 (0.780 to 0.789) | Pass |

## Decode, caches adjacent

One row of one sequence with each cache in one memory and the step's rows right behind it, as Metal's growing caches are, so that no
arm copies the history. Baselines and columns as [above](#setup).

| History | Weights | Profile | `original` | `whole` | `parts` | `parts` / `original` | `parts` / `whole` | Verdict |
| ---- | ---- | ---- | ---- | ---- | ---- | ---- | ---- | ---- |
| 32,768 | `bf16` | Native | 2.54 | 2.05 | 2.52 | 1.024 (0.944 to 1.111) | 1.230 (1.223 to 1.237) | Over both |
| 32,768 | `bf16` | Replay | 2.09 | 2.12 | 2.05 | 0.983 (0.971 to 0.994) | 0.973 (0.961 to 0.985) | Pass |
| 32,768 | 4 bits | Native | 1.51 | 2.01 | 1.50 | 1.000 (0.998 to 1.001) | 0.747 (0.746 to 0.748) | Pass |
| 32,768 | 4 bits | Replay | 1.47 | 1.51 | 1.51 | 1.063 (0.956 to 1.183) | 1.007 (0.986 to 1.028) | Over `original` |
| 128,000 | `bf16` | Native | 2.58 | 3.03 | 3.04 | 1.170 (1.149 to 1.191) | 1.005 (1.000 to 1.011) | Over `original` |
| 128,000 | `bf16` | Replay | 2.46 | 2.53 | 2.54 | 1.057 (1.001 to 1.116) | 1.033 (0.960 to 1.111) | Over both |
| 128,000 | 4 bits | Native | 2.02 | 2.52 | 2.01 | 0.994 (0.990 to 0.998) | 0.829 (0.752 to 0.913) | Pass |
| 128,000 | 4 bits | Replay | 1.50 | 2.07 | 1.57 | 1.042 (1.029 to 1.055) | 0.754 (0.749 to 0.759) | Over `original` |

## Timed only

Not held to the bar, and given no verdict; baselines and other columns as [above](#setup). `tokens-decode1`: one row of one sequence
at a history of 32,768, picked in blocks of 1 (2,048 picks).

| Weights | Profile | `original` | `whole` | `parts` | `parts` / `original` | `parts` / `whole` |
| ---- | ---- | ---- | ---- | ---- | ---- | ---- |
| `bf16` | Native | 4.07 | 4.05 | 4.55 | 1.118 (1.114 to 1.123) | 1.123 (1.121 to 1.125) |
| `bf16` | Replay | 3.56 | 3.55 | 4.06 | 1.140 (1.139 to 1.142) | 1.148 (1.141 to 1.154) |
| 4 bits | Native | 3.10 | 3.03 | 3.53 | 1.139 (1.137 to 1.141) | 1.168 (1.166 to 1.170) |
| 4 bits | Replay | 3.02 | 3.02 | 3.53 | 1.168 (1.167 to 1.169) | 1.167 (1.165 to 1.169) |

`mixed-prompt16`: a Replay chunk of 16 rows after a history of 2,040, whose first 8 read every place and round in stages and the
rest once.

| Weights | `original` | `whole` | `parts` | `parts` / `original` | `parts` / `whole` |
| ---- | ---- | ---- | ---- | ---- | ---- |
| `bf16` | 7.59 | 9.21 | 4.99 | 0.657 (0.654 to 0.660) | 0.535 (0.522 to 0.549) |
| 4 bits | 8.60 | 10.0 | 5.93 | 0.690 (0.688 to 0.691) | 0.597 (0.582 to 0.611) |

## What it shows

- **Where `parts` is ahead:** of `original`, at long histories and with several sequences. Decode at 128,000 with segmented caches
  takes 0.76 to 0.86 of `original`'s time (against `whole` it is level, or 3 to 8% slower with `bf16`), four sequences 0.77 to 0.82,
  prompts after 32,768 in Replay 0.45 to 0.72 (and 0.73 to 0.82 of `whole`'s), the mixed chunk 0.66 to 0.69.
- **`whole` is slower than before on long prompts in Native:** after 32,768 rows, chunks of 16 to 512 rows take 2.0 to 2.5 times
  `original`'s (16 rows 9.72 to 20.8 ms, 512 rows 252 to 628 ms). From reading the code, not measured:
  [#206](https://github.com/cylewitruk/rheon/pull/206) and [#207](https://github.com/cylewitruk/rheon/pull/207) made a group's
  ranking and reads run one row at a time; a fix is in review. `parts` there is 3 to 26% slower than `original`, not traced yet.
- **Prompts after no history in Replay:** `parts` is 5 to 15% slower than both, 11 to 15% at 512 rows. From reading the code, not
  measured: rows that don't rank still write and gather picks; a range form of the shared picked read, for steps where no row ranks,
  is in review. Whether the 16- and 17-row cases have the same cause isn't checked.
- **Decode isn't explained yet:** at histories 2,047 to 4,096 `parts` is up to 44% slower, more with 4 bits; at 32,768 and beyond it
  is 3 to 26% slower than `whole` in several cases; with blocks of 1, 12 to 17% slower than both. Decode's samples fall on steps
  about 0.5 ms apart (1.5, 2.0, 2.5, 3.0 ms): they are multimodal, and block medians switch between the modes. At 4,096, 4 bits,
  Native, `parts`' block medians are 1.52 to 1.72 ms in 10 blocks and 2.00 to 2.02 ms in 14. A decode ratio is often one step, and
  arms swap places between similar cases (adjacent caches at 32,768, 4 bits, Native: `whole` 2.01 ms, the others 1.50). A
  hypothesis, not tested: what keeps the GPU awake runs launches of about 500 µs on another queue, and a step may wait for one of
  them to end; an engine without `awake` is the control.

Not measured yet: the arms after the two fixes in review; decode with the GPU not kept awake; launches, GPU time and the host's
phases around it (the bench's `times` flag, off here); CUDA; a whole model. Raw results: `glm5-latent-2026-12-16`.
