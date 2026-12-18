# GLM-5's latent attention by shared parts

A step of GLM-5's latent attention layer, with its index, on Metal, three ways: `original`, the backend's whole op before it moved
onto shared parts; `whole`, the same op after the move, with its ranking of a group's rows together again; and `parts`, the layer
composed of the shared parts. The bar for `parts` to replace the whole op: in every case but the timed-only ones, against `original`
and against `whole`, the upper end of the 95% interval of its time over theirs, unrounded, under 1.05. It is met: with the launches
that keep the GPU awake [50 µs long in every arm](#the-bar-with-short-launches-to-keep-the-gpu-awake), every case passes against
both. In the run below, with launches of 500 µs, 18 of the 112 comparisons were over it, in 13 of 56 cases; in 7 of the 18 the
interval straddled 1.05. The first run (2026-12-16), before the changes measured here, had 52 over, in 35 cases. [After the read
launches rows first](#after-the-read-launches-rows-first), every prompt passed, and what was over was single-row decode, whose
times sat on the steps of those launches.

The whole ops were removed after this record; the last revision that has them is `ae13f29`.

## Setup

Measured on an Apple M4 Pro (48 GB), macOS 27.3, on 2026-12-17 (3 h 55 min). `original` is built at `cbca65f`, `whole` and `parts`
at `49a09f2` with the change that brought this record (main's later changes touch no code the step runs): the whole op ranking a
group's latent rows together and placing their picks before their reads, picked reads by a range a row where no row ranks, and the
parts in the whole op's order with Metal's copies by blits. Each has the bench beside this record, built as `bench/glm5-latent.toml`
at `665e5a0` says, its launches that keep the GPU awake of 500 µs (its three-arm recipe at `6a3bb61` gives `original` launches of
any length, and every arm 50 µs); the run's files record each program's SHA-256 (`original`'s engine `e69df0f9…`, the other two's `5e57c4b7…`),
not the code's revision. Made-up weights of GLM-5.3-Flash's sizes (its `config.json` at revision `46a050b`): hidden 4,096, 64 heads,
query and value 256, latent 512, query rank 1,536, index 32 heads × 128, `topk` 2,048 in blocks of 4; stored `bf16` or in MLX's 4
bits, but the index's gate (128 × 4,096), which is `bf16` in both; both arithmetic profiles, Native and Replay. Held caches are in
segments of 4,096 rows with the step's rows in a buffer of their own, but in the [adjacent](#decode-caches-adjacent) cases.

A sample is one step: encoded into one command buffer, committed and waited for on the host, timed on the host's clock. Every engine
keeps the GPU awake, with two launches of about 500 µs always under way on a queue of their own, and 1 GiB of freed memory. Each
case runs six pairs: `parts` against `original`, `parts` against `whole`, `whole` against `original`, and each arm against itself
(A/A controls). A pair is 6 blocks of both its sides, which side goes first drawn for each block, with a 1 s pause before each side;
a side is 20 warm-up samples, then 50 timed, back to back.

Columns of every table: the case's settings; each arm's ms, the median of its 24 block medians in the case; `parts` / `original` and
`parts` / `whole`, the time of `parts` over the other's, the geometric mean of the 6 blocks' ratios of medians with its 95% interval
(Student's t on their logarithms), above 1 slower; the verdict: *Pass* when both upper ends, unrounded, are under 1.05, else which
baselines it is over; and `whole` / `original`, the same ratio for the whole op against itself before the move, not held to the bar.
Ratios are shown rounded to 3 decimals. (The bench's own report judges the same intervals by another threshold, 1/0.95.)

The A/A controls say how far a ratio of equals strays: of 186, the median upper end is 1.007 and the 90th percentile 1.043; 24 reach
outside 0.95 to 1.05.

Answers: before timing, each engine's outputs and cache writes for every set of rows were compared by bytes with `original`'s: equal
in all 62 cases.

## Decode, one row

One sequence, one row a step, at each history: 2,047 and 2,049 bring the sequence to 2,048 and 2,050 places, `topk` and just past
it; 4,096 starts a block of the index. Columns as [above](#setup).

| History | Weights | Profile | `original` | `whole` | `parts` | `parts` / `original` | `parts` / `whole` | Verdict | `whole` / `original` |
| ---- | ---- | ---- | ---- | ---- | ---- | ---- | ---- | ---- | ---- |
| 2,047 | `bf16` | Native | 2.03 | 2.14 | 1.86 | 0.918 (0.908 to 0.928) | 0.819 (0.765 to 0.877) | Pass | 1.056 (0.986 to 1.132) |
| 2,047 | `bf16` | Replay | 1.54 | 1.52 | 1.51 | 0.979 (0.976 to 0.981) | 0.992 (0.986 to 0.999) | Pass | 0.983 (0.977 to 0.988) |
| 2,047 | 4 bits | Native | 1.00 | 1.12 | 1.00 | 1.000 (0.998 to 1.002) | 0.875 (0.797 to 0.961) | Pass | 1.190 (1.056 to 1.341) |
| 2,047 | 4 bits | Replay | 0.76 | 0.74 | 0.73 | 0.956 (0.943 to 0.969) | 0.994 (0.973 to 1.016) | Pass | 0.979 (0.966 to 0.992) |
| 2,049 | `bf16` | Native | 2.50 | 2.26 | 2.38 | 0.952 (0.866 to 1.047) | 1.060 (0.989 to 1.137) | Over `whole` | 0.896 (0.841 to 0.955) |
| 2,049 | `bf16` | Replay | 2.06 | 2.04 | 2.29 | 1.106 (1.031 to 1.186) | 1.106 (1.041 to 1.175) | Over both | 0.986 (0.979 to 0.993) |
| 2,049 | 4 bits | Native | 1.42 | 1.24 | 1.52 | 1.087 (1.028 to 1.150) | 1.263 (1.144 to 1.394) | Over both | 0.814 (0.759 to 0.873) |
| 2,049 | 4 bits | Replay | 1.14 | 1.05 | 1.52 | 1.309 (1.182 to 1.449) | 1.446 (1.421 to 1.471) | Over both | 0.862 (0.793 to 0.938) |
| 4,096 | `bf16` | Native | 2.54 | 2.52 | 2.50 | 0.989 (0.981 to 0.997) | 0.990 (0.981 to 0.999) | Pass | 0.992 (0.983 to 1.001) |
| 4,096 | `bf16` | Replay | 2.53 | 2.52 | 2.50 | 0.984 (0.961 to 1.008) | 0.994 (0.985 to 1.002) | Pass | 0.998 (0.989 to 1.008) |
| 4,096 | 4 bits | Native | 1.51 | 1.48 | 1.52 | 0.995 (0.979 to 1.012) | 1.034 (1.019 to 1.049) | Pass | 0.985 (0.966 to 1.004) |
| 4,096 | 4 bits | Replay | 1.51 | 1.47 | 1.52 | 1.005 (1.000 to 1.010) | 1.032 (1.021 to 1.042) | Pass | 0.969 (0.961 to 0.976) |
| 32,768 | `bf16` | Native | 3.55 | 3.18 | 2.54 | 0.714 (0.712 to 0.715) | 0.795 (0.759 to 0.833) | Pass | 0.930 (0.884 to 0.979) |
| 32,768 | `bf16` | Replay | 3.56 | 3.04 | 2.47 | 0.689 (0.679 to 0.699) | 0.815 (0.802 to 0.828) | Pass | 0.854 (0.852 to 0.856) |
| 32,768 | 4 bits | Native | 3.03 | 2.01 | 2.01 | 0.663 (0.660 to 0.665) | 0.993 (0.982 to 1.003) | Pass | 0.665 (0.662 to 0.667) |
| 32,768 | 4 bits | Replay | 2.57 | 2.28 | 2.01 | 0.714 (0.610 to 0.835) | 0.900 (0.816 to 0.993) | Pass | 0.854 (0.762 to 0.957) |
| 128,000 | `bf16` | Native | 7.07 | 5.56 | 4.03 | 0.570 (0.569 to 0.571) | 0.725 (0.723 to 0.727) | Pass | 0.784 (0.780 to 0.788) |
| 128,000 | `bf16` | Replay | 6.64 | 5.11 | 3.53 | 0.532 (0.530 to 0.533) | 0.686 (0.670 to 0.702) | Pass | 0.775 (0.770 to 0.780) |
| 128,000 | 4 bits | Native | 6.05 | 5.02 | 3.02 | 0.499 (0.498 to 0.501) | 0.602 (0.601 to 0.603) | Pass | 0.810 (0.782 to 0.839) |
| 128,000 | 4 bits | Replay | 6.01 | 4.53 | 2.68 | 0.454 (0.433 to 0.477) | 0.599 (0.572 to 0.628) | Pass | 0.755 (0.752 to 0.758) |

## Decode, four sequences

Four sequences of one row each, at a history of 32,768 each. Columns as [above](#setup).

| Weights | Profile | `original` | `whole` | `parts` | `parts` / `original` | `parts` / `whole` | Verdict | `whole` / `original` |
| ---- | ---- | ---- | ---- | ---- | ---- | ---- | ---- | ---- |
| `bf16` | Native | 9.67 | 7.03 | 6.95 | 0.706 (0.679 to 0.734) | 0.990 (0.962 to 1.018) | Pass | 0.726 (0.722 to 0.730) |
| `bf16` | Replay | 9.66 | 6.53 | 6.51 | 0.651 (0.622 to 0.682) | 0.999 (0.982 to 1.017) | Pass | 0.679 (0.657 to 0.701) |
| 4 bits | Native | 9.62 | 6.05 | 6.43 | 0.653 (0.639 to 0.667) | 1.046 (1.020 to 1.073) | Over `whole` | 0.630 (0.627 to 0.634) |
| 4 bits | Replay | 8.93 | 6.05 | 5.64 | 0.636 (0.601 to 0.673) | 0.964 (0.934 to 0.994) | Pass | 0.691 (0.671 to 0.712) |

## Prompts

One sequence, a chunk of 16, 17 or 512 rows, after no history and after 32,768 rows. Columns as [above](#setup).

| History | Rows | Weights | Profile | `original` | `whole` | `parts` | `parts` / `original` | `parts` / `whole` | Verdict | `whole` / `original` |
| ---- | ---- | ---- | ---- | ---- | ---- | ---- | ---- | ---- | ---- | ---- |
| 0 | 16 | `bf16` | Native | 2.57 | 2.57 | 2.58 | 1.001 (0.998 to 1.003) | 1.001 (0.999 to 1.002) | Pass | 1.000 (0.999 to 1.002) |
| 0 | 16 | `bf16` | Replay | 2.07 | 2.05 | 2.02 | 0.981 (0.977 to 0.986) | 0.993 (0.988 to 0.997) | Pass | 0.991 (0.985 to 0.997) |
| 0 | 16 | 4 bits | Native | 2.69 | 2.71 | 2.73 | 1.019 (0.996 to 1.043) | 1.007 (0.967 to 1.048) | Pass | 1.000 (0.978 to 1.022) |
| 0 | 16 | 4 bits | Replay | 3.00 | 2.99 | 2.97 | 0.995 (0.992 to 0.999) | 0.997 (0.995 to 0.999) | Pass | 1.003 (0.995 to 1.012) |
| 0 | 17 | `bf16` | Native | 3.77 | 3.76 | 3.76 | 0.997 (0.993 to 1.000) | 1.000 (0.997 to 1.004) | Pass | 0.997 (0.994 to 1.000) |
| 0 | 17 | `bf16` | Replay | 3.19 | 3.16 | 3.14 | 0.985 (0.981 to 0.989) | 0.993 (0.988 to 0.999) | Pass | 0.997 (0.992 to 1.002) |
| 0 | 17 | 4 bits | Native | 3.11 | 3.11 | 3.11 | 0.999 (0.997 to 1.001) | 1.000 (0.997 to 1.003) | Pass | 1.000 (0.997 to 1.004) |
| 0 | 17 | 4 bits | Replay | 3.22 | 3.23 | 3.21 | 0.992 (0.985 to 1.000) | 0.993 (0.987 to 0.998) | Pass | 0.997 (0.991 to 1.004) |
| 0 | 512 | `bf16` | Native | 73.7 | 72.9 | 71.3 | 0.965 (0.959 to 0.972) | 0.975 (0.969 to 0.982) | Pass | 0.987 (0.978 to 0.995) |
| 0 | 512 | `bf16` | Replay | 66.8 | 66.8 | 66.7 | 1.002 (0.995 to 1.010) | 0.994 (0.984 to 1.003) | Pass | 0.998 (0.978 to 1.018) |
| 0 | 512 | 4 bits | Native | 81.6 | 81.3 | 79.7 | 0.976 (0.974 to 0.979) | 0.979 (0.974 to 0.983) | Pass | 0.995 (0.994 to 0.997) |
| 0 | 512 | 4 bits | Replay | 95.7 | 95.8 | 95.1 | 0.994 (0.992 to 0.997) | 0.991 (0.989 to 0.994) | Pass | 1.001 (0.998 to 1.003) |
| 32,768 | 16 | `bf16` | Native | 9.79 | 8.58 | 9.54 | 0.968 (0.950 to 0.987) | 1.111 (1.109 to 1.114) | Over `whole` | 0.872 (0.862 to 0.882) |
| 32,768 | 16 | `bf16` | Replay | 18.2 | 11.2 | 7.75 | 0.428 (0.423 to 0.433) | 0.693 (0.690 to 0.695) | Pass | 0.623 (0.610 to 0.637) |
| 32,768 | 16 | 4 bits | Native | 10.1 | 8.73 | 9.80 | 0.967 (0.961 to 0.972) | 1.132 (1.103 to 1.162) | Over `whole` | 0.864 (0.862 to 0.866) |
| 32,768 | 16 | 4 bits | Replay | 19.1 | 12.1 | 8.70 | 0.461 (0.446 to 0.476) | 0.716 (0.715 to 0.716) | Pass | 0.642 (0.620 to 0.663) |
| 32,768 | 17 | `bf16` | Native | 11.5 | 10.2 | 11.0 | 0.967 (0.943 to 0.992) | 1.081 (1.073 to 1.088) | Over `whole` | 0.889 (0.881 to 0.897) |
| 32,768 | 17 | `bf16` | Replay | 10.5 | 9.16 | 7.01 | 0.665 (0.664 to 0.667) | 0.765 (0.762 to 0.768) | Pass | 0.872 (0.866 to 0.878) |
| 32,768 | 17 | 4 bits | Native | 11.1 | 9.56 | 10.5 | 0.944 (0.939 to 0.948) | 1.119 (1.076 to 1.165) | Over `whole` | 0.858 (0.856 to 0.860) |
| 32,768 | 17 | 4 bits | Replay | 10.6 | 9.21 | 7.08 | 0.669 (0.667 to 0.671) | 0.770 (0.764 to 0.777) | Pass | 0.872 (0.871 to 0.874) |
| 32,768 | 512 | `bf16` | Native | 253 | 235 | 333 | 1.320 (1.318 to 1.322) | 1.427 (1.424 to 1.429) | Over both | 0.924 (0.922 to 0.927) |
| 32,768 | 512 | `bf16` | Replay | 245 | 214 | 163 | 0.664 (0.659 to 0.668) | 0.760 (0.757 to 0.764) | Pass | 0.872 (0.864 to 0.881) |
| 32,768 | 512 | 4 bits | Native | 260 | 243 | 341 | 1.311 (1.309 to 1.313) | 1.407 (1.405 to 1.408) | Over both | 0.932 (0.931 to 0.934) |
| 32,768 | 512 | 4 bits | Replay | 274 | 244 | 191 | 0.699 (0.697 to 0.702) | 0.784 (0.780 to 0.789) | Pass | 0.892 (0.887 to 0.896) |

## Decode, caches adjacent

One row of one sequence with each cache in one memory and the step's rows right behind it, as Metal's growing caches are, so that no
arm copies the history. Columns as [above](#setup).

| History | Weights | Profile | `original` | `whole` | `parts` | `parts` / `original` | `parts` / `whole` | Verdict | `whole` / `original` |
| ---- | ---- | ---- | ---- | ---- | ---- | ---- | ---- | ---- | ---- |
| 32,768 | `bf16` | Native | 2.53 | 2.06 | 2.16 | 0.879 (0.816 to 0.948) | 1.058 (0.985 to 1.136) | Over `whole` | 0.816 (0.813 to 0.819) |
| 32,768 | `bf16` | Replay | 2.09 | 2.12 | 2.04 | 0.980 (0.973 to 0.987) | 0.972 (0.962 to 0.982) | Pass | 1.032 (0.996 to 1.068) |
| 32,768 | 4 bits | Native | 1.51 | 2.01 | 1.50 | 0.998 (0.996 to 1.000) | 0.749 (0.746 to 0.752) | Pass | 1.306 (1.231 to 1.386) |
| 32,768 | 4 bits | Replay | 1.49 | 1.51 | 1.39 | 0.915 (0.838 to 0.999) | 0.941 (0.905 to 0.978) | Pass | 1.020 (1.008 to 1.032) |
| 128,000 | `bf16` | Native | 2.56 | 3.04 | 2.60 | 1.047 (0.992 to 1.104) | 0.852 (0.847 to 0.858) | Over `original` | 1.183 (1.174 to 1.193) |
| 128,000 | `bf16` | Replay | 2.48 | 2.55 | 2.41 | 0.947 (0.897 to 1.001) | 0.930 (0.871 to 0.993) | Pass | 1.020 (1.008 to 1.033) |
| 128,000 | 4 bits | Native | 2.02 | 2.52 | 2.00 | 0.991 (0.987 to 0.995) | 0.796 (0.795 to 0.797) | Pass | 1.242 (1.239 to 1.246) |
| 128,000 | 4 bits | Replay | 1.51 | 2.06 | 1.56 | 1.029 (1.011 to 1.046) | 0.751 (0.746 to 0.757) | Pass | 1.378 (1.362 to 1.395) |

## Timed only

Not held to the bar, and given no verdict; other columns as [above](#setup). `tokens-decode1`: one row of one sequence at a history
of 32,768, picked in blocks of 1 (2,048 picks).

| Weights | Profile | `original` | `whole` | `parts` | `parts` / `original` | `parts` / `whole` | `whole` / `original` |
| ---- | ---- | ---- | ---- | ---- | ---- | ---- | ---- |
| `bf16` | Native | 4.08 | 4.04 | 3.04 | 0.747 (0.743 to 0.750) | 0.752 (0.749 to 0.755) | 0.985 (0.975 to 0.994) |
| `bf16` | Replay | 3.56 | 3.55 | 2.60 | 0.729 (0.719 to 0.740) | 0.730 (0.719 to 0.741) | 1.000 (0.997 to 1.004) |
| 4 bits | Native | 3.37 | 3.03 | 2.51 | 0.759 (0.716 to 0.806) | 0.827 (0.823 to 0.832) | 0.899 (0.862 to 0.938) |
| 4 bits | Replay | 3.01 | 2.59 | 2.01 | 0.666 (0.665 to 0.668) | 0.785 (0.773 to 0.797) | 0.881 (0.825 to 0.941) |

`mixed-prompt16`: a Replay chunk of 16 rows after a history of 2,040, whose first 8 read every place and round in stages and the
rest once.

| Weights | `original` | `whole` | `parts` | `parts` / `original` | `parts` / `whole` | `whole` / `original` |
| ---- | ---- | ---- | ---- | ---- | ---- | ---- |
| `bf16` | 7.60 | 9.21 | 4.71 | 0.629 (0.623 to 0.635) | 0.520 (0.508 to 0.532) | 1.209 (1.194 to 1.224) |
| 4 bits | 8.58 | 10.1 | 5.60 | 0.655 (0.652 to 0.657) | 0.561 (0.542 to 0.581) | 1.177 (1.140 to 1.215) |

## What it shows

- **After these changes the whole op's slowdown on long prompts in Native is gone:** after 32,768 rows `whole` takes 0.86 to 0.93 of
  `original`'s time (in the first run 2.0 to 2.5 times, 16 rows 20.8 ms against 9.72). On segmented decode at 32,768 and 128,000,
  four sequences and every prompt after 32,768 rows, `whole` / `original` is 0.62 to 0.93; after no history, 0.99 to 1.00.
- **`whole` is slower than `original` on adjacent caches and the mixed chunk,** 1.18 to 1.38 in four of the eight adjacent cases and
  1.18 to 1.21 on `mixed-prompt16`. The first run's medians, before these changes, give the same ratios within noise (adjacent 0.81
  to 1.38, mixed 1.17 to 1.21): the slowdown predates them. With launches of 50 µs it is
  [gone](#the-bar-with-short-launches-to-keep-the-gpu-awake). `parts` doesn't have it: 0.88 to 1.05 of
  `original` on adjacent caches.
- **Where `parts` gained:** segmented decode at 128,000 takes 0.45 to 0.57 of `original`'s time and 0.60 to 0.73 of `whole`'s (in
  the first run 0.76 to 0.86, and level with or up to 8% behind `whole`); blocks of 1, 0.67 to 0.76 of `original`'s (was 1.12 to
  1.17). Prompts after no history pass in both profiles (Replay was 5 to 15% slower), and so does decode at 2,047 and 4,096.
- **Over the bar at 500 µs:** decode at 2,049, where the row ranks, `parts` / `whole` 1.06 to 1.45 and `parts` / `original` 0.95 to
  1.31; 512-row Native prompts after 32,768, 1.31 to 1.32 of `original`'s time and 1.41 to 1.43 of `whole`'s; 16- and 17-row Native
  prompts after 32,768, 1.08 to 1.13 of the now faster `whole`'s (0.94 to 0.97 of `original`'s); and three whose intervals straddle
  1.05: four sequences, 4 bits, Native, against `whole` (1.046), adjacent at 32,768, `bf16`, Native, against `whole` (1.058), and
  adjacent at 128,000, `bf16`, Native, against `original` (1.047).
- **Why long prompts lost, measured:** GPU time per step (the bench's `times` flag) at 512 rows after 32,768, Native: `whole` 234
  ms, `parts` 324 ms, the host's phases under 2 ms in both. With each launch committed and waited for alone, `parts` does less work
  than `whole` (327 against 371 ms in all; the latent read, `attend_once`, 168 ms in one launch against 214 ms in 512 of one row),
  and its step is about that sum: running it without the concurrent encoder costs it 1.7 ms. `whole` gets 170 ms back from its
  concurrent encoder, mostly by running 16 single-row reads at once; a barrier forced between its scoring and its reads costs it
  about 10 ms. `parts`' one read has its threadgroups heads first. Launched rows first, it gives the same bytes and its step takes
  236.7 ms of GPU time against `whole`'s 234.2 (4 bits, wall time: 242.5 against 241.0). Raw results:
  `glm5-latent-times-2026-12-17`, `glm5-latent-trace-2026-12-17`.
- **Decode's samples are multimodal because of the launches that keep the GPU awake:** with them, a block's samples sit on steps
  about 0.5 ms apart (near 1.0, 1.5, 2.0 and 2.5 ms), their launches' length, and GPU time has the same steps. At 2,049, 4 bits,
  Replay, 97% of `parts`' samples are within 0.125 ms of 1.50 ms and 71% of `whole`'s within 0.125 ms of 1.00, a ratio of 1.46.
  Without them (the same binaries, both engines without `awake`), there are no such steps: at 2,047 and 2,049 with `bf16`, `parts` /
  `whole` is 0.97 to 1.00, intervals within 0.93 to 1.03; with 4 bits 0.83 to 0.96, intervals from 0.61 to 1.19, which settles
  nothing. What in the GPU makes the steps isn't known. Raw results: `glm5-latent-asleep-2026-12-17`.

Not measured yet: CUDA; a whole model.

## After the read launches rows first

Metal's latent read then launches its threadgroups rows first (`[rows, heads]`), the same bytes. The failing cases of the run above,
and others, timed again on the same host on 2026-12-17 (40 min), built at `6ae1541` with the change (`whole` and `parts`' engine
`2d095769…`), as [above](#setup) but with three pairs: `parts` against `original`, against `whole`, and against itself. Columns: the
case; `parts` / `original` and `parts` / `whole` as above; the verdict.

| Case | History | Weights | Profile | `parts` / `original` | `parts` / `whole` | Verdict |
| ---- | ---- | ---- | ---- | ---- | ---- | ---- |
| Decode, one row | 2,049 | 4 bits | Native | 1.082 (1.024 to 1.143) | 1.257 (1.092 to 1.447) | Over both |
| Decode, one row | 2,049 | 4 bits | Replay | 1.375 (1.336 to 1.415) | 1.462 (1.449 to 1.475) | Over both |
| Decode, one row | 2,049 | `bf16` | Native | 0.892 (0.829 to 0.959) | 0.948 (0.890 to 1.010) | Pass |
| Decode, one row | 2,049 | `bf16` | Replay | 1.090 (1.023 to 1.161) | 1.067 (1.007 to 1.131) | Over both |
| Decode, one row | 128,000 | 4 bits | Native | 0.500 (0.499 to 0.500) | 0.600 (0.598 to 0.602) | Pass |
| Decode, one row | 128,000 | 4 bits | Replay | 0.424 (0.422 to 0.425) | 0.557 (0.555 to 0.560) | Pass |
| Decode, one row | 128,000 | `bf16` | Native | 0.570 (0.570 to 0.571) | 0.726 (0.724 to 0.727) | Pass |
| Decode, one row | 128,000 | `bf16` | Replay | 0.533 (0.532 to 0.534) | 0.697 (0.695 to 0.699) | Pass |
| Decode, four sequences | 32,768 | 4 bits | Native | 0.629 (0.627 to 0.630) | 1.000 (0.998 to 1.003) | Pass |
| Decode, four sequences | 32,768 | `bf16` | Native | 0.713 (0.680 to 0.748) | 0.969 (0.933 to 1.006) | Pass |
| Decode, caches adjacent | 32,768 | 4 bits | Native | 0.998 (0.997 to 1.000) | 0.747 (0.745 to 0.749) | Pass |
| Decode, caches adjacent | 32,768 | `bf16` | Native | 0.927 (0.859 to 1.001) | 1.138 (1.036 to 1.251) | Over `whole` |
| Decode, caches adjacent | 128,000 | 4 bits | Native | 0.994 (0.990 to 0.997) | 0.796 (0.795 to 0.797) | Pass |
| Decode, caches adjacent | 128,000 | `bf16` | Native | 0.997 (0.974 to 1.020) | 0.851 (0.846 to 0.855) | Pass |
| Prompt, 16 rows | 32,768 | 4 bits | Native | 0.863 (0.858 to 0.868) | 0.995 (0.990 to 1.001) | Pass |
| Prompt, 16 rows | 32,768 | `bf16` | Native | 0.848 (0.845 to 0.850) | 0.964 (0.962 to 0.966) | Pass |
| Prompt, 17 rows | 32,768 | 4 bits | Native | 0.834 (0.830 to 0.838) | 0.977 (0.967 to 0.987) | Pass |
| Prompt, 17 rows | 32,768 | `bf16` | Native | 0.844 (0.841 to 0.847) | 0.963 (0.958 to 0.969) | Pass |
| Prompt, 512 rows | 32,768 | 4 bits | Native | 0.943 (0.942 to 0.943) | 1.004 (1.004 to 1.005) | Pass |
| Prompt, 512 rows | 32,768 | `bf16` | Native | 0.963 (0.930 to 0.998) | 1.007 (1.003 to 1.010) | Pass |

Every prompt passes: 512 rows after 32,768 take 1.004 to 1.007 of `whole`'s time (was 1.41 to 1.43) and 0.94 to 0.96 of `original`'s
(was 1.31 to 1.32), 16 and 17 rows 0.96 to 1.00 of `whole`'s (was 1.08 to 1.13). Over the bar are single-row decode at 2,049 and
adjacent at 32,768 with `bf16`, Native: the cases whose samples sit on the steps of the launches that keep the GPU awake. The A/A
controls: of 20, the median upper end is 1.003; 4 reach outside 0.95 to 1.05. Raw results: `glm5-latent-rowsfirst-2026-12-17`.

## The bar, with short launches to keep the GPU awake

The bar met. The whole run again on the same host on 2026-12-17 (3 h 45 min), every case and pair as [above](#setup), but with the
launches that keep the GPU awake 50 µs long in all three arms (the length now the default, [measured](keep-awake-launch-length.md)).
Built at `6a3bb61` as `bench/glm5-latent.toml` says there, `original` with `original-awake.patch` (`original`'s engine
`d1df2d0c…`, the other two's `f11649fa…`). The bytes of every case were equal, as above. Three comparisons were over the bar,
`parts` / `whole` on single-row decode with 4 bits at 2,047 (Native) and 2,049 (both profiles), estimates 1.009 to 1.034 with
intervals up to 1.08, where `parts` against itself reached 1.081 too. The four single-row 4-bit decode cases at 2,047 and 2,049 were
timed again with 16 blocks, the same binaries, inputs and settings (9 min; `whole` against `parts` and each arm against itself), and
their rows (¹) give that run's `parts` / `whole`, estimate and interval. Pooled with the 6-block run, the three misses' upper ends
would be about 1.007 to 1.028. Only those cases were timed again, so the bar holds case by case, not as one 95% claim over the matrix.
Columns: the case; `parts` / `original` and `parts` / `whole` as [above](#setup); the verdict.

| Case | History | Rows | Weights | Profile | `parts` / `original` | `parts` / `whole` | Verdict |
| ---- | ---- | ---- | ---- | ---- | ---- | ---- | ---- |
| Decode, one row | 2,047 | 1 | `bf16` | Native | 0.977 (0.973 to 0.981) | 1.002 (0.994 to 1.010) | Pass |
| Decode, one row | 2,047 | 1 | `bf16` | Replay | 0.980 (0.978 to 0.983) | 0.998 (0.994 to 1.002) | Pass |
| Decode, one row | 2,047 | 1 | 4 bits | Native | 0.977 (0.940 to 1.016) | 0.979 (0.961 to 0.997) ¹ | Pass |
| Decode, one row | 2,047 | 1 | 4 bits | Replay | 0.964 (0.943 to 0.985) | 1.008 (1.001 to 1.015) ¹ | Pass |
| Decode, one row | 2,049 | 1 | `bf16` | Native | 0.973 (0.969 to 0.977) | 1.003 (0.999 to 1.006) | Pass |
| Decode, one row | 2,049 | 1 | `bf16` | Replay | 0.977 (0.974 to 0.980) | 1.006 (1.001 to 1.011) | Pass |
| Decode, one row | 2,049 | 1 | 4 bits | Native | 0.894 (0.863 to 0.925) | 0.994 (0.974 to 1.015) ¹ | Pass |
| Decode, one row | 2,049 | 1 | 4 bits | Replay | 0.970 (0.942 to 0.999) | 1.006 (0.992 to 1.021) ¹ | Pass |
| Decode, one row | 4,096 | 1 | `bf16` | Native | 0.963 (0.958 to 0.967) | 1.004 (1.002 to 1.006) | Pass |
| Decode, one row | 4,096 | 1 | `bf16` | Replay | 0.958 (0.955 to 0.961) | 1.000 (0.997 to 1.002) | Pass |
| Decode, one row | 4,096 | 1 | 4 bits | Native | 0.910 (0.874 to 0.946) | 1.004 (0.968 to 1.042) | Pass |
| Decode, one row | 4,096 | 1 | 4 bits | Replay | 0.904 (0.878 to 0.930) | 1.013 (0.998 to 1.028) | Pass |
| Decode, one row | 32,768 | 1 | `bf16` | Native | 0.725 (0.724 to 0.727) | 0.856 (0.853 to 0.860) | Pass |
| Decode, one row | 32,768 | 1 | `bf16` | Replay | 0.710 (0.709 to 0.711) | 0.846 (0.845 to 0.848) | Pass |
| Decode, one row | 32,768 | 1 | 4 bits | Native | 0.627 (0.622 to 0.632) | 0.788 (0.785 to 0.791) | Pass |
| Decode, one row | 32,768 | 1 | 4 bits | Replay | 0.607 (0.605 to 0.610) | 0.781 (0.776 to 0.786) | Pass |
| Decode, one row | 128,000 | 1 | `bf16` | Native | 0.536 (0.535 to 0.537) | 0.715 (0.714 to 0.716) | Pass |
| Decode, one row | 128,000 | 1 | `bf16` | Replay | 0.499 (0.499 to 0.500) | 0.691 (0.690 to 0.692) | Pass |
| Decode, one row | 128,000 | 1 | 4 bits | Native | 0.474 (0.472 to 0.475) | 0.663 (0.661 to 0.664) | Pass |
| Decode, one row | 128,000 | 1 | 4 bits | Replay | 0.430 (0.421 to 0.438) | 0.628 (0.623 to 0.633) | Pass |
| Decode, four sequences | 32,768 | 1 | `bf16` | Native | 0.608 (0.606 to 0.609) | 0.779 (0.777 to 0.780) | Pass |
| Decode, four sequences | 32,768 | 1 | `bf16` | Replay | 0.576 (0.575 to 0.577) | 0.761 (0.760 to 0.763) | Pass |
| Decode, four sequences | 32,768 | 1 | 4 bits | Native | 0.566 (0.565 to 0.567) | 0.742 (0.739 to 0.746) | Pass |
| Decode, four sequences | 32,768 | 1 | 4 bits | Replay | 0.544 (0.542 to 0.545) | 0.736 (0.734 to 0.739) | Pass |
| Decode, caches adjacent | 32,768 | 1 | `bf16` | Native | 1.005 (1.002 to 1.008) | 1.004 (1.003 to 1.006) | Pass |
| Decode, caches adjacent | 32,768 | 1 | `bf16` | Replay | 1.002 (0.986 to 1.018) | 1.006 (1.002 to 1.010) | Pass |
| Decode, caches adjacent | 32,768 | 1 | 4 bits | Native | 0.976 (0.932 to 1.023) | 0.998 (0.988 to 1.007) | Pass |
| Decode, caches adjacent | 32,768 | 1 | 4 bits | Replay | 0.990 (0.968 to 1.012) | 1.025 (1.018 to 1.033) | Pass |
| Decode, caches adjacent | 128,000 | 1 | `bf16` | Native | 1.035 (1.032 to 1.037) | 1.011 (1.010 to 1.012) | Pass |
| Decode, caches adjacent | 128,000 | 1 | `bf16` | Replay | 0.995 (0.992 to 0.998) | 1.007 (1.004 to 1.010) | Pass |
| Decode, caches adjacent | 128,000 | 1 | 4 bits | Native | 1.032 (1.028 to 1.035) | 0.996 (0.995 to 0.998) | Pass |
| Decode, caches adjacent | 128,000 | 1 | 4 bits | Replay | 1.001 (0.992 to 1.009) | 1.027 (1.021 to 1.032) | Pass |
| Prompt | 0 | 16 | `bf16` | Native | 0.980 (0.977 to 0.983) | 0.992 (0.988 to 0.995) | Pass |
| Prompt | 0 | 16 | `bf16` | Replay | 0.982 (0.978 to 0.986) | 0.986 (0.982 to 0.990) | Pass |
| Prompt | 0 | 16 | 4 bits | Native | 0.979 (0.978 to 0.981) | 0.976 (0.974 to 0.978) | Pass |
| Prompt | 0 | 16 | 4 bits | Replay | 0.997 (0.995 to 0.999) | 0.999 (0.995 to 1.002) | Pass |
| Prompt | 0 | 17 | `bf16` | Native | 0.989 (0.987 to 0.990) | 0.992 (0.988 to 0.996) | Pass |
| Prompt | 0 | 17 | `bf16` | Replay | 0.986 (0.983 to 0.989) | 0.993 (0.991 to 0.996) | Pass |
| Prompt | 0 | 17 | 4 bits | Native | 0.981 (0.972 to 0.989) | 0.978 (0.977 to 0.980) | Pass |
| Prompt | 0 | 17 | 4 bits | Replay | 0.999 (0.996 to 1.003) | 0.999 (0.997 to 1.000) | Pass |
| Prompt | 0 | 512 | `bf16` | Native | 0.963 (0.962 to 0.965) | 0.971 (0.969 to 0.973) | Pass |
| Prompt | 0 | 512 | `bf16` | Replay | 0.986 (0.981 to 0.991) | 0.994 (0.990 to 0.997) | Pass |
| Prompt | 0 | 512 | 4 bits | Native | 0.967 (0.964 to 0.969) | 0.971 (0.970 to 0.972) | Pass |
| Prompt | 0 | 512 | 4 bits | Replay | 0.995 (0.993 to 0.996) | 0.994 (0.993 to 0.995) | Pass |
| Prompt | 32,768 | 16 | `bf16` | Native | 0.854 (0.853 to 0.856) | 0.963 (0.961 to 0.965) | Pass |
| Prompt | 32,768 | 16 | `bf16` | Replay | 0.628 (0.627 to 0.628) | 0.694 (0.693 to 0.695) | Pass |
| Prompt | 32,768 | 16 | 4 bits | Native | 0.862 (0.861 to 0.864) | 0.966 (0.963 to 0.969) | Pass |
| Prompt | 32,768 | 16 | 4 bits | Replay | 0.667 (0.666 to 0.667) | 0.728 (0.726 to 0.729) | Pass |
| Prompt | 32,768 | 17 | `bf16` | Native | 0.859 (0.856 to 0.862) | 0.954 (0.952 to 0.956) | Pass |
| Prompt | 32,768 | 17 | `bf16` | Replay | 0.655 (0.655 to 0.656) | 0.762 (0.761 to 0.763) | Pass |
| Prompt | 32,768 | 17 | 4 bits | Native | 0.851 (0.848 to 0.853) | 0.951 (0.949 to 0.954) | Pass |
| Prompt | 32,768 | 17 | 4 bits | Replay | 0.663 (0.662 to 0.663) | 0.767 (0.765 to 0.768) | Pass |
| Prompt | 32,768 | 512 | `bf16` | Native | 0.936 (0.935 to 0.936) | 1.010 (1.009 to 1.011) | Pass |
| Prompt | 32,768 | 512 | `bf16` | Replay | 0.661 (0.659 to 0.662) | 0.753 (0.752 to 0.754) | Pass |
| Prompt | 32,768 | 512 | 4 bits | Native | 0.936 (0.936 to 0.937) | 1.008 (1.007 to 1.008) | Pass |
| Prompt | 32,768 | 512 | 4 bits | Replay | 0.693 (0.692 to 0.694) | 0.778 (0.777 to 0.778) | Pass |

- **Every case passes,** against both baselines: `parts` / `whole` is 0.63 to 1.03 by estimate, its highest upper end 1.042
  (decode at 4,096, 4 bits, Native); `parts` / `original` 0.43 to 1.04, its highest upper end 1.037 (adjacent at 128,000, `bf16`,
  Native).
- **Ahead:** segmented decode at 32,768 and 128,000, 0.43 to 0.73 of `original`'s time and 0.63 to 0.86 of `whole`'s; four
  sequences, 0.54 to 0.61 and 0.74 to 0.78; prompts after 32,768, Replay 0.63 to 0.69 and 0.69 to 0.78, Native 0.85 to 0.94 of
  `original`'s and 0.95 to 1.01 of `whole`'s. Level, within 0.89 to 1.04 of both: decode at 2,047 to 4,096, adjacent caches and
  prompts after no history.
- **The whole op's slowdown on adjacent caches and the mixed chunk is gone** at this length: `whole` / `original` 0.97 to 1.04
  on adjacent caches (was up to 1.38) and 0.935 and 0.945 on `mixed-prompt16` (was 1.18 to 1.21).
- **Timed only:** blocks of 1, `parts` / `original` 0.62 to 0.76 and `parts` / `whole` 0.79 to 0.87; `mixed-prompt16`, 0.89
  to 0.91 and 0.95 to 0.96.
- **The A/A controls:** of 186, the median upper end is 1.003 and the 90th percentile 1.011 (1.007 and 1.043 at 500 µs); 9 reach
  outside 0.95 to 1.05. Of the re-time's 8, the highest upper end is 1.038.

Raw results: `glm5-latent-bar-2026-12-17`, `glm5-latent-retime-2026-12-17`.
