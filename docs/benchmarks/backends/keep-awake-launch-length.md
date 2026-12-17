# How long a keep-awake launch takes

`Backend::keep_awake` keeps two launches of one spinning threadgroup under way on a queue of their own, each adjusted to take a
length (`host.awake_launch_us`). A step of the engine may wait for the launch that runs: with launches of 500 µs, GLM-5's latent
layer's single-row decode times sat on steps about 0.5 ms apart
([by parts](latent-attention-by-parts.md)), and without keeping the GPU awake they didn't. Measured here: launches of 500, 100
and 50 µs, on a whole model and on that layer alone. 50 µs is the default since.

Measured on an Apple M4 Pro (48 GB) alone, macOS 27.3, on 2026-12-17, Metal; rheon built at `9db1e11`, where the length is a
setting and 500 µs its default (the runs record no revision; the programs' SHA-256: `rheon` `6241bcdc…`, the bench's `engine`
`7a85f3e6…` and `parts` `3b03da9c…`).

## Qwen4

`rheon run --greedy`, as for [routed experts by spec](../decoder/routed-experts-by-spec.md#speed-and-memory), with
`--set host.awake_launch_us=500`, `100` or `50`. Qwen4-35B-A3B (`Qwen/Qwen4-35B-A3B@849378c8`, `bf16`, its arithmetic `Native`) at its tuning on this host:
24 GiB for experts, read from escaped copies on two disks, an escaped matrix decoded into scratch first in products of 32 rows or
more, its layer that guesses on; the GPU kept awake, as its preset says. Decode: `01-short` (33 ids), 512 tokens, ms a token after
the first eight rounds (the report's `ms_after_8`). Prompt: `02-long` (2,266 ids after a one-token warm-up, `--warm`), 32 tokens,
its seconds (`prompt_s`). The file cache purged before every run.

A trial run at each length first, discarded; then six rounds, each running every length once, the order rotated (500 100 50, 100 50
500, 50 500 100, 500 50 100, 100 500 50, 50 100 500). A length's time is the median of its six runs. A difference is the mean over
rounds of that length's time minus 500 µs's, as a share of 500 µs's median, with its 95% interval (Student's t, 5 degrees of
freedom). Peak memory is the process's peak footprint (`/usr/bin/time -l`'s `peak memory footprint`), the range over six runs.

| Case | Launch | Time | Against 500 µs | Peak memory (GB) |
| ---- | ---- | ---- | ---- | ---- |
| Decode (ms a token) | 500 µs | 46.49 | | 32.66 to 32.67 |
| Decode (ms a token) | 100 µs | 42.81 | −7.86% (−8.35 to −7.38) | 32.66 |
| Decode (ms a token) | 50 µs | 42.43 | −8.63% (−9.18 to −8.08) | 32.66 to 32.67 |
| Prompt (s) | 500 µs | 17.63 | | 33.69 to 33.70 |
| Prompt (s) | 100 µs | 17.55 | −0.39% (−0.83 to +0.04) | 33.69 to 33.70 |
| Prompt (s) | 50 µs | 17.69 | +0.31% (−0.25 to +0.86) | 33.69 |

Answers: the same ids in every run of a case, trial runs included, and the same guesses checked and right (239 of 271 in decode, 14
of 17 in the prompt's 32 tokens). Every run asked its disks for the same experts' bytes: 63.11 GB in decode, 79.04 GB in the prompt.

50 µs against 100 µs, by the same rounds: decode −0.357 ms a token (−0.569 to −0.145), the prompt +0.123 s (+0.031 to +0.216).

## GLM-5's latent layer

A single-row decode step of GLM-5's latent attention layer with its index, by the backend's whole op (`whole`) and by shared parts
(`parts`), at histories 2,047 and 2,049: `decode1`'s cases of [latent attention by parts](latent-attention-by-parts.md#setup), made-up
weights of GLM-5.3-Flash's sizes, `bf16` and MLX's 4 bits, both arithmetic profiles, caches in segments of 4,096 rows, 1 GiB of
freed memory kept. `bench/glm5-latent-awake.toml` at `db41978` says how. Each engine keeps the GPU awake with launches of its length
(`awake=500`, `100`, `50`). Six paired blocks a comparison, three with each engine first in a random order, 1 s to settle; 20
warm-up and 50 timed samples a block. A ratio is the second engine's time over the first's, by each block's medians: the geometric
mean over blocks, with its 95% interval. `parts` / `whole` is that ratio at one length; A/A is `parts` at 50 µs against itself; 50 /
500 is `parts` at 50 µs over `parts` at 500 µs. The last two columns, in ms at 500 µs → 50 µs, are the median of an engine's block
medians over every comparison it ran in: 6 blocks for `whole`, 12 for `parts` at 500 µs, 24 for `parts` at 50 µs.

| History, weights, profile | `parts` / `whole`, 500 µs | 100 µs | 50 µs | A/A, 50 µs | `parts` 50 / 500 µs | `parts`, ms, 500 → 50 µs | `whole`, ms, 500 → 50 µs |
| ---- | ---- | ---- | ---- | ---- | ---- | ---- | ---- |
| 2,047, `bf16`, Native | 0.873 (0.776 to 0.982) | 1.002 (0.993 to 1.011) | 1.004 (1.002 to 1.005) | 0.998 (0.990 to 1.007) | 0.856 (0.826 to 0.888) | 1.86 → 1.58 | 2.05 → 1.57 |
| 2,047, 4 bits, Native | 0.913 (0.900 to 0.927) | 0.940 (0.911 to 0.969) | 1.007 (0.981 to 1.033) | 0.977 (0.931 to 1.024) | 0.782 (0.761 to 0.804) | 1.00 → 0.78 | 1.10 → 0.79 |
| 2,047, `bf16`, Replay | 0.995 (0.992 to 0.999) | 0.999 (0.995 to 1.002) | 1.001 (0.991 to 1.010) | 0.999 (0.996 to 1.002) | 0.986 (0.980 to 0.992) | 1.50 → 1.48 | 1.51 → 1.48 |
| 2,047, 4 bits, Replay | 0.998 (0.969 to 1.028) | 1.001 (0.982 to 1.020) | 1.003 (0.986 to 1.020) | 0.995 (0.979 to 1.011) | 0.961 (0.940 to 0.983) | 0.71 → 0.68 | 0.71 → 0.68 |
| 2,049, `bf16`, Native | 0.998 (0.946 to 1.052) | 1.004 (1.002 to 1.006) | 1.000 (0.993 to 1.008) | 1.001 (0.999 to 1.003) | 0.725 (0.683 to 0.770) | 2.18 → 1.67 | 2.14 → 1.66 |
| 2,049, 4 bits, Native | 1.338 (1.297 to 1.381) | 1.035 (1.025 to 1.045) | 0.999 (0.931 to 1.072) | 1.012 (0.946 to 1.082) | 0.581 (0.560 to 0.603) | 1.52 → 0.86 | 1.13 → 0.86 |
| 2,049, `bf16`, Replay | 1.068 (1.014 to 1.125) | 1.008 (0.997 to 1.019) | 1.008 (1.004 to 1.012) | 0.999 (0.995 to 1.003) | 0.782 (0.773 to 0.791) | 2.14 → 1.66 | 2.04 → 1.65 |
| 2,049, 4 bits, Replay | 1.461 (1.456 to 1.465) | 1.028 (0.979 to 1.079) | 0.992 (0.945 to 1.040) | 0.976 (0.937 to 1.016) | 0.570 (0.567 to 0.573) | 1.52 → 0.87 | 1.04 → 0.85 |

Answers: in every case each engine passed the check and gave the bytes of the engines checked before it.

## What it shows

- **Shorter launches are faster where steps wait:** Qwen4's decode is 8.6% faster at 50 µs than at 500 µs, 7.9% at 100; its
  prompts, whose steps are long, are level; its memory is the same.
- **The latent layer's parts are level with the whole op at 50 µs:** within 0.99 to 1.008 of its time in every case, against up to
  1.46 at 500 µs. One interval straddles 1.05 (2,049, 4 bits, Native: 0.931 to 1.072), and that case's A/A is as wide. Both forms are
  faster: `parts` at 50 µs takes 0.57 to 0.99 of its time at 500 µs, Replay at 2,047 least changed.
- **50 µs over 100 µs:** Qwen4's decode is 0.36 ms a token faster at 50 µs, its prompt 0.12 s (0.7%) slower; at 100 µs the parts
  are still behind at 2,049 with 4 bits, Native (1.035, 1.025 to 1.045). No pair compares the latent layer at the two lengths.
  Decode is what keeping the GPU awake is for, so 50 µs is the default.

Not measured: power and the GPU's clock at each length; the spinning thread's CPU time; other chips;
two hosts; GLM-5 as a whole model; lengths under 50 µs. Raw results: `qwen4-awake-length-2026-12-17` and
`glm5-latent-awake-2026-12-17`.
