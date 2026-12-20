# `bf16` streamed and 4 bits held, on one host

Qwen4-35B-A3B through `rheon run` on an Apple M4 Pro (48 GB) alone, on `main` at `a1e5fa9`: its `bf16` experts read from escaped
copies on two disks, against its 4-bit experts all held, each with its layer that guesses off and on; decode, prompt and peak
memory. It replaces the table [status](../../../docs/status.md#latest-numbers) gave for this host, which came from builds before
escaped experts and shared reads.

## What was measured

**Test.** `rheon run --role alone` at `a1e5fa9` (sha256 `95a12535…`), Qwen4-35B-A3B (`Qwen/Qwen4-35B-A3B@849378c8`), arithmetic
`Native`, the preset `qwen4`: keep-awake launches of 50 µs, escaped products decoded first from 32 rows
(`host.escaped_decoded_from`), no experts guessed ahead (`guesses.ahead`). "Guessing" below is the model's own layer that guesses
tokens (`model.guessing`). Decode: `bench/prompts/reference/01-short.qwen4.tok` (33 ids), 512 greedy tokens, cold, the route
staying on the device where the host holds every expert it runs (`load.stay`, the preset's). Prompt: `02-long.qwen4.tok` (2,266
ids) after a one-token warm-up (`--warm`), then 32 tokens, guessing off, the route landing on the host (`load.stay=false`).

**Setup.** One Apple M4 Pro (48 GB), nothing else running, Metal, the GPU's wired limit at the system's default. Before every run
20 s of rest, the file cache purged and the memory state logged. A trial of each arm, then three rounds, the order rotated (decode:
E0 E1 H0 H1, E1 H0 H1 E0, H0 H1 E0 E1; prompt: PE PH, PH PE, PE PH); trials are listed but not counted.

**Arms.**

| Arm | Experts | Budget | Guessing |
| ---- | ---- | ---- | ---- |
| E0, E1 | `bf16`, read from escaped copies on the external and the internal disk (`store.sources`) | `store.gib=24`: 5,617 slots | Off, on |
| H0, H1 | 4 bits (groups of 64, `bf16` scales and biases), every expert held, loaded before the prompt | `store.gib=20`: 12,136 slots | Off, on |
| PE, PH | The prompt on E's and H's setups | As E, as H | Off |

**Baselines.** On this host class: `bf16` from escaped copies at 24 GiB, guessing on, 42.43 ms a token after the first eight and
a 17.69 s prompt (with its layer that guesses on, unlike PE's) at `9db1e11`
([keep-awake launches](../../../docs/benchmarks/backends/keep-awake-launch-length.md)); guessing on 53.8 to 54.6 ms a token after
the first eight against 67.8 to 68.2 off, at an earlier tuning (status only). For 4 bits held, only the 64 GB host's, over the
last 128: 17.3 ms a token, 14.2 to 14.4 with guessing, and a prompt of 316 tokens a second ([the route on the device](route-on-the-device.md),
[one host and two](one-host-and-two.md)); no record of this host exists.

**Columns.** Last 128: the mean of the report's `calls_ms` over the last 128 tokens, ms a token. After 8: `ms_after_8`, ms a token
after the first eight rounds. Prompt: `prompt_s`, seconds: the 33-id prompt cold for decode rows, the 2,266-id prompt after the
warm-up for PE and PH (which decode 32 tokens: no last 128, and their after 8 says little). Guesses: the layer that guesses' tokens right of
those checked. Ids: the first 8 hex digits of the md5 of the reply's ids file. Read: the store's bytes requested from disk
(`read_bytes`), GB. Peak: the process's peak memory footprint (`/usr/bin/time -l`), GB. Lower is better for every time. A difference
is paired by round: the mean over the three rounds with its 95% interval (Student's t), then as a share of the first arm's median.

## Runs

| Run | Arm | Last 128, ms a token | After 8, ms a token | Prompt, s | Guesses | Ids | Read, GB | Peak, GB |
| ---- | ---- | ---- | ---- | ---- | ---- | ---- | ---- | ---- |
| Trial | E0 | 49.46 | 50.64 | 2.880 | | `ffef6a8d` | 59.83 | 32.21 |
| 1 | E0 | 49.35 | 50.54 | 1.067 | | `ffef6a8d` | 59.83 | 32.21 |
| 2 | E0 | 49.34 | 50.55 | 1.055 | | `ffef6a8d` | 59.83 | 32.23 |
| 3 | E0 | 49.27 | 50.54 | 1.060 | | `ffef6a8d` | 59.83 | 32.21 |
| Trial | E1 | 38.13 | 39.95 | 1.055 | 239 / 271 | `ffef6a8d` | 63.11 | 32.64 |
| 1 | E1 | 38.09 | 39.86 | 1.079 | 239 / 271 | `ffef6a8d` | 63.11 | 32.64 |
| 2 | E1 | 38.17 | 40.11 | 1.067 | 239 / 271 | `ffef6a8d` | 63.11 | 32.67 |
| 3 | E1 | 38.02 | 39.86 | 1.066 | 239 / 271 | `ffef6a8d` | 63.11 | 32.64 |
| Trial | H0 | 27.98 | 27.98 | 0.598 | | `dada8836` | 18.12 | 27.72 |
| 1 | H0 | 28.00 | 27.97 | 0.160 | | `dada8836` | 18.12 | 27.72 |
| 2 | H0 | 28.19 | 28.10 | 0.163 | | `dada8836` | 18.12 | 27.72 |
| 3 | H0 | 27.98 | 27.98 | 0.162 | | `dada8836` | 18.12 | 27.72 |
| Trial | H1 | 20.83 | 20.21 | 0.164 | 237 / 274 | `dada8836` | 18.57 | 28.16 |
| 1 | H1 | 20.81 | 20.16 | 0.164 | 237 / 274 | `dada8836` | 18.57 | 28.16 |
| 2 | H1 | 20.84 | 20.17 | 0.165 | 237 / 274 | `dada8836` | 18.57 | 28.16 |
| 3 | H1 | 20.79 | 20.14 | 0.164 | 237 / 274 | `dada8836` | 18.57 | 28.16 |
| Trial | PE | | 54.95 | 15.313 | | `289c7769` | 75.58 | 33.03 |
| 1 | PE | | 55.22 | 15.092 | | `289c7769` | 75.58 | 33.01 |
| 2 | PE | | 55.01 | 15.088 | | `289c7769` | 75.58 | 33.02 |
| 3 | PE | | 55.46 | 15.103 | | `289c7769` | 75.58 | 33.06 |
| Trial | PH | | 35.15 | 8.530 | | `b6ae21c1` | 18.12 | 28.15 |
| 1 | PH | | 35.18 | 8.507 | | `b6ae21c1` | 18.12 | 28.15 |
| 2 | PH | | 35.08 | 8.514 | | `b6ae21c1` | 18.12 | 28.15 |
| 3 | PH | | 35.15 | 8.514 | | `b6ae21c1` | 18.12 | 28.15 |

## Medians

| Arm | Last 128, ms a token | After 8, ms a token | Tokens a second (after 8) | Prompt | Peak, GB |
| ---- | ---- | ---- | ---- | ---- | ---- |
| E0: `bf16` streamed, guessing off | 49.34 | 50.54 | 19.8 | 1.060 s (33 ids, cold) | 32.21–32.23 |
| E1: `bf16` streamed, guessing on | 38.09 | 39.86 | 25.1 | 1.067 s | 32.64–32.67 |
| H0: 4 bits held, guessing off | 28.00 | 27.98 | 35.7 | 0.162 s | 27.72 |
| H1: 4 bits held, guessing on | 20.81 | 20.16 | 49.6 | 0.164 s | 28.16 |
| PE: `bf16` streamed, the long prompt | | | | 15.092 s, 150 tokens a second | 33.01–33.06 |
| PH: 4 bits held, the long prompt | | | | 8.514 s, 266 tokens a second | 28.15 |

Paired, over the last 128 tokens: guessing on against off saves 11.22 ms a token with `bf16` (11.09 to 11.35), 22.7% (22.5 to
23.0%), and 7.25 with 4 bits (7.02 to 7.47), 25.9% (25.1 to 26.7%); after the first eight, 21.0% (20.3 to 21.7%) and 28.1% (27.6 to
28.6%). With guessing on, 4 bits held take 17.29 ms a token less than `bf16` streamed over the last 128 (17.16 to 17.41), 45.4%; the
long prompt 6.58 s less (6.56 to 6.60), 43.6%.

## What it shows

- **`bf16` from escaped copies, guessing on: 39.86 ms a token after the first eight (25.1 tokens a second), 38.1 over the last
  128;** 6% below the 42.43 after the first eight at `9db1e11` (unpaired). Guessing off, 50.54 after the first eight. The layer
  that guesses saves 22.7% over the last 128, 239 of 271 guesses right as before.
- **4 bits held: 28.00 ms a token off, 20.81 on over the last 128 (−25.9%; 27.98 and 20.16 after the first eight),** 237 of 274
  right. These are this host's first; the 64 GB host's 17.3 and 14.2 to 14.4 are another host's.
- **The long prompt (2,265 tokens after the warm-up):** 15.09 s with `bf16` streamed, 150 tokens a second (17.69 s before, −14.7%,
  unpaired, and that one with guessing on); 8.51 s with 4 bits held, 266 tokens a second (the 64 GB host's 316).
- **The same ids in every run of an arm's precision and workload,** trials included; the two precisions give different tokens.
  Peak 32.2 to 33.1 GB with `bf16` at 24 GiB, 27.7 to 28.2 with 4 bits at 20 GiB.

Not measured yet: two hosts (not this round: the checkpoint didn't fit on the routing host beside GLM-5.3-Flash's folders), experts
guessed ahead (the preset leaves them off, not tuned again here), the mixed prompts, and long contexts. Raw results:
`remeasure-2026-12-20/q4`.
