# Its speed on one host

DeepSeek-V4.1-Flash-1017 whole on an Apple M4 Pro (48 GB) alone: decode, prompt time and peak memory at 16 and 20 GiB of expert
slots, with experts guessed ahead and without. The first record of its speed on this host class; the
[record of its spec](../../../docs/benchmarks/decoder/deepseek4-by-spec.md#speed-and-memory) measured it on an Apple M4 Max (64 GB).

## What was measured

**Test.** The ignored greedy test `the_checkpoints_greedy_tokens_are_printed` (`crates/rheon/tests/deepseek4.rs`), not yet `rheon
run`, which doesn't open the family's folder. Built at `6d60f0c`, the head of [#369](https://github.com/cylewitruk/rheon/pull/369):
`main` at `a1e5fa9` and a change that has the test take the program's settings (test binary sha256 `6a2aec44…`). Each run takes
the family's tuning (keep-awake on, launches of 50 µs, 16 GiB) and the arm's `--set` changes, then reads two prompts with one
engine, in the same order every run, each followed by 64 greedy tokens: `bench/prompts/reference/01-short.deepseek.tok` (15 ids)
cold, then `02-long.deepseek.tok` (2,192 ids) after it.

**Setup.** One Apple M4 Pro (48 GB), nothing else running, Metal, the GPU's wired limit at the system's default.
DeepSeek-V4.1-Flash-1017 (`deepseek-ai/DeepSeek-V4.1-Flash-1017@08c8657f`) as the checkpoint stores it (`BlockFloat`), arithmetic
`Replay`, read from one external NVMe disk, its n-gram tables on disk. One copy on one disk: `rheon migrate` doesn't know the
family yet, so there is no copy on the internal disk, nor a paletted or contiguous one. Before every run a minute's rest, the file
cache purged, the memory state logged (92 to 93% free each time). A trial of each arm, then three rounds, the order alternating
(A G, G A, A G); trials are listed but not counted.

**Arms.** A: no experts guessed ahead (`guesses.ahead=[]`, as the tuning has it). G: `guesses.ahead=[8,6,4,2]`, GLM-5's tuned
value, the only family tuned with guesses while its experts stream from disk (Qwen4's store holds about 97% of what it asks, so
its tuning leaves them off; a 16 GiB store of DeepSeek-V4.1's holds far less). Each at `store.gib=16`, then `20`.

**Baseline.** The Apple M4 Max (64 GB) at 16 GiB, the same test and prompts, its `after` arm at `beeee44`, keep-awake on, six
runs ([record](../../../docs/benchmarks/decoder/deepseek4-by-spec.md#speed-and-memory)), their medians in the last column below.
Another host and build, so unpaired.

**Columns.** Prompt: `prompt_s`, seconds. Decode: `ms_after_8`, ms a token after the first eight rounds of 64 tokens. Peak: the
process's peak memory footprint (`/usr/bin/time -l`), GB. Ids: the first 8 hex digits of the md5 of each reply's 64 ids. Guessed:
the experts guessed in a run, and of them those not loaded when guessed. Lower is better for every time. A difference is G − A paired by
round: the mean over the three rounds with its 95% interval (Student's t), then as a share of A's median.

## At 16 GiB

| Run | Arm | Short prompt, s | Its decode, ms a token | Long prompt, s | Its decode, ms a token | Peak, GB | Ids, short / long | Guessed (all, not loaded) |
| ---- | ---- | ---- | ---- | ---- | ---- | ---- | ---- | ---- |
| Trial | A | 9.85 | 568.9 | 234.34 | 537.1 | 29.13 | `8f3a41a4` / `199ef545` | |
| Trial | G | 8.73 | 545.7 | 236.36 | 564.5 | 29.44 | `8f3a41a4` / `199ef545` | 176,360, 125,780 |
| 1 | A | 9.13 | 525.5 | 234.28 | 557.6 | 29.13 | `8f3a41a4` / `199ef545` | |
| 1 | G | 8.76 | 544.6 | 236.41 | 564.8 | 29.44 | `8f3a41a4` / `199ef545` | 176,360, 125,769 |
| 2 | A | 9.62 | 566.6 | 233.96 | 555.8 | 29.13 | `8f3a41a4` / `199ef545` | |
| 2 | G | 8.72 | 546.1 | 236.53 | 565.0 | 29.44 | `8f3a41a4` / `199ef545` | 176,360, 125,776 |
| 3 | A | 9.65 | 510.5 | 234.19 | 550.3 | 29.13 | `8f3a41a4` / `199ef545` | |
| 3 | G | 9.21 | 545.6 | 234.22 | 562.9 | 29.44 | `8f3a41a4` / `199ef545` | 176,360, 125,780 |

| Measure | A (median) | G (median) | G − A | The 64 GB host, 16 GiB (median) |
| ---- | ---- | ---- | ---- | ---- |
| Short prompt, s | 9.62 | 8.76 | −0.57 (−1.29 to +0.15); −5.9% (−13.4 to +1.6) | 9.12 |
| Its decode, ms a token | 525.5 | 545.6 | +11.3 (−59.8 to +82.3); +2.1% (−11.4 to +15.7) | 512.3 |
| Long prompt, s | 234.19 | 236.41 | +1.58 (−1.80 to +4.95); +0.7% (−0.8 to +2.1) | 220.68 |
| Its decode, ms a token | 555.8 | 564.8 | +9.7 (+2.8 to +16.5); +1.7% (+0.5 to +3.0) | 540.3 |

## At 20 GiB

The same protocol, columns and baseline (the 64 GB host at 16 GiB: no run at 20 GiB exists there).

| Run | Arm | Short prompt, s | Its decode, ms a token | Long prompt, s | Its decode, ms a token | Peak, GB | Ids, short / long | Guessed (all, not loaded) |
| ---- | ---- | ---- | ---- | ---- | ---- | ---- | ---- | ---- |
| Trial | A | 9.39 | 458.6 | 229.52 | 498.6 | 33.48 | `8f3a41a4` / `199ef545` | |
| Trial | G | 9.21 | 490.4 | 228.82 | 532.0 | 33.79 | `8f3a41a4` / `199ef545` | 176,360, 120,569 |
| 1 | A | 9.67 | 448.2 | 229.66 | 546.4 | 33.48 | `8f3a41a4` / `199ef545` | |
| 1 | G | 8.76 | 488.9 | 231.23 | 517.3 | 33.79 | `8f3a41a4` / `199ef545` | 176,360, 120,572 |
| 2 | A | 9.66 | 455.4 | 229.45 | 500.3 | 33.48 | `8f3a41a4` / `199ef545` | |
| 2 | G | 9.28 | 488.9 | 228.88 | 515.8 | 33.79 | `8f3a41a4` / `199ef545` | 176,360, 120,406 |
| 3 | A | 9.64 | 465.1 | 230.23 | 504.2 | 33.47 | `8f3a41a4` / `199ef545` | |
| 3 | G | 9.24 | 488.9 | 232.16 | 518.5 | 33.79 | `8f3a41a4` / `199ef545` | 176,360, 120,467 |

| Measure | A (median) | G (median) | G − A | The 64 GB host, 16 GiB (median) |
| ---- | ---- | ---- | ---- | ---- |
| Short prompt, s | 9.66 | 9.24 | −0.57 (−1.33 to +0.19); −5.9% (−13.7 to +2.0) | 9.12 |
| Its decode, ms a token | 455.4 | 488.9 | +32.7 (+11.7 to +53.7); +7.2% (+2.6 to +11.8) | 512.3 |
| Long prompt, s | 229.66 | 231.23 | +0.98 (−2.38 to +4.33); +0.4% (−1.0 to +1.9) | 220.68 |
| Its decode, ms a token | 504.2 | 517.3 | +0.2 (−62.9 to +63.4); +0.05% (−12.5 to +12.6) | 540.3 |

## What it shows

- **The same ids everywhere:** every run of both arms at both budgets, trials included, gives the 64 GB host's 64 + 64 ids (short
  `8f3a41a4`, long `199ef545`).
- **At 16 GiB this host comes close to the 64 GB one** (unpaired, another build, medians): decode 525.5 against 512.3 ms a token
  after the short prompt (+2.6%) and 555.8 against 540.3 after the long one (+2.9%), the hosts' ranges overlapping; the
  short prompt 9.62 against 9.12 s, the long prompt 6.1% slower (234.2 against 220.7 s), peak 29.1 against 29.2 GB.
- **Guessing experts ahead isn't shown to pay here.** Decode is slower with it in each case, two of the four intervals above zero:
  at 16 GiB 2.1% after the short prompt (an interval of −11 to +16%) and 1.7% after the long one (+0.5 to +3.0%); at 20 GiB 7.2%
  (+2.6 to +11.8%) and 0.05% (±12.5%). Of the 176,360 experts it guessed a run, about 126,000 (16 GiB) or 120,000 (20 GiB) weren't
  loaded when guessed; how many of those a step then used isn't counted. The short prompt took about 0.6 s less
  with them, an interval that crosses zero. Peak 0.3 GB higher.
- **20 GiB against 16, guesses off** (unpaired medians): decode 525.5 to 455.4 ms a token after the short prompt (−13.3%) and
  555.8 to 504.2 after the long one (−9.3%), the long prompt 234.2 to 229.7 s (−1.9%), peak 29.1 to 33.5 GB. That leaves about
  14 GB of the 48; a larger budget wasn't tried.

Not measured yet: `rheon run` (it doesn't open this folder), copies on a second disk or in another layout (`rheon migrate` doesn't
know the family), the experts' and tables' bytes read and hit rates (the test prints neither), budgets above 20 GiB, the mixed
prompts, and a diagnostic trace. Raw results: `remeasure-2026-12-20/ds`.
