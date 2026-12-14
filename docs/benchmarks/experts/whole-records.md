# Whole records against parts

**What was measured.** Reading each expert from a contiguous copy as one range cut into pieces (`store.whole_records` on) against
cutting it by its parts (off). A GLM-5.3 expert is 27 × 512 KiB: three 4 MiB weights, each with a 256 KiB scale and bias. Cut by
parts it is 30 pieces, the six small tensors one each; cut as one range, 27, each pair of small tensors sharing a piece. The
two-host GLM-5.3-Flash engine on Apple silicon, the reference workload (a 283-token prompt, 128 tokens, guesses on). One build in
each comparison (the replay and random loads sha256 `495d0016…`, the engine `67836508…`, both from `c835181` with the change
uncommitted). The serving rank's checkpoint on its internal disk and the contiguous copy on its external one; the file cache
purged before each run.

**In the replay** of [three recordings](replay-against-live.md), ABBA twice per recording; times in ms:

| Recording | Whole records | Waited | Wait p50 | Wait p90 | Mean over all |
| ---- | ---- | ---- | ---- | ---- | ---- |
| 1 | Off | 39.6–40.1% | 2.17–2.22 | 4.05–4.13 | 1.015–1.034 |
| 1 | On | 39.9–40.3% | 2.25–2.28 | 4.13–4.19 | 1.042–1.065 |
| 2 | Off | 40.0–40.6% | 2.11–2.18 | 3.99–4.37 | 1.009–1.022 |
| 2 | On | 40.2–40.6% | 2.20–2.30 | 4.05–4.23 | 1.035–1.059 |
| 3 | Off | 40.1–40.4% | 2.11–2.18 | 3.91–4.14 | 1.002–1.023 |
| 3 | On | 40.2–40.5% | 2.25–2.29 | 4.09–4.38 | 1.041–1.072 |

Whole records waited longer: +3.4, +2.8 and +4.1% in the mean wait at the medians, every run with them above every run without,
within the 10% repeat spread, so observations. They made 8.5% fewer calls to the copy.

**Under random loads** (500 requests warming the store, then 2,000 timed, eight experts each; six blocks, orders counterbalanced):
whole records off read 9.02–9.64 GB/s (median 9.30), on 8.17–9.57 (9.38), the ranges overlapping; the mean wait was 9.72 against
9.64 ms. A plain mirror in the copy's place read 8.43–8.65 GB/s (8.50), its mean wait 10.64 ms: the contiguous copy, whole records
off, read 9% more a second, every such run above every plain one. A fifth of the experts asked for were found loaded in every arm.

**In the engine** (16 runs alternating, ABBA twice then BAAB twice; no model run on the routing rank's host when they started, and
no build, test or review seen there by a check every 15 seconds): off 95.4–97.8 ms a token (median 96.1), on 96.5–102.9 (98.0);
prompts 12.90 against 12.99 s at the median. The same token ids in all sixteen. An earlier set, run while another job built and
tested on that host, isn't counted.

So whole records stay off unless asked for. Why they are slower isn't measured; one guess is that the scale and bias tensors'
smaller pieces let threads turn to what is needed sooner.
