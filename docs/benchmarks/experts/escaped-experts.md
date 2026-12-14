# Escaped experts of Qwen4

**What was measured.** Qwen4-35B-A3B in `bf16` (revision `849378c8`), its experts stored
[escaped](../../design/experts.md#escaped-matrices), about 72% of their bytes, against plain contiguous copies: first what the
room and the smaller reads could be worth, then both through the ready-made engine on an Apple silicon host with 64 GB, one with
48 GB, and the two linked by Thunderbolt. The products alone are [a record of their own](../backends/escaped-products.md).

## Before building

**Room, live.** Through the ready-made engine (rheon `48eacfe`) on the Apple silicon host with 64 GB, one host, a plain contiguous
copy, its layer that guesses on. Plain records throughout: the middle arm has the slots that escaped records would give at 24 GiB
(`store.slots`, about 33 GiB of plain records), so this is the room alone, without smaller reads or escaped products. The file
cache was observed, not purged. Decode: the 33-token prompt and 512 greedy tokens, six runs an arm in counterbalanced orders, the
same 512 token ids in all 18, ms a token after the first eight rounds. Prompt: 2,266 tokens read warm, then 32 tokens, three runs
an arm, the same ids in all nine.

| Store | Slots | Decode, ms a token (median, range) | Long prompt, s (median, range) | Long prompt, tokens read a second |
| ---- | ----: | ---- | ---- | ----: |
| 24 GiB | 4,096 | 49.5 (49.2–49.6) | 24.1 (23.6–24.3) | 94 |
| Escaped records' count at 24 GiB | 5,657 | 36.1 (36.0–36.2) | 17.0 (16.9–17.3) | 133 |
| 38 GiB, the host's tuning | 6,485 | 31.8 (31.2–32.2) | 15.4 (14.1–20.8) | 147 |

**Smaller reads.** A prototype outside the engine (not in this repository) read whole records, its own record-level layout of the
payload, as the store reads them (12 threads, 512 KiB pieces, demand before guesses, aligned pieces straight into the slot), the
system's cache purged before every run, three rounds in rotated order, on the 48 GB host from an external disk, and from it and
the internal disk together. Burst: 1,500 random experts queued at once, wall time. Replay: the loads the 24 GiB run made while
decoding, at their recorded times, the sum of each request's wait.

| Records | One disk: burst, s | One disk: replay, s | Two disks: burst, s | Two disks: replay, s |
| ---- | ----: | ----: | ----: | ----: |
| Plain | 1.81 | 43.6 | 0.92 | 21.6 |
| Escaped, records starting on 16 KiB blocks | 1.27 | 25.5 | 0.68 | 18.6 |

Read time follows bytes. Escaped records packed on 16 bytes instead read nearly every piece through a thread's buffer, were slower
(1.64 s) and stalled twice: records keep starting on blocks.

**Projected room.** The prototype's payload (not the records as built, whose headers and padding add to it): 71.8% of the plain
bytes on average, the largest 4,551,563 bytes, so about 5,657 slots at 24 GiB and 8,958 at 38 GiB, against 4,096 and 6,485.
Replaying the engine's store recordings through the store's rules at those counts (exact at the recorded ones): loads while
decoding fall from 13,038 to 6,751 at 24 GiB and from 4,735 to 1,944 at 38 GiB. All of Qwen4's escaped experts take about 44 GiB,
so a 64 GB host whose GPU may use that much could hold every one.

## Through the engine

The arms:

| Arm | Records | Slots | Compares |
| ---- | ---- | ---- | ---- |
| A | Plain copies | The budget's | The control |
| B | Escaped copies | Exactly A's (`store.slots`) | B against A: smaller reads and escaped products, at equal room |
| C | Escaped copies | The budget's | C against B: more room, with what it changes (routing, guessing). C against A: what a user sees |

Qwen4-35B-A3B in `bf16` through the ready-made engine (uncommitted, on `92e527e` with what
[#72](https://github.com/cylewitruk/rheon/pull/72) brought, runner sha256 `ece6c65e…`) at each setup's tuning, its layer that
guesses on, greedy. A is the plain copies, B the escaped copies at A's slots (`store.slots`), C the escaped copies at the
budget's; escaped arms decode experts of 32 rows or more in their own launch first. A discarded warm-up run of each arm (not of D,
below), then rounds of every arm, their order rotating. Decode: the 33-token prompt, 512 tokens, ms a token after the first eight
rounds. Prompt: the 2,266-token prompt after a one-token warm-up, seconds. A difference is the mean over rounds of one arm's minus
the other's, as a share of the other's median, with its 95% interval. Launches and steps a token are from one traced run of each,
over the last 400 tokens' time. Peak memory is the process's peak footprint. GB requested is what the store asked its sources for.

**The rule, written before the runs,** as for [paletted copies](paletted-two-hosts.md): C wins a workload if the 95% interval of
its difference from A lies below zero, beyond the drift between A's runs, and the interval of prompts' relative change excludes a
loss of more than 1%.

### The 48 GB host alone

24 GiB, the copies on two disks (each copy on both), the file cache purged before every run; 8 decode rounds and 4 prompt rounds.
Arm D, in prompt rounds only, is C reading every escaped expert in place.

| Arm | Slots × bytes | Decode, ms a token | Prompt, s | Peak memory, GB (decode / prompt) | GB requested (decode / prompt) | Launches / steps a token |
| ---- | ---- | ----: | ----: | ----: | ----: | ----: |
| A | 4,096 × 6.0 MiB | 51.31 (50.32–53.39) | 19.20 (18.70–19.68) | 32.4 / 33.1 | 119.3 / 144.1 | 740 / 590 |
| B | 4,096 × 4.375 MiB | 52.08 (51.95–52.22) | 19.81 (19.81–19.82) | 25.7 / 26.7 | 86.5 / 104.5 | 740 / 590 |
| C | 5,617 × 4.375 MiB | 44.35 (44.25–45.42) | 16.34 (16.32–16.34) | 32.7 / 33.7 | 63.1 / 79.0 | 758 / 604 |
| D | 5,617 × 4.375 MiB | | 17.50 (17.50–17.66) | – / 33.3 | – / 79.0 | |

- **C against A: decode −14.10% (−16.61 to −11.58), prompts −14.90% (−18.53 to −11.27).** A's runs spread over 3.1 ms, less than
  the 7.2 ms difference. By the rule above, C wins on this host.
- **The room, C against B: decode −14.62% (−15.22 to −14.02), prompts −17.57% (−17.64 to −17.49).**
- **The layout at equal room, B against A: decode +0.75% (−1.45 to +2.94), prompts +3.23% (−0.46 to +6.93).** B reads 27% fewer
  bytes; in one traced run of each, its command buffers kept the GPU busy 27.5 ms a token against 24.4, and the gaps between them
  took 24.9 against 28.0. The trace times whole command buffers, so it doesn't isolate the experts' products or the reads. The
  difference's interval spans zero: inconclusive.
- **Decoding first, C against D: prompts −6.91% (−7.70 to −6.12),** at 0.35 GB more peak memory.
- **Warm prompt throughput** (the 2,265 tokens read after the warm-up, over the median time): A 118, B 114, C 139, D 129 tokens a
  second.
- **The same 512 and 32 token ids in every run;** every layer landed in every arm (44 landings a decode and check), so routing
  didn't change between arms.

### The 64 GB host alone

38 GiB, each copy on the host's one disk. This host can't purge its file cache without a password, so each run logs the host's
file-backed pages first: 7.3 to 9.2 GB before timed runs. B, C and D read one copy, so pages one leaves may serve the next. 8
decode rounds and 4 prompt rounds; D as above.

| Arm | Slots × bytes | Decode, ms a token | Prompt, s | Peak memory, GB (decode / prompt) | GB requested (decode / prompt) | Launches / steps a token |
| ---- | ---- | ----: | ----: | ----: | ----: | ----: |
| A | 6,485 × 6.0 MiB | 31.09 (30.84–31.30) | 12.11 (12.10–12.15) | 47.5 / 48.2 | 77.9 / 93.3 | 772 / 615 |
| B | 6,485 × 4.375 MiB | 33.22 (32.86–33.57) | 12.30 (12.29–12.63) | 36.6 / 37.7 | 56.5 / 67.7 | 767 / 611 |
| C | 8,894 × 4.375 MiB | 28.00 (27.59–29.28) | 7.70 (7.64–7.91) | 47.7 / 48.7 | 51.7 / 51.5 | 777 / 619 |
| D | 8,894 × 4.375 MiB | | 8.37 (8.31–8.43) | – / 48.4 | – / 51.5 | |

- **C against A: decode −9.40% (−10.91 to −7.88), prompts −36.17% (−37.87 to −34.47).** A's runs spread over 0.5 ms, less than the
  2.9 ms difference. By the rule above, C wins on this host.
- **The room, C against B: decode −15.16% (−16.97 to −13.35), prompts −37.72% (−38.48 to −36.96).**
- **The layout at equal room, B against A: decode +6.80% (+6.18 to +7.42), prompts +2.12% (−0.21 to +4.45).** Decode takes longer
  at equal room; prompts are inconclusive. The comparison is end to end and doesn't isolate the products' time.
- **Decoding first, C against D: prompts −7.55% (−9.32 to −5.79),** at 0.35 GB more peak memory.
- **Warm prompt throughput:** A 187, B 184, C 294, D 271 tokens a second.
- **The same 512 and 32 token ids in every run;** every layer landed in every arm.

### Two hosts, every expert preloaded

The 64 GB host routes, 33 GiB, its copy on its disk (escaped: a copy of the experts it runs); the 48 GB host serves, 31 GiB, its
copies on two disks; split 52/48, every expert preloaded. Every layer's experts are split between the hosts, so its picks are
dispatched on the host in every arm, and an expert of 32 rows or more decodes first. Only the serving host's file cache is purged.
C would hold what B holds, so it isn't run. 8 decode rounds and 4 prompt rounds; A's warm-up failed to set up and wasn't rerun.

| Arm | Slots × bytes, routing / serving | Decode, ms a token | Prompt, s | Peak memory, GB, routing / serving (decode) |
| ---- | ---- | ----: | ----: | ----: |
| A | 5,632 / 5,290 × 6.0 MiB | 21.01 (20.83–21.52) | 4.30 (4.29–4.36) | 42.2 / 33.5 |
| B | 5,632 / 5,290 × 4.375 MiB | 22.99 (22.80–23.21) | 5.35 (5.33–5.53) | 32.8 / 24.7 |

- **B against A: decode +9.16% (+7.87 to +10.45), prompts +24.95% (+22.48 to +27.42); the same ids in every run.** With nothing
  left to read, only the products differ, and the escaped ones are slower. Escaped copies don't win here; two hosts holding every
  expert stay plain. Without the first decode round, about +9.1%. Warm prompt throughput: A 526, B 424 tokens a second.

### Two hosts, 24 GiB each

As above, at 24 GiB on each host, preloading what the room holds; 8 decode rounds and 4 prompt rounds, all three arms. A and B
hold 4,096 slots on each host, fewer than the 5,465 and 5,031 experts each runs; C's 5,617 hold every one, so it reads nothing
after its preload. Every arm's routes land, as above.

| Arm | Decode, ms a token | Prompt, s | Peak memory, GB, routing / serving (decode) | Routing host's GB requested (decode / prompt) |
| ---- | ----: | ----: | ----: | ----: |
| A | 25.75 (25.39–25.92) | 5.84 (5.82–6.12) | 32.6 / 26.0 | 38.3 / 39.3 |
| B | 27.44 (27.21–27.73) | 6.67 (6.65–6.83) | 25.7 / 19.2 | 27.7 / 28.5 |
| C | 23.04 (22.73–23.13) | 5.36 (5.36–5.38) | 32.7 / 26.2 | 24.9 / 24.9 |

- **C against A: decode −10.59% (−11.33 to −9.86), prompts −9.20% (−13.23 to −5.17); the same ids in every run.** A's runs spread
  over 0.5 ms, less than the 2.7 ms difference. C wins at this room, reading only its preload. Warm prompt throughput: A 388, B
  339, C 422 tokens a second.
- **B against A: decode +6.64% (+6.18 to +7.10), prompts +13.72% (+8.54 to +18.90).** At equal slots, the slower products outweigh
  the smaller reads.
- **Against more room:** A at 33 and 31 GiB (above) decodes in 21.01 ms, 2.0 ms faster than C at 24 GiB each, whose budgets total
  16 GiB less.

### What it shows

Escaped records pay where their room changes what a host holds, as on either host class alone and on two hosts at 24 GiB each.
Where every plain expert is already held they cost: two hosts holding every expert took 9.2% more time a token and 25% more a
prompt, as only the products differ there. At equal room, B against A is inconclusive on the 48 GB host and 6.8% slower in decode
on the 64 GB host. Escaped copies are for a host whose room doesn't hold every plain expert (both host classes alone at their
tuning); two hosts holding every expert stay plain. The preset is unchanged until the mixed prompts check C's wins, as they did
for paletted copies.

Not measured: what is [still open](https://github.com/cylewitruk/rheon/issues/128).

## Encodings tried and not kept

- **Entropy-coded exponents** (Huffman): records 66.5% of plain, but each restart decodes serially, and no in-register form fits
  the product's lanes; decoding and then multiplying took 289 µs an expert on the 48 GB host, against 26 for the plain product.
- **GLM-5.3's 4-bit experts:** their codes carry 3.75 bits of 4, so Huffman makes records 5.2% smaller, but decoding one expert
  took longer than reading the bytes it saves; palettes stay its encoding.
- **Delta and frame-of-reference codings** of exponents gave larger records than escapes.
