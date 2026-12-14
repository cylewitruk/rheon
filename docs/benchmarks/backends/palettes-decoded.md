# Palettes decoded before the product

[Palettes](../../design/experts.md#palettes) are read in place by Metal's fused products and embeddings; every other product
decodes a matrix's scales and biases first. What the decode costs, what an embedding's lookup costs, and whether deciding which of
the two a product does costs plain matrices anything.

## Experts

**What was measured.** `bench`'s program `decoding`, removed after this measurement (`bench/src/bin/decoding.rs` as of `0d570a5`),
on one Apple silicon host, beside desktop use (the user at work on it), the GPU kept awake and 1 GiB of freed memory kept for
reuse, as the Qwen4 preset keeps them: 256 made-up experts of Qwen4's shapes (2048 wide, 512 inside, 4 bits in groups of 64,
`bf16`), each matrix's groups drawn from 6,000 distinct (scale, bias) pairs (palettes of 13 bits) or from 12,000 (14 bits), all
held. Each selection runs through `moe_experts` (picks read on the host, stored weights) and `moe_routed` (picks the device
reads), plain and paletted alternating, nine times each; medians. Outputs bitwise equal in every run. Selections: one row of 8
picks; two rows sharing 4 experts; 4, 16 and 64 rows; a prompt of 2,048 rows, 8 random picks each. The baseline is the same
experts plain. The table holds the rows recorded then: 15 of the 24 the program gives (six selections, two paths, two palette
widths).

Columns: launches plain and paletted; the scratch the paletted call's slots take; GPU time of the call (all its command buffers),
plain and paletted; with each launch in a command buffer of its own (which adds a fixed cost to each), the products' GPU time
plain and on the decoded experts ("decoded beforehand") and the decode's own (its listing launch included); time end to end, from
encoding until the host saw the call complete, plain and paletted. µs.

| Selection, path | Launches | Scratch, MiB | GPU | Products: plain, decoded beforehand | Decode | End to end |
| ---- | ---- | ----: | ---- | ---- | ----: | ---- |
| 13 bits: one row, picked | 4 → 5 | 1.5 | 26.2 → 33.3 | 32.6, 33.5 | 8.0 | 147.8 → 160.8 |
| one row, routed | 6 → 7 | 1.5 | 32.5 → 44.8 | 51.4, 52.3 | 9.5 | 184.2 → 204.3 |
| two rows sharing 4 experts, picked | 4 → 5 | 2.2 | 48.3 → 58.4 | 48.0, 49.8 | 11.5 | 155.6 → 186.2 |
| two rows, routed | 6 → 7 | 3.0 | 57.1 → 69.6 | 69.2, 70.4 | 14.6 | 197.1 → 219.6 |
| 4 rows (29 experts), picked | 4 → 5 | 5.4 | 108.3 → 125.4 | 114.0, 103.3 | 26.1 | 256.3 → 284.7 |
| 16 rows (98 experts), picked | 4 → 5 | 18.4 | 341.6 → 401.0 | 353.9, 330.5 | 90.7 | 574.9 → 717.1 |
| 16 rows, routed | 6 → 8 | 24.0 | 392.3 → 465.2 | 422.6, 393.0 | 93.2 | 549.0 → 636.3 |
| 64 rows (218 experts), picked | 4 → 5 | 40.9 | 1,024.5 → 1,268.3 | 1,033.5, 1,270.9 | 238.3 | 1,604.5 → 1,982.6 |
| 64 rows, routed | 6 → 8 | 48.0 | 1,518.7 → 1,712.9 | 1,543.1, 1,924.3 | 241.0 | 1,724.7 → 1,917.6 |
| 2,048 rows (all 256), picked | 4 → 5 | 48.0 | 31,585 → 31,899 | 41,516, 41,457 | 302.1 | 33,107 → 33,585 |
| 2,048 rows, routed | 6 → 8 | 48.0 | 49,600 → 49,077 | 65,736, 63,745 | 321.5 | 50,282 → 49,762 |
| 14 bits: one row, picked | 4 → 5 | 1.5 | 27.2 → 36.5 | 32.3, 34.3 | 8.7 | 158.3 → 180.3 |
| one row, routed | 6 → 7 | 1.5 | 32.8 → 45.7 | 50.2, 51.2 | 10.4 | 169.2 → 186.1 |
| 64 rows, picked | 4 → 5 | 40.9 | 1,021.4 → 1,422.2 | 1,097.9, 1,095.9 | 402.8 | 1,614.5 → 2,137.8 |
| 2,048 rows, picked | 4 → 5 | 48.0 | 31,589 → 32,143 | 41,598, 41,613 | 537.4 | 33,167 → 33,867 |

- **The products on decoded experts take the plain products' time** (the apart columns vary by up to a quarter, run to run); the
  cost is the decode, one launch for a call's experts (and for routes of more than 64 picks, one more that lists the experts
  picked): about 1 µs an expert for one row, and on prompts about 6 µs a MiB of scratch it writes with 13-bit palettes and 10 µs
  with 14-bit ones. Why 14 bits cost more wasn't measured apart; their palettes are twice as large.
- **Scratch is a slot for each expert a call decodes,** each expert's matrices once however many rows pick it, a slot for each
  pick in routes of up to 64: at most the layer's experts' (48 MiB here, for 256), on the long prompt too. This is the slots' size
  from their count, not a measured peak of memory.
- **Tried and not kept:** staging a palette in threadgroup memory before decoding a matrix took 155 µs instead of 228 on the
  64-row prompt at its best, but varied up to threefold from run to run beside other GPU work, and was slower for few rows.

## Embeddings

**Embeddings read a row's pairs from the palette.** Decoding the whole table for one token cost more than the embedding: a table
of 151,936 rows, 2048 wide, 13-bit palette, one token, GPU time 51.0 µs decoded against 2.6 plain. Read in place (`embed_affine`,
paletted):

| Tokens | GPU, plain → paletted | End to end, plain → paletted |
| ----: | ---- | ---- |
| 1 | 2.6 → 3.3 | 99.8 → 100.8 |
| 64 | 9.0 → 10.4 | 125.9 → 151.6 |

## Plain products

**Plain products cost what they did.** Whether a product reads a matrix as stored or decoded is decided once, through `reading`,
and kept: for a matrix, in the `CheckedCell` it carries, for the usage and device capabilities it is first used with, and handed
to the product as a `Checked` bound to that matrix, which only `checked` makes, with the backend type that made the matrix; for
routed tables, when they are made; for experts' records, once a call for each layout among the experts it serves, so that nothing
is asked again for each expert. `bench`'s program `dispatch`, removed after this measurement (`bench/src/bin/dispatch.rs` as of
`0d570a5`), built at `b08906e` and on this work, plain experts, a quantized matrix of 4096 by 2048 and an embedding table of
32,768 by 2048 only, on the same host while the user was at work on it: 48 pairs of runs, alternating which build went first, each
run 25 rounds of each case; per pair, each build's median. Columns: the encoding's CPU time (the call that records it) and the
GPU's, in µs, each build's median over the pairs; the mean of the pairs' differences (this work minus `b08906e`) and its 95%
interval; whether every run's outputs hashed alike. The host's clock ticks every 41.7 ns.

| Case | Encoding, base | Encoding, this | Difference | GPU, base | GPU, this | Difference | Same outputs |
| ---- | ----: | ----: | ---- | ----: | ----: | ---- | ---- |
| one row, picked | 6.46 | 6.54 | +0.02 (-0.05 to +0.10) | 26.7 | 26.7 | +0.04 (-0.03 to +0.12) | yes |
| one row, routed | 4.96 | 5.00 | +0.09 (+0.01 to +0.17) | 33.5 | 33.5 | -0.03 (-0.16 to +0.10) | yes |
| two rows, picked | 8.50 | 8.56 | +0.07 (-0.02 to +0.17) | 42.3 | 42.3 | -0.08 (-0.18 to +0.02) | yes |
| two rows, routed | 5.46 | 5.50 | +0.07 (+0.04 to +0.10) | 50.6 | 50.5 | -0.00 (-0.18 to +0.18) | yes |
| 64 rows, picked | 102.50 | 102.77 | -0.11 (-0.97 to +0.75) | 1,019.9 | 1,020.1 | -0.06 (-0.44 to +0.33) | yes |
| 64 rows, routed | 19.33 | 19.46 | +0.09 (-0.01 to +0.18) | 1,483.3 | 1,482.5 | -0.77 (-2.03 to +0.49) | yes |
| matrix, 1 row | 0.92 | 0.96 | +0.04 (+0.01 to +0.07) | 9.8 | 9.8 | +0.02 (-0.01 to +0.05) | yes |
| matrix, 9 rows | 0.75 | 0.79 | +0.03 (+0.01 to +0.04) | 47.5 | 47.5 | +0.03 (-0.00 to +0.06) | yes |
| embedding, 1 token | 0.81 | 0.83 | +0.00 (-0.03 to +0.04) | 2.6 | 2.6 | +0.00 (-0.03 to +0.03) | yes |

The same harness with the `b08906e` build in both arms, 48 pairs, finds the second arm slower by as much: encoding +0.12 (+0.04 to
+0.20) for one routed row, +0.11 (+0.06 to +0.17) for two, +0.71 (-0.02 to +1.43) for 64 picked rows, +0.03 (+0.02 to +0.04) for
the matrix of 9 rows, +0.03 (-0.00 to +0.06) for one. Every difference above lies within that control's, and every GPU interval
holds zero.
