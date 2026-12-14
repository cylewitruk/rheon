# Products of escaped experts

**What was measured.** GPU time of products with Qwen4-35B-A3B's `bf16` experts stored
[escaped](../../design/experts.md#escaped-matrices) against plain ones, by rows an expert: read in place, decoding each weight in
registers, or decoded first into scratch and then read plain.

## Plain against escaped, before building

A prototype outside the engine (not in this repository). One layer's eight experts as the engine launches them (gate and up from
each expert's own rows, a barrier, then down), median GPU time over four processes, µs, on two Apple silicon hosts with 64 and 48
GB. Both columns read each weight once for a tile of rows ([shared reads](shared-reads.md)); the escaped one decodes in registers.
Outputs equal `gemv`'s for all 10,496 routed experts at 1, 2 and 16 rows.

| Rows an expert | 64 GB: plain | 64 GB: escaped | 48 GB: plain | 48 GB: escaped |
| ----: | ----: | ----: | ----: | ----: |
| 1 | 108 | 102 | 202 | 175 |
| 2 | 108 | 105 | 203 | 182 |
| 4 | 109 | 116 | 205 | 198 |
| 8 | 113 | 145 | 208 | 243 |
| 16 | 133 | 235 | 255 | 428 |

Escaped products gain at decode's one and two rows, more where memory is slower, and cost more from four rows on the faster host
and eight on the other: prompts pay for the room. Decoding into scratch before a plain product lost at every one of these counts
(286 to 325 µs on the 64 GB host). With more rows it wins, a layer's eight experts on the 64 GB host:

| Rows an expert | In place, µs | Decoded first, µs |
| ----: | ----: | ----: |
| 16 | 234 | 317 |
| 32 | 419 | 406 |
| 64 | 795 | 593 |
| 128 | 1,541 | 979 |

## In place against decoded first, as built

The GPU time of 16 escaped experts' gate projections of Qwen4's shape (512 × 2,048, `bf16`), each an expert's own launch, read in
place against decoded first and then read plain: the ignored test `escaped_in_place_against_decoded_first`, medians of 20 rounds
after 5, from a second pass over the counts (the first warms the GPU), three runs on each host class. A difference is decoded
first's time minus in place's, as a share of in place's; the range is over the three runs.

| Rows an expert | 64 GB host: in place, µs | Decoded first, µs | Difference | 48 GB host: in place, µs | Decoded first, µs | Difference |
| ----: | ----: | ----: | ----: | ----: | ----: | ----: |
| 4 | 104 | 311 | +200% | 185 | 530 | +186% |
| 8 | 118–155 | 315 | +103 to +168% | 211 | 522 | +147% |
| 12 | 293–294 | 330–331 | +12 to +13% | 532 | 554 | +4% |
| 16 | 221 | 324 | +46% | 405 | 532 | +31% |
| 24 | 324–366 | 321 | −1 to −12% | 586 | 580 | −1% |
| 32 | 400–430 | 337 | −16 to −21% | 781 | 640 | −18% |
| 64 | 780–836 | 434 | −44 to −48% | 1,538 | 878 | −43% |
| 128 | 1,536 | 676 | −56% | 3,058 | 1,356 | −56% |

- **The threshold is 32 rows on both host classes** (`host.escaped_decoded_from` in the Qwen4 preset): decoding first is faster
  from 32 rows, about even at 24 and slower below. A decoded expert's matrix is 2 MiB of scratch, held until its batch completes;
  in the engine, decoding first raised a long prompt's peak footprint by 0.35 GB on the 48 GB host
  ([measured](../experts/escaped-experts.md#the-48-gb-host-alone)); a call's own scratch peak isn't measured. The test times both
  forms, in place first; `escaped_products_give_the_plain_ones_bytes` checks both against plain at 1 to 128 rows.
- **12 rows took longer in place than 16** on both hosts; not looked into, as both lie below the threshold.
