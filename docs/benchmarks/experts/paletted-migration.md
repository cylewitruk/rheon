# GLM-5.3's experts migrated to paletted copies

**What was measured.** The time to write and verify a [paletted](../../design/experts.md#palettes) model folder of GLM-5.3-Flash
(the public MLX conversion, 4 bits) with `migrate.threads` unset, its size, and the slots that each rank's budget holds, against
the plain folder. "First layout" let a matrix's parts end anywhere; the second, kept, pads the indices so that a matrix's parts
end on a 16 KiB block.

On the serving host, from its external plain folder to the same disk, `migrate.palette` (now `migrate.encoding = "paletted"`) and
`migrate.weights` on, default threads: 12,384 experts in 38 shards with the model's other weights and files, then verified against
the source in full as a model folder, the encoding taken from its manifest. Each rank's slots count its own experts, as the store
now does.

| | Plain | Paletted, first layout (`e9e28ba`) | Paletted, parts ending on blocks (`71aa080`) |
| ---- | ----: | ----: | ----: |
| Migration, verify | | 5 min 43 s, 6 min 4 s | 6 min 28 s, 6 min 6 s (peak memory about 600 MB) |
| Size on disk, with the other weights | 163 GiB, experts alone | 156 GiB | 157 GiB |
| Largest record, bytes | 14,155,776 | 13,107,236 | 13,139,968 (802 blocks) |
| Slots at 33 GiB (the serving rank) | 2,503 | 2,703 | 2,696 (+7.7%) |
| Slots at 40 GiB, of the routing rank's 6,665 experts | 3,034 | 3,276 | 3,268 (+7.7%) |
| Expert bytes in tensors that start on a 16 KiB block | 100% | 32% | 96.4% |

A palette and its indices are about 149.5 KB, not whole blocks; the padding is 14,320 bytes in each of a record's first two
matrices, about 0.2% of it. With it every weight and palette starts on a block; only the indices (3.6% of the bytes) start 2 KiB after their palette.

**The same products.** On both hosts every routed expert of GLM-5.3-Flash gave the plain expert's bytes, each projection on fixed
rows of one and two, through Metal's production dispatch (`bench`'s program `paletted sweep`).
