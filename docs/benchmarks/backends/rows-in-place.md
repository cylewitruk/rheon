# Rows in place

**What was measured.** One layer's latent attention for one token on Metal, by how the rows of earlier tokens are kept: copied
next to each other in every step, from one buffer that a prompt made or from a buffer for each row ("today", the code before the
change), or left where they are in one memory ([how](../../design/backends.md#what-every-backend-provides)).

One layer of latent attention for one token, with made-up `bf16` weights: latents of 512, 64 heads, 2,048 keys chosen in blocks of
16. An Apple M4 Pro (48 GB), display off. 12 rounds, four in each of three processes, in turns; each is the median of 40 samples
(16 for steps). All ways gave the same bytes.

| Rows | Today, rows from one prompt | Today, a buffer for each row | Rows in place |
| ---- | ---- | ---- | ---- |
| 4,096 | 1.77 ms | 9.80 ms | **1.74 ms** |
| 32,768 | 2.72 ms | Not measured | **1.78 ms** |
| 128,000 | 5.55 ms | Not measured | **1.83 ms** |

- **More than the estimate:** a copy costs its launch, its scratch and its zeros, not only its bytes.
- **Rows that came one by one were the worst:** each is a copy of its own.
- **Not measured:** whole models, and moves when a memory is full.

## What was expected

What copying the history costs by its bytes alone, for each token in each of the model's 11 layers with latent attention, estimated
before building:

| Per token, in each of 11 layers | At 32,000 rows | At 128,000 |
| ---- | ---- | ---- |
| Latents read and written again, 1 KB each | 33 MB | 131 MB |
| Scratch that is zeroed for them | The same | The same |
| Launches, one for each earlier step | Up to 32,000 | Up to 128,000 |
| All layers, if 400 GB/s were the only limit, estimated | 1.8 ms, and 0.9 ms to zero scratch | 7.2 ms, and 3.6 ms |

What scoring, choosing and reading of rows costs, stays: it's the model's own work.
