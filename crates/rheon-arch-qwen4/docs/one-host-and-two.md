# Qwen4-35B-A3B on one host, then two

**What was measured.** Decoding and prompt speed of the real checkpoint through rheon's ready-made engine (`rheon::ready::qwen4`, now
the builder's Qwen4), by precision of the routed experts, hosts, and whether the experts a host runs are loaded before it starts. Every
layer's route is finished on the host here; [finished on the device](route-on-the-device.md) came after.

Two Apple hosts of 64 and 48 GB over Thunderbolt RDMA, the larger the routing rank; a prompt of 33 tokens (a chat turn), greedy,
512 tokens, three runs each, arms alternating; milliseconds a token over the last 128, the prompt's seconds, the peak memory
footprint. Streamed arms start with empty stores; preloaded ones hold every expert they run before they start. Guessing is off.
All 24 runs (eight arms) give one of two sequences of 512 tokens, one for `bf16` and one for 4-bit, which part at the 21st: every
arm of a precision, on one host or two, the same bytes. Three of the eight arms, without preloading, are under the table. No
revision was recorded; it came with [#23](https://github.com/cylewitruk/rheon/pull/23), before [shared
reads](../../../docs/benchmarks/backends/shared-reads.md) made prompts faster.

| Arm | Room for experts | ms a token (last 128) | tok/s | Prompt (s) | Peak (GB) |
| ---- | ---- | ---- | ---- | ---- | ---- |
| One host, `bf16` streamed | 38 GiB (of 60) | 39.0 to 40.4 | 25.1 | 3.36 | 47.1 |
| Two hosts, `bf16` streamed | 16 + 16 GiB | 41.8 to 41.9 | 23.9 | 1.87 | 23.5 + 17.3 |
| Two hosts, `bf16` split 52/48, preloaded | 33 + 31 GiB | 28.2 to 28.4 | 35.4 | | 41.8 + 33.5 |
| One host, 4-bit, every route on the host, preloaded | 20 GiB (of 17) | 24.1 to 24.8 | 41.0 | 0.17 after preloading | 27.8 |
| Two hosts, 4-bit split half and half, preloaded | 10 + 10 GiB | 24.7 | 40.4 | | 17.1 + 10.9 |

On two hosts 47.5% (`bf16`) and 49.3% (4-bit) of the picks went to the serving rank. Without preloading, the `bf16` split still
read experts as they were first picked and took 32.7 to 32.9 ms a token over the last 128; the 4-bit arms 23.9 to 25.0 (one run
29.6). A preloaded serving rank loads its experts once it hears the placement, while the routing rank reads the prompt, so those
arms' prompt times aren't given; the long prompt below reads a token first. The other prompt times are cold (empty stores, files
past the system's cache).

A prompt of 2,266 tokens (a document to summarize), its first token read before the clock starts, then 32 new tokens; three runs
each, alternating. Both precisions again give one sequence each.

| Arm | Prompt (tok/s) | ms a token after it |
| ---- | ---- | ---- |
| One host, `bf16` streamed | 118 to 119 | 45.9 to 46.6 |
| Two hosts, `bf16` streamed | 157 | 51.2 to 51.6 |
| Two hosts, `bf16` split, preloaded | 324 to 327 | 29.3 to 29.4 |
| One host, 4-bit, preloaded | 315 to 317 | 25.3 (one run 31.0) |
| Two hosts, 4-bit split, preloaded | 329 to 330 | 26.4 to 26.6 |

The prompt is slow for every arm: 512-row products weren't tiled.

What it shows: one 64 GB host can't hold the `bf16` experts and streams them at 25 tokens a second; two hosts that hold them all run
at 35; 4-bit experts fit on one host, where the split buys nothing at one sequence (the exchange costs what the halved experts save).

Not measured: energy, the time to the first token when cold apart from the table's prompt times, the hit rate and disk bytes a
token where experts stream, and any other engine on the same checkpoint. Distances from the authors' code are
[apart](against-the-authors-code.md).

## The checkpoint

Qwen4-35B-A3B is a `qwen4_moe`, 113.65 GB in `bf16`:

| Part | Size |
| ---- | ---- |
| The layers' routed experts | 64.43 GB; an expert is 6 MiB |
| The guessing layer's | 1.61 GB |
| The n-gram tables | 40.96 GB, read from disk |
| Everything else | About 6.7 GB |
| The routed experts at 4 bits (groups of 64, `bf16` scales and biases), written once by `qwen4-quantize` | 18.6 GB, one file a layer; with the rest in `bf16` about 25 GB in memory, tables on disk |

A token picks 8 of 256 experts in each of 40 layers, so a token that finds none in memory reads about 2.01 GB.

From its `config.json`: 40 layers of 2,048, three delta layers then one of attention; attention of 16
query heads and 2 key heads, 256 wide, a quarter of each head turning (64 channels), theta 10^7; delta attention of 16 key heads and 32
value heads, 128 wide, a `sigmoid` output gate; 4 streams mixed at rank 256; an index of 4 query heads and 1 key head, 128 wide, a
budget of 2,048 rows in blocks of 4; 256 experts of 512, 8 a row, and a shared one of 512; n-gram embeddings in layer 2 only (1-based),
2,048 wide, n-grams of 2 and 3 tokens, 8 tables each, sizes near 10 million, in 128 shards; a context of 1,048,576 rows; one layer
that guesses. It has no `seed` or `norm_topk_prob`, so the authors' defaults hold (1234; divided).
