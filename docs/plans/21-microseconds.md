# Where microseconds go

A list of what costs time in a decode step, found by reading the code next to the [measurements](20-experts-on-the-gpu.md#what-was-measured). Each is tried alone, as a switch, and kept only if it's faster with the same bytes.

Sizes are for one row, 42 layers with experts, 11 of latent attention and 34 of delta attention. **Measured** are only the stops. The others are estimates or counts, and don't add up.

## A model's layers, measured

An M4 Pro, 4 bits, GLM-5's sizes and made-up weights, 64 experts a layer that are all loaded and found by the GPU, *Native*. Four equal layers, one token at a time, the median of 100. A layer is a quarter of it, with its hyper-connections and shared expert. No whole checkpoint, and nothing to compare with yet.

| Layers | Per token | GPU at work | Host, before the first launch | Launches |
| ---- | ---- | ---- | ---- | ---- |
| Delta attention, experts | 5.8 ms | 4.6 ms | 0.72 ms | 152 |
| Latent attention, experts, after 64 rows | 7.7 ms | 7.0 ms | 0.01 ms | 709 |
| The same, after 2,100 rows | 8.8 ms | 8.2 ms | not measured | 717 |

- **Between a token's submissions the GPU waits 1 to 3 µs,** in these runs. Little is left to win there.
- **The 0.72 ms is all of `stage`,** which makes and zeroes the four next states of delta attention, 16 MiB, though the GPU overwrites them. With latent attention instead, it takes 0.01 ms. For 34 such layers it would be about 6 ms a token, if it grows with them. Zeroing alone isn't timed yet.
- **Keeping memory ready** changes nothing here: 5.80 ms without, 5.80 to 5.85 ms with all weights and experts kept ready, 5.87 to 5.97 ms with every buffer. Latent attention: 8.83, 8.83 to 8.84, 8.87 to 8.88 ms. Nothing else needed the memory, so this says nothing about pauses, or about memory that is short.

## What to do, in order

| | What costs time | Size per token | How it's tried | State |
| ---- | ---- | ---- | ---- | ---- |
| 1 | The stop in each layer with experts. A step that goes on adds a wait for its own last piece, which would bring the stop back on Metal's thread | 9.7 ms, as [measured with known picks](20-experts-on-the-gpu.md#what-was-measured) | 1, 8 and 42 layers; a failure in an early submission | **Done:** [plan 20](20-experts-on-the-gpu.md), for layers whose experts are all loaded, and in part for others |
| 2 | Latent attention copies the whole history in every layer, a launch for each earlier step | 2.7 ms at 32,000 tokens, 10.8 ms at 128,000, by the bytes moved alone | Histories of 4,000, 32,000 and 128,000 tokens, from prompts and from single steps. Copies and bytes are counted | **Done:** [plan 22](22-rows-in-place.md) |
| 3 | 130 launches per latent layer that one row doesn't need: 64 + 64 maps of heads, and 4 turns of one row, which change nothing | 1.4 ms, at 1 µs for a launch | Leave out turns of one row, then all heads in one launch, with each head's arithmetic | Open, second |
| 3b | Ranking blocks compares each with all 1,024 of its tile | 34 million comparisons per layer at 128,000 tokens | Ranking alone, against sorting a tile and merging. Ids in order, with ties and NaN | Open |
| 4 | Memory is zeroed that is overwritten whole: the next state of delta attention, scratch of experts | 0.18 ms a delta layer for `stage` as a whole, so up to 6 ms a token for 34 | `stage` alone, then a step. What `alloc` gives stays zeros | Open, first |
| 5 | Finding experts: every slot's completion is polled before its key is compared, about 1,150 times for 8 experts in 288 slots, and more with more slots. Record places are looked up for hits, too | 0.1 to 0.3 ms with 288 slots, more with thousands | Key first; then an index by expert; at 288, 1,213 and 12,000 slots | In part: an index by expert, in [plan 20](20-experts-on-the-gpu.md). Not measured; record places are still looked up |
| 5b | Delta attention's eight products, one after another, though six read the same row | 24 launches in four layers, not timed | Those that don't need each other as one, with each one's arithmetic | Open |
| 5c | Hyper-connections: six launches a sublayer | 14 launches in four layers, not timed | `expand` with the flat norm; `collapse` with the norm. A row in one threadgroup may cost more than it saves | Open |
| 6 | Router: the row is widened in a launch of its own, and scores are computed eight times over | 0.04 to 0.3 ms with the next two | Each alone: logits, ids and bytes | Open |
| 6b | Gate, up and activation are three launches, with 128 KiB between them | | One launch | Open |
| 6c | The weighted sum and the addition after it are two launches | | One launch, with the same roundings | Open |

## Smaller

| What | Size per layer |
| ---- | ---- |
| Names of kernels are joined and looked up under a lock at each launch; grids are checked again; three tables and 72 views for eight experts | 1 to 5 µs |
| A view without a length conflicts with its whole allocation, so there are more barriers than needed | To count |
| Every copy opens an encoder of its own | None for experts |
| Plans are checked again at every piece of a step | Per token |
| A signal for a part whose completion nobody waits for; waking everybody at each release; residency and freed memory handled while completions are | To count |

## What can't be won

| | Why |
| ---- | ---- |
| Less than 415 µs for a layer's 8 experts | 113 MB at the memory's peak speed. A layer takes 451 µs now. Less takes fewer bytes, or the same experts for several rows |
| The 63 µs to the GPU's start and 70 µs to the handler | The system's. Only fewer stops help |
| Spinning, high thread classes, a second queue | Tried, or 6 µs at most where somebody waits |
| What MLX computes faster in a product | Nothing: it's the same function. What it has is that picks stay on the GPU, which is 1, and one evaluation for all layers |

A submission per layer is best so far: recording all 8 before submitting costs 0.2 ms, with the same time on the GPU.
