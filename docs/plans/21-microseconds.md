# Where microseconds go

A list of what costs time in a decode step, found by reading the code next to the [measurements](20-experts-on-the-gpu.md#what-was-measured). Each is tried alone, as a switch, and kept only if it's faster with the same bytes.

Sizes are for one row, 42 layers with experts, 11 of latent attention and 34 of delta attention. **Measured** are only the stops. The others are estimates or counts, and don't add up.

## A model's layers, measured

An Apple M4 Pro (48 GB), 4 bits, GLM-5's sizes and made-up weights, 64 experts a layer that are all loaded and found by the GPU, *Native*. Four equal layers, one token at a time, the median of 100. A layer is a quarter of it, with its hyper-connections and shared expert. No whole checkpoint, and nothing to compare with yet.

| Layers | Per token | GPU at work | Host, before the first launch | Launches |
| ---- | ---- | ---- | ---- | ---- |
| Delta attention, experts | 5.8 ms | 4.6 ms | 0.72 ms | 152 |
| Latent attention, experts, after 64 rows | 7.7 ms | 7.0 ms | 0.01 ms | 709 |
| The same, after 2,100 rows | 8.8 ms | 8.2 ms | not measured | 717 |

- **Between a token's submissions the GPU waits 1 to 3 µs,** in these runs. Little is left to win there.
- **The 0.72 ms is all of `stage`,** which makes the four next states of delta attention, 16 MiB. With latent attention instead, it takes 0.01 ms. These runs had no [memory that is used again](19-metal-launches.md), and [most of it is new memory](#memory-for-the-next-states-measured).
- **Keeping memory ready** changes nothing here: 5.80 ms without, 5.80 to 5.85 ms with all weights and experts kept ready, 5.87 to 5.97 ms with every buffer. Latent attention: 8.83, 8.83 to 8.84, 8.87 to 8.88 ms. Nothing else needed the memory, so this says nothing about pauses, or about memory that is short.

## Memory for the next states, measured

The same layers with delta attention, a token; three runs each, the machines as above. *Used again* is `keep_freed` with 2 GiB, of which 0.13 GiB was kept. *Not cleared* is `alloc_unset`, which the state of delta attention uses.

| | Cleared, as before | Not cleared |
| ---- | ---- | ---- |
| New memory (the default) | 5.79 to 5.81 ms, `stage` 0.72 | 5.19 to 5.20 ms, `stage` 0.04 |
| Used again | 4.84 to 4.88 ms, `stage` 0.07 | 4.80 to 4.81 ms, `stage` 0.002 |

- **Using memory again is the larger part:** 16% less time where states are cleared, 7% where they aren't, and 3% with latent attention (7.71 to 7.74, then 7.44 to 7.48 ms). It is a setting, and off unless somebody sets it. It stays off by default until the kept bytes count in a limit for the whole engine.
- **Not clearing** is 10% without that, and 1% with it: about 0.5 ms a token for 34 layers, if it grows with them. An earlier guess here of 6 ms was of runs without memory used again.

`alloc_unset` is for what is written whole before it's read. A mistake there would no longer read zeros, so a test runs a model in memory full of NaN and of other conversations, and gets the same bytes. The review found that a step without tokens replaced the states by ones that were never written, also before this: it keeps nothing now.

## Maps of heads in one launch, measured

The same layers with latent attention, a token; three runs each, with memory used again. Before: the commit before this.

| | Before | Maps left out (a limit, with wrong answers) | Maps that may run at once | One launch for all heads |
| ---- | ---- | ---- | ---- | ---- |
| After 64 rows | 7.48 to 7.50 ms, 709 launches | 4.6 to 4.7 ms | 5.2 to 5.4 ms | **4.93 ms, 189 launches** |
| After 2,100 rows | 8.57 to 8.58 ms, 717 launches | | | **6.00 to 6.01 ms, 197 launches** |

- 64 maps ran one after another, as their views didn't say which part of a buffer they used. That was 0.6 ms a layer, not the 0.13 that was guessed from the number of launches.
- `turns_qvm` and `turns_qmv` take rows of heads as they are, each row with the next matrix. Nothing is turned. The bytes are those of each head alone.
- Matrices that aren't alike, unquantized, or rounded, and products with quantized ones of 64 or 128 inputs, which have a kernel of their own, are mapped one by one, now at the same time. With one row, nothing is turned either.

## The GPU's clock, measured

Four latent layers, before that, decoding for 12 s with a pause after each token. Times are without the pause. The clock is the mean of three samples of 2 s, while at work.

| Pause | Maps one by one | Clock | Maps at once | Clock |
| ---- | ---- | ---- | ---- | ---- |
| None | 7.6 ms | 1578 MHz, the highest, with no idle time | 6.5 ms | 1559 MHz, idle for 2% |
| 1 ms | 9.0 ms | 1452 MHz | 8.8 ms | 828 MHz |
| 5 ms | 9.6 ms | 1225 MHz | 9.5 ms | 726 MHz |
| 20 ms | 9.7 ms | 1218 MHz | 9.4 ms | 723 MHz |

- **A GPU that stops, even for 1 ms between tokens, runs slower after it.** A faster step is hit harder: it looks like the GPU needs less.
- One run each, on one machine, for 12 s, so a faster step went through more tokens and a longer context. Waking the host up is a part of the times, which the clock alone doesn't explain. With [one launch for all heads](#maps-of-heads-in-one-launch-measured) it isn't measured.
- It's where a step stops that this matters: between tokens, and where experts are loaded.

## Something to do for the GPU, measured

A model that waits for experts stops its GPU in every layer, and the clock falls to a third or a half of its speed. `Backend::keep_awake` gives the GPU work that nobody needs: one threadgroup, two launches of 0.5 ms under way at all times. Two hosts and the first target's checkpoint, after 283 tokens of a prompt. One run each, so small differences mean nothing.

| | Per token, mean after the first 8 of 160, 32 and 33 GiB of slots | Nothing to load: the last 8 of 40 tokens again, third time | GPU clock of the routing rank |
| ---- | ---- | ---- | ---- |
| Left alone | 181.5 ms | 150 ms | 377 to 650 MHz |
| Routing rank kept awake | | 61 ms | 1578 MHz |
| Serving rank kept awake | | 123 ms | |
| Both kept awake | 154.6 ms by a program beside it, 155.1 ms by rheon | 61 ms | 1578 MHz |

- It costs power: about 8 to 9 W on the routing rank's GPU instead of 0.8 W, and the share of the GPU that one threadgroup has. So it is asked for, and not on by itself.
- It doesn't help memory to stay [kept ready](19-metal-launches.md#memory-that-is-kept-ready): that takes work of a queue that knows it.

## Rows of a prompt in latent attention, measured

A prompt of 1,973 tokens in one chunk, on two hosts, *Native*. Each row read its own keys in launches of their own, one after another, as their views didn't say which bytes of a buffer they used.

| | A layer with latent attention | The prompt |
| ---- | ---- | ---- |
| Before | 1.5 s | 34.5 s |
| Rows at the same time | 0.6 s | 24.5 s |

Past the number of keys that a row may read, its blocks are also ranked, 16 rows at a time. That isn't measured yet: this prompt is shorter than that.

## Products of several rows, measured

A product with a quantized matrix reads its weights again for each row. MLX shares them between rows by rounding each weight first (`Rounded`), which makes a row's answer depend on how many rows are with it. `WeightArithmetic::Fused` shares them and doesn't:

- The weights are used as they are stored, in `f32`. The terms are added in an order that depends on the matrix alone, with `fma`, and nothing is contracted besides. Four rows go side by side. One row alone takes the same steps, so the bytes are equal, also between the two hosts below.
- For 4 bits, outputs in eights and inputs in 256s, a SIMD lane has the next eight inputs, and their share of the bias is added at once. Other matrices are added one value after another, in every 32nd place of a lane. That is slower, but right.
- Whole products, picked experts and experts that the GPU finds share one kernel body. Transposed products, and the maps of heads, stay `Stored`.
- GLM-5 uses it in the native profile. It isn't MLX's order: of 65,536 outputs of one layer of made-up experts, 67 differed from `Stored`'s, nearly all by one step of `bf16`.

| 133 experts of 4096 by 2048, 4 bits, made up | Stored | Fused |
| ---- | ---- | ---- |
| M4 Max (64 GB), 28 rows each | 53.6 ms | 34.9 ms |
| M4 Pro (48 GB), 28 rows each | 106.8 ms | 69.1 ms |
| M4 Max (64 GB), 1 row each | 3.9 ms | 3.8 ms |
| M4 Pro (48 GB), 1 row each | 7.4 ms | 7.5 ms |

| The first target on two hosts | Stored | Fused |
| ---- | ---- | ---- |
| Prompt of 1,973 tokens | 24.5 s | 20.6 s |
| Prompt of 3,467 tokens | 43.1 to 46.3 s | 35.8 s |
| Same first choice as another engine's answer, 256 tokens each of two cases | 241 and 244 | 246 and 239 |

One run each. The last row says only that no difference shows in so few tokens.

## What to do, in order

| | What costs time | Size per token | How it's tried | State |
| ---- | ---- | ---- | ---- | ---- |
| 1 | The stop in each layer with experts. A step that goes on adds a wait for its own last piece, which would bring the stop back on Metal's thread | 9.7 ms, as [measured with known picks](20-experts-on-the-gpu.md#what-was-measured) | 1, 8 and 42 layers; a failure in an early submission | **Done:** [plan 20](20-experts-on-the-gpu.md), for layers whose experts are all loaded, and in part for others |
| 2 | Latent attention copies the whole history in every layer, a launch for each earlier step | 2.7 ms at 32,000 tokens, 10.8 ms at 128,000, by the bytes moved alone | Histories of 4,000, 32,000 and 128,000 tokens, from prompts and from single steps. Copies and bytes are counted | **Done:** [plan 22](22-rows-in-place.md) |
| 3 | Latent attention's 64 + 64 maps of heads, and 4 turns of rows | 0.6 ms a layer | [Measured](#maps-of-heads-in-one-launch-measured) | **Done** |
| 3c | **Pauses**: the GPU stops between tokens, and for longer where experts are loaded, and its clock falls | [1 to 3 ms](#the-gpus-clock-measured) for four layers after a pause, before one launch for all heads. How long it stops isn't measured | Submitting the next token before the last one is read; something to do for the GPU while experts are loaded, and what that costs in power | In part: [something to do](#something-to-do-for-the-gpu-measured) while experts are loaded, for who asks. Submitting the next token early isn't built |
| 3b | Ranking blocks compares each with all 1,024 of its tile | 34 million comparisons per layer at 128,000 tokens | Ranking alone, against sorting a tile and merging. Ids in order, with ties and NaN | Open |
| 4 | Memory is zeroed that is overwritten whole: the next state of delta attention | 0.5 ms for 34 layers with memory used again, if it grows with them | [Measured](#memory-for-the-next-states-measured) | **Done** |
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
