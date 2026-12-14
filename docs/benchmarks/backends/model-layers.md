# A model's layers on Metal

**What was measured.** Four equal layers of GLM-5's sizes, one token at a time, the median of 100: time a token, and what makes
it. Made-up weights, 4 bits, 64 experts a layer that are all loaded and found by the GPU, *Native*, on an Apple M4 Pro (48 GB). A
layer is a quarter of it, with its hyper-connections and shared expert. No whole checkpoint, and nothing to compare with. No
revision was recorded; the sections name the change that each came with.

## By kind of layer

With [#18](https://github.com/cylewitruk/rheon/pull/18).

| Layers | Per token | GPU at work | Host, before the first launch | Launches |
| ---- | ---- | ---- | ---- | ---- |
| Delta attention, experts | 5.8 ms | 4.6 ms | 0.72 ms | 152 |
| Latent attention, experts, after 64 rows | 7.7 ms | 7.0 ms | 0.01 ms | 709 |
| The same, after 2,100 rows | 8.8 ms | 8.2 ms | not measured | 717 |

- **Between a token's submissions the GPU waits 1 to 3 µs,** in these runs. Little is left to win there.
- **The 0.72 ms is all of `stage`,** which makes the four next states of delta attention, 16 MiB. With latent attention instead,
  it takes 0.01 ms. These runs had no memory that is used again, and [most of it is new memory](#memory-for-the-next-states).
- **Keeping memory ready** changes nothing here: 5.80 ms without, 5.80 to 5.85 ms with all weights and experts kept ready, 5.87 to
  5.97 ms with every buffer. Latent attention: 8.83, 8.83 to 8.84, 8.87 to 8.88 ms. Nothing else needed the memory, so this says
  nothing about pauses, or about memory that is short.

## Memory for the next states

The layers with delta attention; three runs each. *Used again* is `keep_freed` with 2 GiB, of which 0.13 GiB was kept. *Not
cleared* is `alloc_unset`, which the state of delta attention uses. With [#19](https://github.com/cylewitruk/rheon/pull/19).

| | Cleared, as before | Not cleared |
| ---- | ---- | ---- |
| New memory (the default) | 5.79 to 5.81 ms, `stage` 0.72 | 5.19 to 5.20 ms, `stage` 0.04 |
| Used again | 4.84 to 4.88 ms, `stage` 0.07 | 4.80 to 4.81 ms, `stage` 0.002 |

- **Using memory again is the larger part:** 16% less time where states are cleared, 7% where they aren't, and 3% with latent
  attention (7.71 to 7.74, then 7.44 to 7.48 ms).
- **Not clearing** is 10% without that, and 1% with it: about 0.5 ms a token for 34 layers, if it grows with them. An earlier
  guess here of 6 ms was of runs without memory used again.

## Maps of heads in one launch

The layers with latent attention; three runs each, with memory used again. Before: the commit before this. With
[#20](https://github.com/cylewitruk/rheon/pull/20).

| | Before | Maps left out (a limit, with wrong answers) | Maps that may run at once | One launch for all heads |
| ---- | ---- | ---- | ---- | ---- |
| After 64 rows | 7.48 to 7.50 ms, 709 launches | 4.6 to 4.7 ms | 5.2 to 5.4 ms | **4.93 ms, 189 launches** |
| After 2,100 rows | 8.57 to 8.58 ms, 717 launches | | | **6.00 to 6.01 ms, 197 launches** |

64 maps ran one after another, as their views didn't say which part of a buffer they used. That was 0.6 ms a layer, not the 0.13
that was guessed from the number of launches. The bytes are those of each head alone.

## The GPU's clock

The layers with latent attention, before the maps were one launch, decoding for 12 s with a pause after each token. Times are
without the pause. The clock is the mean of three samples of 2 s, while at work. With
[#20](https://github.com/cylewitruk/rheon/pull/20).

| Pause | Maps one by one | Clock | Maps at once | Clock |
| ---- | ---- | ---- | ---- | ---- |
| None | 7.6 ms | 1578 MHz, the highest, with no idle time | 6.5 ms | 1559 MHz, idle for 2% |
| 1 ms | 9.0 ms | 1452 MHz | 8.8 ms | 828 MHz |
| 5 ms | 9.6 ms | 1225 MHz | 9.5 ms | 726 MHz |
| 20 ms | 9.7 ms | 1218 MHz | 9.4 ms | 723 MHz |

- **A GPU that stops, even for 1 ms between tokens, runs slower after it.** A faster step is hit harder: it looks like the GPU
  needs less.
- One run each, on one machine, for 12 s, so a faster step went through more tokens and a longer context. Waking the host up is a
  part of the times, which the clock alone doesn't explain. With [one launch for all heads](#maps-of-heads-in-one-launch) it isn't
  measured.
- It's where a step stops that this matters: between tokens, and where experts are loaded.
