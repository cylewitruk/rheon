# One exchange between two hosts

**What was measured.** What a decoded row's exchange costs between a routing rank and a serving rank, before and after the three
ways to cut it: messages alone, without a model, then the trial program's decode. The hosts of the decode are an Apple M4 Max (64
GB) and an Apple M4 Pro (48 GB), linked by Thunderbolt RDMA through `jaccl-rs`; the messages' aren't named in the older record. No
revision was recorded; both came with [#20](https://github.com/cylewitruk/rheon/pull/20). The trial program is the one of [its
baseline](from-the-trial.md).

## Messages alone

A round trip of an 8 KiB request and a 36 KiB reply, as a decoded row's are. In the trial, one exchange cost about 100 µs beyond
the serving rank's work; a raw round trip, sent from and received into registered memory, takes 13 µs. Most of the rest was
software:

| What cost time | Cut by | Measured, an 8 KiB request and a 36 KiB reply |
| ---- | ---- | ---- |
| Every message fills a slot of 33 frames of 4 KiB: the hardware wants a send and its receive the same size | Slots sized to the messages: one channel with small slots for decoded rows, one with large ones for prompts | 44 µs round trip, 20 with sized slots |
| The host waits for the part before the reply to finish, then for the reply, then encodes the work that reads it | Encoding that work while the GPU and the network run, and committing it once the reply is in | From a reply to the work after it being committed: about 4 µs an exchange ([below](#decoding)) |
| Copies into and out of the channel's staging buffers, on both hosts | Messages sent from, and received into, registered GPU memory | 20.8 µs copied, 14.5 without copies; raw 14.3 |

The raw round trip is 13 µs in the text of the older record and 14.3 in its table, which doesn't say how the two differ.

**Sizes.** A request of two rows (a check of a guess) fits 5 frames. A reply of 4 results fits 9; 5 already take two slots.

## Decoding

GLM-5.3-Flash, 4 bits, after the short prompt (its length isn't said there; the trial's other runs read 283 tokens), 128 tokens,
sized slots for decoded rows (5 frames for requests, 9 for replies), through the trial program, each run twice in turn. All eight
runs gave the same tokens.

| | ms a token |
| ---- | ---- |
| Plain decoding, copied | 144.3, 148.3 |
| Guessing (the best so far), copied | 127.3, 127.6 |
| The same without copies on both hosts | 128.1, 126.0 |
| The same, and the GPU picks the best tokens | 127.6, 125.5 |

- Without copies, all of the routing rank's 342 replies landed in the arena, and the serving rank read all 2,259 requests where
  they landed and sent 342 replies from where its GPU wrote them.
- From a reply to the work after it being committed: about 0.1 ms a token, 4 µs an exchange. About 9.5 replies a token were there
  before the batch reached its wait.
- The rest is loading experts: about 93 ms a token is spent waiting for the later of the host's own experts and the other host's
  answer, and the serving rank waits about 1.9 ms a request for its experts, against 0.5 ms computing.

The trial sent the serving rank's replies from registered memory; the engine copies them
([Cluster](../../design/cluster.md#without-copies)). Slots of 31 frames for replies were tried in [the trial's
baseline](from-the-trial.md#the-baseline).
