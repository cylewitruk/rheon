# Prompt windows

Tracked in [#299](https://github.com/cylewitruk/rheon/issues/299).

Step 8 of the [roadmap](../roadmap.md), and tried right after step 3. A long prompt is cut into chunks. Today each chunk goes through the whole model before the next one starts. This plan takes several chunks through the model *together, one layer at a time*. Such a group is a **window**.

**Needs first:** the [plain engine](02-plain-engine.md).

## Why

The experts don't fit in memory. If a chunk of 2,048 tokens uses most of them, each chunk reads most of the model from disk again. In a window, a layer's experts are read once for all of its chunks, as far as slots and messages allow.

```text
now      chunk 1: layer 1, 2, 3 …      chunk 2: layer 1, 2, 3 …
window   layer 1: chunk 1, 2, 3 …      layer 2: chunk 1, 2, 3 …
```

**An example, not a measurement.** 100,000 tokens, two hosts at 6 GB/s each, work split evenly, and every chunk uses *every* expert (171 GB):

| | Times that all experts are read | Reading alone |
| ---- | ---- | ---- |
| One chunk at a time | 49 | About 700 s |
| Windows of 8 chunks | 7 | About 100 s |

A chunk picks 16,384 times per layer, but could use anywhere from 8 to all 288 experts. How many it really uses, and how much chunks share, is measured first. The slower host decides.

**Measured.** On GLM-5.3-Flash on two hosts, a 3,467-token prompt in one chunk took 39.6 s, against 49.1 s in chunks of 2,048 and
77.1 s in chunks of 512 ([record](../../crates/rheon-arch-glm5/docs/guessing-ahead.md)).

## Why the answer stays the same

- A chunk in a layer needs its own result of the layer before, and what earlier chunks left in *this* layer. Both are there.
- A row's numbers don't depend on [cuts or neighbours](../design/numbers.md#promises). Only the order of work changes.
- An expert's result for a pick doesn't depend on the other picks.

## One layer

1. **Attention and router,** chunk after chunk. Each chunk sees what was there before the window and what *earlier* chunks of it added, and nothing later. That goes for recurrent states and their windows, cached rows, and unfinished blocks.
2. **All routes** are read at once, after the last router.
3. **Experts in waves.** Each owner takes all the experts that any chunk needs. While one is loaded, it serves every chunk.
4. **Combine,** chunk by chunk, in the route's order. The shared expert is added once.

Every result keeps its chunk, row and place, also between hosts. An expert's work may be split over several messages. Each message holds the expert only while it runs. If it is still there for the next one, good; if not, it is loaded again.

## First version

| Kept simple | Why |
| ---- | ---- |
| Two chunks per window | Shows whether it works and how much experts are shared |
| A window ends at the end of a chunk, also early if a [saved point](04-turns-and-prefixes.md) is wanted there | No states in the middle to put together. A chunk may be cut where a point is wanted, as cuts don't matter. (In Replay they do, so there a point waits for a cut.) |
| At most one stop at the CPU per layer | As today: one for its route, none where the route [stays on the device](../design/execution.md#cuts-and-landings) |

Then the window grows as far as memory allows and pays.

## Memory

Per full chunk of 2,048 tokens, for the first target:

| What | Size |
| ---- | ---- |
| Streams between layers | 64 MiB, twice while they are rewritten |
| A layer's input, its result, and the mixes it keeps | 16 MiB each, and small |
| Expert results that aren't combined yet | Up to 128 MiB. Eight chunks: **1 GiB** |
| Recurrent states and windows | About 148 MB before the window, and as much after |
| Also | A cache that moves; scratch of recorded work; messages and joining |

Each host's [budget](02-plain-engine.md#memory) counts what is alive at the same time, also on the smaller host.

**If expert results are too much:** this model adds results in the order of expert numbers. So waves can go in that order, and each row adds up as they come. Then nothing has to wait. With several hosts, results that come too early wait. How many may wait is limited and counted, from when they are asked for. Room for the *next* one in order is always kept free, so the sum can't get stuck. This gives the same bits, and is compared with reading experts again for smaller windows.

With half of the picks on another host, 8 chunks send up to 128 MiB of rows (more, if a row goes out in several messages) and get 512 MiB of results back, per layer.

## Stopping and failing

A window is published whole or not at all. `prefill` works as [before](../design/execution.md#the-plain-engine): an error says how many new tokens were read in *earlier windows*, and hands back the chunks that are left, cut as they were. Work that is still under way ends before anything is used again.

So a cancel loses up to one window. That is a reason to limit its size.

## Overlap

While one chunk's experts are computed, the next one's attention could run. In the prototype, that took 12.7% off a long prompt, in another setup. It needs another order than the one above, where all chunks are routed before any expert starts. So it would be a second schedule: chunk 1's experts start while chunk 2's attention runs, and experts are shared by fewer chunks. It is tried only if marks then show a GPU that waits for compute and not for reads. If it isn't built, the measurement that says so is recorded.

## Code

| Crate | What changes |
| ---- | ---- |
| `rheon-core` | A prefill step may hold several chunks. Each stage knows its chunk's place and length |
| `rheon-states`, the families | A staged window that gives each chunk its exact view. A cache moves once per window |
| `rheon-layers` (`moe`) | Waves over several routes |
| `rheon-parallel-expert` | Requests over several chunks |
| `rheon-sched-single` | Cutting a prompt into windows |

## Tests

- *Same as one chunk at a time:* ids, scores, states, caches, and the token after. Windows of 1 to 5 chunks; a start in the middle of a block, and not at zero; chunks that cross `topk`; a cache that moves; short tails; 1 to 3 hosts.
- *Loads:* each expert once per layer and window, if slots and messages allow; one slot; an expert in several messages; a cancel between two of them.
- *Short chunks* at the start, in the middle and at the end, in the same window.
- *Running sum:* the lowest expert number comes last, from a slow host, with room for one result.
- *Failing:* in each layer and wave, on each host; in the second window, after the first one read a held token. Then going on gives the same scores.
- *Memory:* peaks against bounds on each host; adding up as results come, against waiting.
- *Points:* at the end of each window.

## Measured

Experts used per chunk, and by all chunks of a window; bytes read; waiting; time per prompt token by window size; what a cancel costs.
