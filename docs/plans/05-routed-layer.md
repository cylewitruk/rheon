# One routed layer, from router to result

Step 5 of the [roadmap](../roadmap.md). For each token and layer, the GPU picks experts, the CPU finds or loads them, and the GPU
computes them. In the prototype this call took about 2 ms per host, for 0.15 ms of weight traffic. This plan makes it cheaper, one
change at a time. Every byte stays the same, and each change can be switched off.

**Built** is what the next section names first, and on Metal the work behind a wait is encoded while what it waits for still runs,
and committed only once that has succeeded ([GPU queues](../design/backends.md#gpu-queues-rheon-queue)).

## What is left

Built: one launch a matrix for a layer's experts, launches that don't depend on each other together, an index of loaded experts by
number, and a GPU that finds the experts itself where all of a layer's are loaded ([backends](../design/backends.md),
[execution](../design/execution.md#cuts-and-landings)). What follows is tried alone, as a switch, and stays only if it's faster with the same
bytes.

### What costs time in a step

For one row and GLM-5's layers on Metal. What isn't linked is an estimate or a count, and they don't add up.

| What costs time | Size | To try |
| ---- | ---- | ---- |
| The GPU stops between tokens, and its clock falls. ([Keeping it awake](../benchmarks/backends/gpu-kept-awake.md) helps, for power) | [1 to 3 ms](../benchmarks/backends/model-layers.md#the-gpus-clock) for four layers after a pause | Submitting the next token before the last one is read |
| Latent attention ranks blocks by comparing each with all 1,024 of its tile | 34 million comparisons a layer at 128,000 tokens | Counting, or a threshold, as Metal's `PickBest` has for other indexes; the ids in order, with ties and NaN |
| A request looks up the places in the record of experts that are loaded, too, and allocates | 0.1 to 0.3 ms a token with 288 slots, before the index by number; not timed since | At 288, 1,213 and 12,000 slots |
| Delta attention's eight products are a launch each, though six read the same row | 24 launches in four layers | Those that don't need each other in one, with each one's arithmetic |
| Hyper-connections: six launches a sublayer | 14 launches in four layers | `expand` with the flat norm; `collapse` with the norm. A row in one threadgroup may cost more than it saves |
| The router widens the row in a launch of its own, and computes every score again for each of the 8 picks | 0.04 to 0.3 ms a token with the next two rows | Each alone: logits, ids and bytes |
| Experts' gate, up and activation are three launches, with 128 KiB between them | | One launch |
| The weighted sum, and the shared expert added after it | | One launch, with the same roundings |
| Scratch that its launches write whole is zeroed | [1 to 2%](../benchmarks/backends/launches-on-metal.md#ideas-tried) of a call | `alloc_unset` in Metal's families |
| The caller waits for a completion handler | [2 to 3%](../benchmarks/backends/launches-on-metal.md#ideas-tried) of a call | A shared event. The handler still tells of failure, and ends grants and leases |
| Commands are encoded anew each step (27) | | Encoded once, as indirect commands, with new tables |

To measure: the first touch of an expert just loaded into memory that is kept ready.

### Starting early, and long prompts

- **Starting early** ([how](../design/execution.md#cuts-and-landings)) is built, and no ready-made engine does it. It was
  [measured](../benchmarks/backends/chain-of-layers.md#starting-early-from-a-list-as-built) with sleeps for loads. Open: real loads, with none, some and
  all of the picks listed; long prompts; what `OnDemand::kept` costs; a whole model. An engine chooses by that. Then, whether all that is
  loaded can be listed, and not only the group a rule keeps.
- **Long prompts.** From a route on the device, each pick reads its expert's weights on its own. From some number of picks on, sorting them
  by expert is faster.

### Going on before it's known

The GPU goes on into the next layer although a pick was missing, and what follows does nothing, by sizes of zero that the kernel wrote.
The CPU loads what was missing, and records again from that layer. It is for models that nearly fit: several layers in a row have all
they need [seldom on two hosts, often where nearly all fits](../benchmarks/experts/picks-already-loaded.md). Not known: what a retry costs,
and whether a layer's state may be written twice in one step (appended rows may; others are to be shown). A plan of its own, after those
numbers.

### Preparing while the GPU routes

While the GPU runs a layer up to its router, the CPU has nothing to do. It could prepare what comes after the experts: combining,
the next layer's attention, and its router. Metal's queue prepares what it is given; the step driver still opens the next piece
only after the router's callback. It would open it before, and fill in the route's part after:

| Early | Only after the route |
| ---- | ---- |
| Kernels, buffers and sizes that don't depend on it: the next layer's attention and router, and the buffers that results go to | The combine's table: which row and place each result has, its weight, and which hosts sent what |
| | Access to memory, which a piece takes when it is ready to be submitted, and no earlier |

- **Nothing is submitted before what it needs has succeeded.** A submitted piece holds its memory until it ends, so a CPU that
  writes into it would wait forever. If a load fails, prepared work is dropped.
- **A layer's leases** are taken before its experts are submitted, and given back when the GPU has finished with them, not at the
  end of the token: else no slot may be left for the next layer.
- **Only a limited number of prepared pieces:** they take memory, and throwing them away costs time.

### Where a layer's time goes

In the engine, for one layer: lookup, recording, Metal's encoding, the GPU, other hosts, and the rest
([marks](01-baseline.md#where-the-time-goes)), with all experts loaded and some missing on purpose, on one host and on two, median
and p95. Measured so far: [one call and where it waits](../benchmarks/backends/launches-on-metal.md#where-a-call-waits), and [a
chain of layers](../benchmarks/backends/chain-of-layers.md), without a model. Not measured alone: the way from the GPU to the CPU
and back, on a chain of tiny kernels, by the end of submitted work, an event's callback, and a CPU that keeps looking. What is
tried first is what this says can be saved.

## Judged by

Metal's launches as built ([independent ones together, freed memory used again, one launch a matrix](../benchmarks/backends/launches-on-metal.md)) were measured on one layer and one
host. Left: each alone and all together on a second kind of host, then whole models: one sequence and several, a short and a long
prompt, loads in flight, and the peak of memory.

Time per token, and in each layer the branch that ends last: not how short one part became. GPU breaks and clock are reported. A change stays only if it is faster beyond the noise, or as fast and simpler.

## Tests

- *Same bytes,* each change on and off: numbers of picks from none to all, repeated experts, choices of weights, layouts, one to three hosts.
- *Order:* each side slow or fast at every point; replies before this host's part.
- *Failures and cancels* at every point: one slot and several misses in a row; a cancel while a slot is being filled; a failed load with work prepared behind it. Then a step that works.
- *Never stuck:* every owner dropped, in every order, with a time limit.
- *Slots:* never given away while the GPU uses them; given back layer by layer.
- *Structure:* at most one read-back per layer, and the queue is never emptied on purpose. Both are counted.

## Order of work

| | What | Needs |
| ---- | ---- | ---- |
| 1 | [Where a layer's time goes](#where-a-layers-time-goes) | Free hosts |
| 2 | A request that allocates nothing for what is loaded: the index by number is built, and a request still allocates | CPU only |
| 3 | [Preparing while the GPU routes](#preparing-while-the-gpu-routes): on the CPU backend, with all failure tests, then on Metal | CPU, then a free GPU |
| 4 | [What costs time in a step](#what-costs-time-in-a-step), a row at a time | Free GPU |
| 5 | [Starting early](#starting-early-and-long-prompts), with real loads and long prompts | Free hosts |
| 6 | [Going on before it's known](#going-on-before-its-known) | Its own numbers |
