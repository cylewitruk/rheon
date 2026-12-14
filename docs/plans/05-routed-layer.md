# One routed layer, from router to result

Step 5 of the [roadmap](../roadmap.md). For each token and layer, the GPU picks experts, the CPU finds or loads them, and the GPU computes them. In the prototype, this call took about 2 ms per host, for 0.15 ms of weight traffic. Which part of it costs most isn't known.

So this plan measures the parts, makes two simple ones cheaper, and then tries one bigger change. Every byte stays the same, and each change can be switched off.

**Needs first:** the [plain engine](02-plain-engine.md) and [two hosts](03-expert-parallel.md), running and measured.

## What happens today

| | Who | What |
| ---- | ---- | ---- |
| 1 | GPU | Attention, then the router. The work that was submitted ends |
| 2 | CPU | Wakes up, reads the route, queues other hosts' parts |
| 3 | CPU | Finds or loads this host's experts |
| 4 | CPU | Records: copy the rows together, three products per *different* expert, one activation, then combine |
| 5 | CPU | Hands it to the queue's thread, which turns it into Metal commands and submits them |
| 6 | GPU | Starts again, after a break since 1 |

## Step 0: measure

| What | How |
| ---- | ---- |
| How fast a signal can go from GPU to CPU and back | A small program without a model: a chain of tiny kernels. Waiting for the end of submitted work, an event's callback, and a CPU that keeps looking |
| Where a layer's time goes | [Marks](01-baseline.md#where-the-time-goes) in the real engine: lookup, recording, Metal encoding, GPU, other hosts, the rest |
| When | All experts loaded, and some missing on purpose. One host and two. Median and p95 |

What follows is tried in the order of what step 0 says it can save.

## Change A: cheaper bookkeeping (22)

A lookup that copies and allocates nothing: the store keeps a table of where each expert is, and changes it in place. Leases and slots keep their rules. No GPU change.

## Change B: fewer launches (26)

Each product runs once per different expert today. Instead, one launch covers all of them, and reads for each pick where its expert is.

- **Same results:** raw results per pick, in their own places. Route weights, order and the shared expert stay in the combine.
- **A table made from leases:** for each pick, where each matrix's parts are (gate, up, down), its row, and its place. Every entry is checked on the CPU against the record's layout and the lease. The choice of weights is per product, as now.
- **Other hosts:** this host's share can be from none to all picks. The launch always has room for all, and skips empty places before it reads anything.
- **Memory the kernel reaches by address** is made resident for its queue, and is declared as used, so that nothing writes it meanwhile.

It goes behind today's `MoeExperts`, so `core` doesn't change, and a benchmark of its own compares it with today's way.

## Change C: get the next work ready early (23)

While the GPU runs a layer up to its router, the CPU has nothing to do. It can prepare what comes after the experts: combining, the next layer's attention, and its router.

**Nothing is submitted before what it needs has succeeded.** The prepared work stays on the CPU until then. So if a load fails, the work is dropped, and the GPU never waits for a disk or a network.

```text
GPU   attention+router ──┐        ┌─ experts ─ combine+next attention+router ──┐
CPU     prepare next     └ route: │ look up, load, record experts, submit      └ …
```

| Rule | Why |
| ---- | ---- |
| Each piece of GPU work is submitted only once, when the things it waits for have succeeded | No deadlock: today a submitted piece holds its memory until it ends, so a CPU that writes into it would wait forever |
| A layer's leases are taken before its experts are submitted, and given back when the GPU has finished with them | Holding them for a whole token could leave no slot for the next layer |
| Each outcome has one owner, which reports success or failure once | A cancel can't race a disk, the GPU and a network |
| A cancel stops what wasn't submitted, and waits for the rest | Their memory stays until then |
| Only a limited number of prepared pieces | Memory, and the cost of throwing them away |
| A failure may leave *staged* memory half written | It is never published |

With other hosts, their parts are queued as soon as the route is known, also if this host's experts are all loaded. The combine waits only for hosts that had work.

**What can be prepared before the route is known:**

| Early | Only after the route |
| ---- | ---- |
| Kernels, buffers and sizes that don't depend on it: the next layer's attention and router, and the buffers that results go to | The combine's table: which row and place each result has, its weight, and which hosts sent what |
| | Access to memory, which a piece takes when it is ready to be submitted, and no earlier |

`Batch::wait` already says what waits for what. Two things are new:

- *Step driver:* it opens the next piece before the router's callback, and fills in the route's part after it. Today it opens it after.
- *Metal:* commands are prepared before their wait is over, and still go through the queue in order. Built: at a wait, the commands up to the next wait or check are encoded, with their grants set out, while what is before them and what they wait for run. They are committed, in order, once their waits have succeeded, behind what is before them, which may still run; they are dropped if a wait, or what is before them, fails first. Failures are reported in batch order: an earlier part's first, preparing's last.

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
| Small things: names of kernels joined and looked up under a lock, grids checked, and tables and views made at each launch; barriers for views that don't say their part; an encoder for every copy; waking everybody at each release; a signal for a part whose completion nobody waits for; residency and freed memory handled while completions are | 1 to 5 µs a layer for the first three; the others to count | |

After these, as it may change an answer: an expert's packed rows interleaved, so that a tile reads memory in order. And to measure: the
first touch of an expert just loaded into memory that is kept ready.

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
numbers. So is **"go" from inside submitted work:** the GPU would wait for the CPU in the middle of a submission, which saves one more
round trip, but memory would have to change hands at each such point, and Metal stops work that waits too long.

## Judged by

Metal's launches as built ([independent ones together, freed memory used again, one launch a matrix](../benchmarks/backends/launches-on-metal.md)) were measured on one layer and one
host. Left: each alone and all together on a second kind of host, then whole models: one sequence and several, a short and a long
prompt, loads in flight, and the peak of memory.

Time per token, and in each layer the branch that ends last: not how short one part became. GPU breaks and clock are reported. A change stays only if it is faster beyond the noise, or as fast and simpler.

## Tests

- *Same bytes,* each change on and off: numbers of picks from none to all, repeated experts, choices of weights, layouts, one to three hosts.
- *B:* entries at the end of a record and slot; empty places; a table against today's launches, pick by pick.
- *Order:* each side slow or fast at every point; replies before this host's part.
- *Failures and cancels* at every point: one slot and several misses in a row; a cancel while a slot is being filled; a failed load with work prepared behind it. Then a step that works.
- *Never stuck:* every owner dropped, in every order, with a time limit.
- *Slots:* never given away while the GPU uses them; given back layer by layer.
- *Structure:* at most one read-back per layer, and the queue is never emptied on purpose. Both are counted.

## Order of work

| | What | Needs | State |
| ---- | ---- | ---- | ---- |
| 1 | The small program of step 0 | Can be written now. Runs on a free GPU | In part: [where a call waits](../benchmarks/backends/launches-on-metal.md#where-a-call-waits) |
| 2 | A, on the CPU | CPU only | In part: the index. A request still allocates |
| 3 | B, with its fixtures | Free GPU | Done |
| 4 | C on the CPU backend, with all failure tests, then on Metal | CPU, then a free GPU | In part: Metal prepares what is behind a wait; the step driver opens the next piece only after the route |
| 5 | [What costs time in a step](#what-costs-time-in-a-step), a row at a time | Free GPU | |
| 6 | [Starting early](#starting-early-and-long-prompts), with real loads and long prompts | Free hosts | |
| 7 | [Going on before it's known](#going-on-before-its-known) | Its own numbers | |
