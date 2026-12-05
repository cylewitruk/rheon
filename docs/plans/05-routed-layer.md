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

## Maybe later

Both need a plan of their own, and only if measurements ask for it:

- **"Go" from inside submitted work.** The GPU would wait for the CPU in the middle of a submission, which saves one more round trip. Memory would have to change hands at each such point, and Metal stops work that waits too long.
- **No CPU when nothing is missing** (22), and **reusing recorded commands** (27). The GPU would look experts up itself. Other hosts still have to be told, and a miss needs a safe place to start again from.

## Judged by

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

| | What | Needs |
| ---- | ---- | ---- |
| 1 | The small program of step 0 | Can be written now. Runs on a free GPU |
| 2 | A, on the CPU | CPU only |
| 3 | B, with its fixtures | Free GPU |
| 4 | C on the CPU backend, with all failure tests, then on Metal | CPU, then a free GPU |
