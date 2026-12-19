# Plain engine and memory

Tracked in [#282](https://github.com/cylewitruk/rheon/issues/282).

Step 2 of the [roadmap](../roadmap.md): one conversation on one host, from a checkpoint to tokens, with its memory sized to a
budget.

**Built.** The engine, what it holds between calls, its steps and its saved points ([the plain
engine](../design/execution.md#the-plain-engine)); the [builder](../design/composition.md#builder), which checks a folder against
the model and its form and loads it with its experts' store. GLM-5.3-Flash and Qwen4-35B-A3B run through them
([status](../status.md)). Branches and forks in the engine are [plan 4](04-turns-and-prefixes.md)'s, and rounds that return
several tokens at once are [guessing ahead](../design/execution.md).

What follows is open: memory budgets first.

## Memory

The user says how much memory rheon may use on this host. Nothing is guessed. The budget **sizes** things: the expert slots, and
the room set aside to grow. It isn't a wall: nothing is refused ahead of time, and going over is reported, not stopped. Each
allocation is counted once, and the count ends with its last owner. Memory of the GPU driver and pages of mapped files are
measured and reported on their own. Budgets and counts are a crate of their own, and loading adds them up and reports them before
the first weight is uploaded.

| Part | How much |
| ---- | ---- |
| Weights other than routed experts | From the file headers; about 10 GiB for the first target |
| Loading | The largest tensor's copies that are alive at once, read, converted and uploaded |
| Conversation | States (two while a step runs), caches with room to grow, held scores |
| Moving a cache | Its old and new memory, for every cache that moves in the same step |
| Checkpoints, forks, steps that are ending | The memories and buffers they keep alive |
| One step | The plan's buffers for the largest chunk, wave results, [link buffers](#link-buffers) |
| Scratch | What is in use and what the pool keeps. It grows with the context |
| Experts, if the model has any | All of them, if they fit; else a number of slots, or what is left after everything above, but at least one |

**Room to grow is set aside first.** Slots get what is left *after* the longest conversation that was asked for. Otherwise the
first long prompt would find no memory left.

### Sizing the expert pool

Today the store's settings describe the pool: `store.slots`, or `store.gib` divided by the largest
local record's size (`rheon::builder::store`). Keep explicit sizing available as the control.

From each memory budget subtract the simultaneous peak **excluding expert slots** and any allowance for the
OS and driver still to be reserved. Include retained scratch, table caches, pinned staging and
[link buffers](#link-buffers). Count shared allocations once and separate host and device
pools where they differ. For plan 41's paged KV, count the physical pool, tables, tails, staging and any
writeback buffers. Keep per-read admission in plan 41 and helper admission in [plan 50](50-shared-engine.md#memory).
Size the remainder in whole local slots. A rank with no local records needs none. Report any shortfall
against the minimum above, even if a single required slot exceeds the remainder.

Revisit the pressure seen when [`rheon` was measured against the examples](../benchmarks/text/rheon-against-the-examples.md).
Sweep budgets and context lengths on each rank, varying one budget at a time and then both together. Compare cold prompts, growth
across a cache allocation and sustained decode. Record compression, swap and pressure where available alongside GPU start delays,
read waits, misses, bytes and token latency over the same intervals. A smaller pool can remove compression and spend the saving on
reads. Check estimates against measured peaks and test rounding around a slot boundary with uneven emulated budgets. Feed the
measured trade-off to [placement](https://github.com/cylewitruk/rheon/issues/162).

### Guessing

A step that checks guesses counts what is alive at once: the state before and the kept states after each row (about 282 MiB after a
check of two rows on GLM-5.3-Flash, [by size](../../crates/rheon-arch-glm5/docs/guessing-ahead.md#the-layer-that-guesses)), projected
inputs, final rows and scores, the layer that guesses and its cache, expert results and messages. If it doesn't fit, fewer guesses are
checked. Tested one byte below and at the peak, on each host.

### Link buffers

A limit on messages isn't a limit on memory. Each host's budget counts:

| Host | Parts |
| ---- | ---- |
| Routing rank | Link slots; what is queued (two serving ranks may need the same row); all results until they are combined, and the copy that joins them; cancelled work that is still ending |
| Serving rank | Link slots; one request, its wave's scratch, and its reply |

**A message is one request.** A link may cut it into slots, but it has to fit the largest message that an end takes (256 MiB over
`jaccl-rs`). One that doesn't is to be cut by *picks*, even within one expert, as an expert that 2,048 rows pick already has 16
MiB of results; if one pick doesn't fit, the setup is refused.

### When memory runs out

Only a real allocation that the device refuses fails a step; nothing is committed, and the error shows the table of what is in use.
Swap and memory pressure are recorded by the observer.

The sums are checked first on the real model: load it, and compare what is in use with the table.

## Waves

Today a layer asks for all the experts of a step at once, so a store with fewer slots than a chunk's picks need fails the step
(`Error::Pinned`). In waves, a rank loads and computes some of them, keeps their results, and goes on with the rest, down to one
slot. Results go to the combine in the route's order, so the bytes don't change. A budget that leaves few slots needs this, and
[prompt windows](08-prompt-windows.md) and [plan 4](04-turns-and-prefixes.md#short-follow-ups-11)'s limit build on it.

## Recorded cuts

A prompt is cut into chunks of one size. [Cases](01-baseline.md#what-a-case-says) need a second way: recorded cuts, to repeat a
run exactly where cuts change last bits (*Replay*). With them, what a failed or stopped read left unread can go on with the cuts
that were left. How far other cuts change bytes in whole models is measured, not required.

## Stopping inside a step

A read stops between chunks. Between a step's segments it isn't looked at yet, so a stop waits for a whole chunk.

## Tests not written yet

The engine's tests are its suites (`rheon-sched-single`'s `testing` module), which each family runs over its own models. Left:

- *Against steps by hand:* states and caches, not only ids; and on Metal, where today recorded bytes and the builder's engine are
  compared.
- *What is held:* every call in each state, with ties, scores that aren't numbers and several end tokens through the engine (the
  pieces are tested alone); a held token read with 15 and with 16 new ones.
- *Cut off at every point:* a failure after the held token, after the first chunk, in a segment, while it ends, while scores are
  read. Then going on gives the same result as without the failure. A failed exchange and a stop after each chunk are tested.
- *Waves:* a chunk that picks more experts than there are slots, down to one slot, on one rank and on each of several.
- *Drafts that are given:* an end token in them, right and wrong; a failure while a part is read again (`Commit::Replay`), which no
  test reaches through the engine.
- *Memory:* counts made once and ended once, also on every error path; going over the budget is reported; a device that refuses
  fails the step.
- *Building:* a store of another layout, and a layout without kernels, refused with an error. Tested today: a missing capability, and
  formats that disagree.
- *Cuts:* recorded cuts repeat a run exactly.
- *Reference cases* of [plan 1](01-baseline.md#cases-smallest-first).

## Order

| | What | Needs |
| ---- | ---- | ---- |
| 1 | Counting allocations, and the report of what is in use | CPU, then Metal |
| 2 | A pool sized to a budget, against explicit sizes | 1, free hosts for the sweeps |
| 3 | The tests above | CPU, and Metal for some |
| 4 | Waves | CPU, then a device |
| 5 | Recorded cuts | Plan 1's cases |
