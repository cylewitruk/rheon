# Plain engine and memory

Step 2 of the [roadmap](../roadmap.md). Today a test drives each step by hand. This plan gives an engine that loads a real checkpoint on one host, with all of it in memory or with experts loaded from disk, reads a prompt, writes tokens, and sizes its memory to a budget.

It is the simple, correct baseline: one conversation, one host, experts loaded when asked for. Speed comes later.

**Needs first:** rows kept in place and a small whole model on Metal (both built), and fast execution within a prompt chunk.

## What it does

| Call | What happens |
| ---- | ---- |
| `prefill(tokens)` | Reads the tokens in chunks. Says how many it has read |
| `decode()` | Picks the best next token and returns it |
| `reset()` | Starts a new conversation, also after the end or a failure |
| `checkpoint()`, `restore()` | Saves a point of the conversation, and goes back to it |

A conversation stays in memory between turns. A follow-up is another `prefill` with only the new tokens.

`checkpoint` and `restore` belong to the engine type and not to `EngineApi`, whose trait objects can't name a typed checkpoint.

### What the engine holds

A token that was picked hasn't been *read* yet. So between calls the engine holds one of these:

| It holds | `decode` | `prefill` with tokens |
| ---- | ---- | ---- |
| **Nothing** (new, or stopped between chunks) | Error | Reads them |
| **Scores** (a prompt was read to its end) | Picks | Reads them |
| **A picked token** | Reads it, then picks | Reads it with them, as the chunk setting says |
| **The end** (the picked token is an end token) | Error | As for a picked token |

- `prefill` without tokens does nothing. The end tokens are a set, from the checkpoint's config.
- *Picking:* the highest score; the lower id wins a tie. A score that isn't a number is an error.
- *Checkpoints* include what is held.

### Each step is all or nothing

A step is one chunk or one decoded token. It commits all of its parts together: what was read, and what the engine then holds. Anything that can fail, such as reading the scores and picking, happens before that.

If `prefill` fails or is cancelled in the middle:

- Chunks that finished stay read.
- The error says **how many of the caller's new tokens were read**. The picked token from before isn't counted. The caller goes on with the rest, so nothing is read twice.
- The error also carries **the cuts that were left**. `resume` goes on with those. Where cuts don't matter, a new `prefill` with the rest is the same; in Replay it is another run.
- The engine holds *nothing*, so `decode` waits until the rest is read. If no chunk finished, it holds what it held.

Cancelling is looked at between chunks and between a step's segments. A cancelled segment that is still running keeps the sequence busy until it ends, as today.

### Chunks

A `Chunks` setting cuts a prompt. It is about speed and memory, as [a row's numbers don't depend on cuts](00-numbers-and-speed.md#promises) where that has been proven. It gets the position, the held token (if any) and the new tokens.

Two come with the engine: *a fixed size*, and *recorded cuts*, to repeat a run exactly where cuts change last bits.

Only the last chunk of a `prefill` is scored.

## Memory

The user says how much memory rheon may use on this host. Nothing is guessed. The budget **sizes** things: the expert slots, and the
room set aside to grow. It isn't a wall: nothing is refused ahead of time, and going over is reported, not stopped. Each allocation is
counted, and the count ends with its last owner. Memory of the GPU driver and pages of mapped files are measured and reported on their own.

| Part | How much |
| ---- | ---- |
| Weights other than routed experts | From the file headers; about 10 GiB for the first target |
| Loading | The largest tensor's copies that are alive at once, read, converted and uploaded |
| Conversation | States (two while a step runs), caches with room to grow, held scores |
| Moving a cache | Its old and new slab, for every cache that moves in the same step |
| Checkpoints, forks, steps that are ending | The slabs and buffers they keep alive |
| One step | The plan's buffers for the largest chunk, wave results, network buffers later |
| Scratch | What is in use and what the pool keeps. It grows with the context |
| Experts, if the model has any | All of them, if they fit; else a number of slots, or what is left after everything above, but at least one |

**Room to grow is set aside first.** Slots get what is left *after* the longest conversation that was asked for. Otherwise the first long prompt would find no memory left.

### Sizing the expert pool

**Open.** At `8b0462a`, `ready::parts::store` takes `store.slots` or divides `store.gib` by the largest
local record size. Those settings describe the pool. Keep explicit sizing available as the control.

From each memory budget subtract the simultaneous peak **excluding expert slots** and any allowance for the
OS and driver still to be reserved. Include retained scratch, table caches, pinned staging and
[link buffers](03-expert-parallel.md#memory). Count shared allocations once and separate host and device
pools where they differ. For plan 41's paged KV, count the physical pool, tables, tails, staging and any
writeback buffers. Keep per-read admission in plan 41 and helper admission in [plan 9](09-helpers.md#memory).
Size the remainder in whole local slots. A rank with no local records needs none. Report any shortfall
against the minimum above, even if a single required slot exceeds the remainder.

Revisit the pressure seen in plan 40's Metal comparison. Sweep budgets and context lengths on each rank,
varying one budget at a time and then both together. Compare cold prompts, growth across a cache allocation
and sustained decode. Record compression, swap and pressure where available alongside GPU start delays,
read waits, misses, bytes and token latency over the same intervals. A smaller pool can remove compression
and spend the saving on reads. Check estimates against measured peaks and test rounding around a slot
boundary with uneven emulated budgets. Feed the measured trade-off to [placement](11-more-hosts.md#1-better-shares).

### When memory runs out

Only a real allocation that the device refuses fails a step; nothing is committed, and the error shows the table of what is in use.
Swap and memory pressure are recorded by the observer.

## Loading a model

1. Read the config and headers. If the model has experts, build their catalog.
2. **Find the kernels** for every layout in the checkpoint. One that has none is an error, as it can't run.
3. Add up memory, and report it.
4. Upload weights one tensor at a time.
5. If it has experts, make their store, from the same catalog and files.

Files are read with bounded reads. Mapping them is a choice of the caller, who promises that they won't change, as today.

## Building it

```rust
let engine = Engine::builder()
    .with_backend(metal::Backend::new()?)
    .with_model::<Glm5<Affine>>(&model_dir)?
    .with_experts(OnDemand::remaining()) // only for a model that has experts
    .with_kv(Contiguous::reserve(100_000))
    .with_budget(gib(40))
    .with_chunks(Fixed::of(2048))
    .build()?;
```

`build` does the steps above in order, so the model and the store can't come from different files. Each slot is a type parameter, and leaving out a required one doesn't compile. A model without experts has no expert slot to fill, and one that is given anyway doesn't compile. Later steps add slots.

| Crate | New | Holds |
| ---- | ---- | ---- |
| `rheon-resources` | yes | Budgets and counts |
| `rheon-sched-single` | yes | The step driver, and the engine on top of it |
| `rheon` | | The builder |

The step driver also *checks a draft that it is given*: it reads the held token and the draft in one step, works out how much is right, undoes the rest by reading again, and publishes. So the [cases with drafts](01-baseline.md#cases-smallest-first) can run early. [Guessing](07-guessing-ahead.md) adds who makes the draft, and faster ways to undo.

The step driver (stage, encode, waves, submit, publish) is below the engine, so that [conformance](01-baseline.md#who-runs-a-case) uses it too, and production builds don't need conformance.

Text in and out is the caller's. An example reads ids from a file and prints ids.

## As built first ([plan 23](23-from-the-trial.md), step 1)

The first engine does what the trial's step loop does, in rheon's crates, for any architecture. One host, one branch; experts loaded
when asked for, through a store that the caller makes; fixed chunks; greedy picks; given drafts. The builder above, forks, the model's
own guesses (plan 23, step 4) and the device's decision come after. At first, a constructor takes the parts: the backend, the model,
its config, a first sequence state, the queue, the passes and the settings.

### What the engine asks of a model

`Architecture` says how to plan and lower. The driver also needs, through strategies chosen statically, each with a no-op form:

| Strategy | Says | No-op | GLM-5 |
| ---- | ---- | ---- | ---- |
| **The step's ends** | The plan's token input; its results, named, that the host keeps after the passes rewrote it: the scores or picks of the model, and of its guess; their type and width, for picking; the model's end tokens | Required: none | The first head is the model's, the second the guess's |
| **Scoring and picking** | Whether the plan can score only the last row (`Scored::Last`), score nothing in a chunk before the last (`Scored::Nothing`), and pick on the device, with the lowerer that does (`Picker`); else every row is scored, and the host picks, or drops a chunk's scores unread | Score every row, pick on the host (as `rheon-decoder` does today) | Last row, nothing before; picks on the GPU with `Picker` |
| **Landings** | Where a plan is cut (`Cut::Submit` or `Cut::Land`), a type for a landing, and what it does on the host | No cuts | Its routers: `Glm5::cuts`, `Glm5::land` |
| **Its own guesser** | Where its input is, what the tokens after a step's rows are, whether a row waits (`waits`, `successors`), the record of a device's decision | None | `Glm5::draft_input`, `Glm5::decision`, `State::waits`, `State::successors` |

The engine lowers with the architecture's lowerer, the passes' (`rheon_plan::lowerer`) and the picking strategy's. Cuts are found on the rewritten plan. The
host lands after the head only where later work in the step needs its decision (the model's own guesser); otherwise it decides after
the step is submitted.

### The calls

| Call | What it does |
| ---- | ---- |
| `read(tokens)` | Brings the conversation to `tokens` (the whole conversation, as an agent sends it): goes back to the longest saved point that matches ([plan 4](04-turns-and-prefixes.md#as-built-first-plan-23-step-1)), and reads the rest as `Prefill` chunks, also one token alone; only the last chunk is scored. A pick that ended a prompt and wasn't returned is dropped if the tokens go on otherwise (`read(P)` again reads nothing; `read(P + output)` reads only the output). A pick that was returned is read once, with the new ones (`read(P + x + output)` reads `x`, then the output) |
| `decode()` | One token, as `EngineApi` says. After a prompt it returns the pick that ended it, which is held, not read; also an end token, once, which then stays unread. After that, a `Decode` step reads the held token and returns the next pick, which it holds |
| `decode_many(limit)` | A round ([plan 7](07-guessing-ahead.md)): with held `t` and a guess `a`, a `Verify { draft: 1 }` step reads `t a` (`stage_checked`); if the model picks `a`, it returns `a b` and holds `b` unread, else it returns its own pick and holds it. Never more than `limit`, nor past an end token |
| `check(draft)` | The same with a given draft of `k` tokens (`Verify { draft: k }`, `k + 1` rows): returns the part the model agrees with and the model's pick after it, by the same rule |
| `checkpoint()`, `restore()` | A point of the engine's state and the sequence's, together (below) |

A `Commit::Replay` (a state that can't drop rows in place) is handled, by going back and reading the kept rows again, before any token
is returned or a point is saved. A guess read after a step that finished, and turns out to be unusable, is dropped, and the next round
decodes plainly.

### What a point holds

The sequence's checkpoint and, at the same committed boundary, the engine's: the conversation's tokens so far, how many are read, and
what is held: nothing, a pick that is ready to be **returned**, or a returned token that is waiting to be **read** (the same id can be
either, so which one is kept), and a pending guess, if any. Restoring a point restores all of it.

### Marks

`rheon-observe` gets hooks from the start: a type parameter of the engine, `()` by default, called when a step begins, lands, is
submitted and finishes, with what it read. Off, a hook is an empty call. The store's and the passes' marks come with steps 3 and 4.

### Done when

On one host, the example reads the reference's prompt through the engine and gives its 128 tokens. Also, each against reading from
scratch: the same prompt asked again (nothing is read but what is held), a changed held token, a given draft that is partly right, and a
tool's output after an end token: the read position, held token and end that the table above says, and only the new tokens read.

## Measured, not required

- **How far cuts change bytes** in whole models, with the [cut test](00-numbers-and-speed.md#it-isnt-true-yet). Nothing waits for it.

## Tests

- *Engine against steps by hand:* ids, states and caches, on the CPU and on Metal.
- *The table of what is held:* every call in every row, ties, scores that aren't numbers, several end tokens.
- *Cut off at every point:* a failure or cancel after the held token, after the first chunk, in a segment, while it ends, while scores are read. Then the caller goes on with the count and cuts it got: same result as without the failure.
- *Chunks:* how far other cuts change bytes; recorded cuts repeat a run exactly; a held token with 15 and 16 new ones.
- *Memory:* counts made once and ended once, also on every error path; going over the budget is reported; a device that refuses fails the step.
- *Without experts:* a made-up dense model goes from tokens to scores with no catalog or store.
- *Building:* each missing slot (compile-fail); a store of another layout, a layout without kernels (errors).
- *Drafts that are given:* none, some and all right; an end in them; a failure while undoing.
- *Reference cases* of [step 1](01-baseline.md).

## First run of the real model

Only with the hosts free, stopping at the first surprise:

1. Load, and compare memory with the table.
2. One layer of each kind, with captured inputs.
3. A prompt of 1 token, then 16, 17 and 513.
4. 32 decoded tokens, then the other cases.
5. The workloads whose features exist.

## Not in this plan

Several conversations, several hosts, speed, guessing ahead, saving to disk, random picks.
