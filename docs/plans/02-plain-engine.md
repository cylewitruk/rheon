# Plain engine and memory admission

Step 2 of the [roadmap](../roadmap.md). Today a test drives each step by hand. This plan gives an engine that loads a real checkpoint on one host, with all of it in memory or with experts loaded from disk, reads a prompt, writes tokens, and keeps its own memory within a limit.

It is the simple, correct baseline: one conversation, one host, experts loaded when asked for. Speed comes later.

**Needs first:** pieces 6 to 8 of the [build order](../design.md#build-order).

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

Two come with the engine: *a fixed size*, and *recorded cuts*. The second is for Replay, where cuts do decide last bits. It is also how a run whose independence isn't proven yet is repeated exactly.

Only the last chunk of a `prefill` is scored.

## Memory

The user says how much memory rheon may use on this host. Nothing is guessed.

**What is promised:** memory that rheon allocates stays below that number. Each allocation is charged *before* it is made, rounded as the system rounds it, and the charge ends with its last owner.
**What isn't:** memory of the GPU driver, and pages of mapped files. They are measured and reported on their own.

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

Every family and cache gives a bound for its part, next to the code that allocates. A test checks that bounds are never too low; how much too high they are is reported for typical work.

**Room to grow is set aside first.** Slots get what is left *after* the longest conversation that was asked for. Otherwise the first long prompt would find no memory left.

### When it says no

| When | What is checked |
| ---- | ---- |
| Building | All parts, for the largest chunk and the longest conversation |
| Before a `prefill` | The cuts it will really make, one by one: growth, pinned slabs, scratch |
| Before a `decode` that reads a token | The same, for one token: a checkpoint may pin the slab, or the conversation may have reached its longest length |
| Before a `checkpoint` | What it would keep alive |
| At each allocation | The charge. If this is what fails, a bound was wrong, and the error names it. The step fails and nothing is committed |

The error shows the table, and what would fit. The device can also refuse an allocation that is within the budget; that fails the step in the same way.

Swap and memory pressure are recorded by the observer. Stopping on them is a setting, off unless asked for.

## Loading a model

1. Read the config and headers. If the model has experts, build their catalog.
2. **Check the arithmetic:** the profile that was asked for has kernels for every layout in the checkpoint, and is qualified for this hardware if independence is asked for. Otherwise it is refused, with what is missing. (Replay also needs the other engine's product limits, from a file.)
3. Add up memory. Refuse here if it doesn't fit.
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
| `rheon-resources` | yes | Budgets, charges, bounds |
| `rheon-sched-single` | yes | The step driver, and the engine on top of it |
| `rheon` | | The builder |

The step driver also *checks a draft that it is given*: it reads the held token and the draft in one step, works out how much is right, undoes the rest by reading again, and publishes. So the [cases with drafts](01-baseline.md#cases-smallest-first) can run early. [Guessing](07-guessing-ahead.md) adds who makes the draft, and faster ways to undo.

The step driver (stage, encode, waves, submit, publish) is below the engine, so that [conformance](01-baseline.md#who-runs-a-case) uses it too, and production builds don't need conformance.

Text in and out is the caller's. An example reads ids from a file and prints ids.

## Promises that are still missing

- **Independence of whole models,** with the [cut test](00-numbers-and-speed.md#it-isnt-true-yet) and those around it. It includes `ExactFeedForward` on Metal, which isn't claimed yet, as Replay's rounded products add differently for other numbers of rows.
- **The draft layer's fixture** (a Phase 2 gate): one step of its parts. Guessing with it is step 7.

## Tests

- *Engine against steps by hand:* ids, states and caches, on the CPU and on Metal.
- *The table of what is held:* every call in every row, ties, scores that aren't numbers, several end tokens.
- *Cut off at every point:* a failure or cancel after the held token, after the first chunk, in a segment, while it ends, while scores are read. Then the caller goes on with the count and cuts it got: same result as without the failure.
- *Chunks:* any cuts give the same bytes on qualified paths; recorded cuts in Replay; a held token with 15 and 16 new ones.
- *Budgets:* one byte below and at what is needed, for each part; growth with no reserve; pinned slabs; loading; a device that refuses.
- *Charges:* made before, ended once, also on every error path.
- *Without experts:* a made-up dense model goes from tokens to scores with no catalog or store.
- *Building:* each missing slot (compile-fail); a store of another layout, a layout without kernels, hardware that isn't qualified (errors).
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
