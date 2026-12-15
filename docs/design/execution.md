# Execution

## Core traits

Dispatch is static throughout. [`EngineApi`](../../crates/rheon-core/src/engine.rs) is the one object-safe trait, so an
adapter can box any engine.

| Trait | Crate | Role |
| ---- | ---- | ---- |
| `Backend` | `rheon-core` (`backend`) | Device: buffers, queues, batches, completions and host signals; allocation and row moves |
| `Queue`, `Batch` | `rheon-core` (`backend`) | A batch records commands; `Queue::commit` never blocks and returns its `Completion`. `Batch::wait` orders it after a completion; `Batch::retain` keeps a lease until it completes |
| `DeviceBuffer`, `BufferWriter` | `rheon-core` (`backend`) | A buffer handle; write access only from `&mut`; `in_use` while a writer or an unfinished command holds it |
| `Completion`, `Signal` | `rheon-core` (`backend`, `host`) | One-shot completion point and its single host producer |
| `Architecture` | `rheon-core` (`arch`) | A model: its config, `SequenceState`, expert catalog; builds a `StepPlan` per `StepShape` and lowers the blocks it owns |
| `Drive` | `rheon-core` (`drive`) | What a step driver needs beyond that: end tokens, scores, where a step is cut and what the host does at each landing |
| `SequenceState` | `rheon-core` (`arch`) | One sequence's state: checkpoint, restore, stage, publish |
| `Lower` | `rheon-core` (`lower`) | Encodes the stages it owns; lowerers compose as tuples and share one `Bindings` table |
| `ExpertStore`, `Guesses` | `rheon-core` (`experts`) | Leases of expert slots; what a lowering tells a guesser of experts ([Experts](experts.md)) |
| `MtpHead`, `Persist`, `ExactOn`, `Hinted` | `rheon-core` (`capability`) | Capability bounds, each with a compile-fail test |
| `Pass` | `rheon-core` (`pass`) | A plan rewrite that names the lowerer for the blocks it inserts. Plan 41 adds optional cut preparation and landing callbacks. Passes compose as tuples (`(A, B)` runs `A` then `B`, `()` is the identity) |
| `MoeExperts`, `MoeCombine`, `MoeBlock`, `MoeRouted`, `MoeEarly` | `rheon-layers` (`moe`) | MoE op families. Outputs are `&mut`, so a leased expert buffer is never an output. `MoeBlock` defaults to experts into scratch, then combine; backends override it with fused kernels |
| `Model` | `rheon-decoder` | A decoder's choices (mixer, feed-forward, experts, residual, ends) as types; `Decoder<M>` implements `Architecture` and `Drive` for any `Model` |
| `State` | `rheon-states` | What a layer keeps of a sequence; `States` keeps all of a model's and publishes all or nothing |

`rheon-sched-single` is [the plain engine](#the-plain-engine): one conversation on one host, over any `Drive` model and `Pass`.

**Combine order is the architecture's.** `MoeCombine` rounds each weighted output to `T` and adds in `T`, in the order
the route carries: `Routing`'s `CombineOrder` (expert-id order, the default and GLM-5's, or pick order), set by the
architecture when it produces the route. Another architecture's exact contract can use the same op family: outputs that their experts
weighed already are added in `f32`, a shared expert's last, and rounded once (`Sum`).

## Completion points

Lanes are joined by `Completion`s. Each has exactly one producer, a committed batch or a host `Signal` (I/O, network),
and is created only together with it, so every completion resolves, once.

- **Failure propagates.** A batch that waits on a failed completion skips its remaining commands, leaves their outputs
  untouched and fails with the same cause. Within a batch, work behind a failed part may still run, so its outputs are
  unknown; the batch fails with its earliest cause and nothing is published.
- **Abandoned producers fail.** A `Signal` dropped unresolved fails its completion with `Error::Abandoned`.
- **No shared completions.** Independent producers never share one, so a read that finishes early can't satisfy the
  wait for one still in flight.
- **Commit never blocks,** so a batch may wait on work submitted later.

Every backend uses the host completions of `rheon_core::host`:

- **Metal and CUDA:** a queue's worker (`rheon-queue`) splits a batch at its waits, prepares each part while what it
  waits on runs, and commits the part only once that has succeeded; batches resolve in commit order. Waiting on a
  shared event instead of a completion handler was put off: about 2 to 3%.
- **CPU:** each queue runs its batches on a worker thread. A panicking command fails its batch and the worker keeps
  running; a stopped queue fails its queued batches.

## Step IR

The step IR (`rheon_core::ir`) is in core because `Architecture::plan` returns it. A `StepPlan` is built for one
`StepShape` (`Prefill { tokens }`, `Decode { sequences }`, `Verify { draft }`). It holds stages, each a `Block` bound to
a `Lane` (GPU, I/O, NIC or CPU), with the `ValueId`s it reads and writes and the sequence states it uses (`StateUse`:
writes, reads the step, reads what is kept). Dependencies follow from def-use.

- **Blocks are roles, not algorithms.** Delta attention and latent attention are both `Attention`; a plain residual and
  hyper-connections are both `ResidualStep`. The architecture that lowers a block knows which it is, so a new
  algorithm doesn't extend the enum; a new role does, and that is a change to core.
- **Signatures.** Each block has an operand signature (value kinds read and written, in order), fixed by its fields: how
  many values a mixer passes, whether a residual stage reads a carried mix; `validate` rejects a stage whose operands
  don't match. Value kinds: tokens, activations, residual mixes, routes, pick sets, per-pick outputs, and values a part
  passes to later parts of the step.
- **Residual blocks** carry what a hyper-connection computes before a sublayer and uses after it: `ResidualEnter`
  writes `[input, mix]`, `ResidualStep` reads `[streams, output, mix]` and writes `[streams, input, mix]`,
  `ResidualExit` writes `[streams]`.
- **The final row is a value.** `ResidualMerge` writes it, `Head` reads it, and a draft layer reads the same row:
  `DraftInput` joins it with the next tokens' embeddings, so the draft never reruns the backbone. With `decided`, the
  device also decides what a check keeps. `Best` picks each row's token on the device.
- **Shared experts** are a `FeedForward` stage beside the routed experts, joined by `Add` after the combine, so the
  shared output is added once, after the ordered, rounded routed sum; or, where the model says so (`Moe`'s `shared`,
  DeepSeek-V4.1's), a last term of the experts' `f32` sum, before it rounds. Expert parallelism rewrites only `Moe`.
  `MoeShared` is the fused form; the fusion pass that would produce it isn't built.
- **States.** One stage writes a state in a step, and any number read it: what the step writes (`ReadsStep`, only after the
  writer) or only what was kept (`ReadsKept`). A plan writes all of a sequence's states or none, and then advances nothing.
  So a rewrite gives each effect to one stage. The whole plan is checked before anything is encoded, and a lowerer gets
  a state only as its stage declared it. A decoder's part names the states it uses, each once (`Uses`), and its mixer is handed one
  held state for each, in that order.
- **Values a part passes** to later parts (`Passing`) live in the step from the writer to the last reader, across its cuts. A model whose
  part reads one before a part writes it, or where two write it, is refused. They aren't kept with the sequence: after a check kept in
  part, or a fork, the next step makes them again from the kept states.
- **Carried mixes.** Where a residual's settings say that a sublayer enters by the mix of the one before, or that the head reads by the
  last (`MixReads`), the stage names that mix, also past token parts. Two things are refused there: a layer that guesses beside a merge
  by the last mix, and the backward of a part that uses several states or passes values, or of a stage that reads a carried mix.
- **Token parts.** `TokenIds` gives the ids by which a part reads its tables, the host gathers those rows, and
  `TokenRows` adds them to the streams; `TokenStreams` is the same with tables on the device. `Router { tokens }`
  routes on tokens as well.
- **Rows from the host** come through core's `TableRows`: a gather owns its request, and writes one raw row for each id, in order.
  `rheon-experts-ssd`'s `DiskRows` reads them from disk, and `rheon-quant-fp`'s `ScaledRows` joins a table of values and one of their
  scales into `bf16` rows. The decoder's `NGrams<R>` and a model take any, and neither knows a
  platform: a loader is handed an opener, called once for each layer of n-grams with its tables' names, and the plan takes rows
  from the host only if one is given. `Infallible`, the default, is no such table.
- **Lowering.** `lower::check` validates the plan and confirms a lowerer owns every stage; `lower::encode` hands each
  stage to the first owner in a tuple of `Lower`s, the architecture first, then each pass's lowerer.
- **Values go after their last reader.** `Bindings` drops a value once the stage after its last reader is lowered,
  unless a driver keeps it. About 4 GB less in a 1,024-token prompt chunk of GLM-5.3-Flash, counted from tensor sizes.

### Planned attention stages for tiered storage

[Plan 41](../plans/41-kv-cache.md#from-the-builder-to-the-plan) proposes a read-only storage description in `PlanCtx`.
Paging can ship independently. The split stages and storage landings below depend on the
[file-backing decision](../plans/41-kv-cache.md#deciding-whether-to-build-file-backing).
The scheduler passes the builder's per-tensor choices into `Architecture::plan` before running the passes. An
in-memory call keeps one `Attention` stage, with direct or paged operands. When a tensor needs fetching, the
architecture declares the read and its consumer, and the storage pass inserts Resolve before that consumer.

| Role and owner | Reads | Produces |
| ---- | ---- | ---- |
| Select, architecture | The original activation, passed inputs and any resolved index ranges | Prepared query operands, an exact read set over named sources, and the original passed outputs available at selection |
| Resolve, storage pass on the I/O lane | A known range or a read set for a query tile | A binding for readable extents, their readiness and pins |
| Consume, architecture | Prepared operands, the original read set and the tile's resolved binding | The tile's attention output |
| Join, architecture | Tile outputs in query order | The complete attention output and any remaining passed outputs |

The read set describes ranges or references device picks with their reader-defined shape. Give it and the resolved
binding distinct value kinds and validate their def-use. Keep query/intermediate buffers as activation or passed
operands with counts declared by the split form. Each original state write has one owner (normally Select). Consume
can read staged rows. Derive indices of later users from the rewritten plan. In particular, shared picks keep their
original consumers and lifetime. A known range can be a plan input, including a range needed before Select.

For [tiled prefill](../plans/41-kv-cache.md#prefill-in-query-tiles), one Select feeds a sequence of Resolve/Consume
pairs. Each tile produces a distinct value. The architecture joins those rows in order and emits any remaining passed
outputs once. Use disjoint views of a reserved output where supported. A single tile can produce the final output
directly. The CPU fixture compares whole, split and tiled forms before adding I/O.
Each query keeps its full reduction. For dense reads the entire visible range across sources must fit at once.
Different layers or histories can reuse that capacity once earlier consumers retire.

### Cuts and landings

A router's route is produced on the device during the step. `Drive::cuts` says where a plan is cut, and
`Step::encode_segmented` commits it in segments:

- **`Cut::Land`**: the host takes part. The segment is committed, then the landing callback runs at once, before the
  step waits on it, so the host can start work early. A landing that reads a device result calls `Boundary::wait()`
  first: a route landing reads the picks and binds the route; a token-id landing reads the ids; a gathered-rows landing
  finishes the host's gather and binds its buffer. The MoE block's lowering then requests local expert reads, and the
  exchange's lowering sends requests to peers. After the callback, the step waits on the segment, and what follows waits on it too.
- **`Cut::Submit`**: the next segment follows at once in queue order and runs even if this one fails, so it may write
  only the step's own buffers. At most three such segments run ahead of the host by default (`Step::run_ahead`).
- **Routes that stay on the device.** `Bound::DeviceRoute` and `MoeRouted` run a layer's experts from a route the host
  never reads; then the router needs no landing. A layer does so when all of its experts are loaded and stay (`Lists`), as
  it is decided before the picks are known, and the backend's kernels compute their arithmetic (`MoeRouted::takes`). A list holds the experts' leases and a table of their addresses; a pick that
  isn't on it reads nothing and fails the batch.
- **Starting early.** `MoeEarly` starts the listed experts before the route reaches the host and finishes the rest after it,
  with the same bytes. Its list is what the store's rule means to keep (`ExpertStore::kept`), pinned for the layer's
  work alone and only as far as that leaves room for the experts it may ask for. The host still asks for every pick, so a rule counts
  each once. With nothing listed, nothing is submitted. Tests run it; no ready-made engine does
  ([open](../plans/05-routed-layer.md#what-is-left)).

Plan, lowerers and bindings are the same across segments, and publication waits for every segment.

**The model's own guess** of the token after a step's last is made in the step. `Drive::draft` says how: in a prompt chunk the
tokens after its rows are known before (`Draft::Known`), and nothing is guessed. Otherwise (`Draft::Decided`) the step is cut
after the head: the engine reads the picks, keeps the rows that the model agrees with, binds the tokens after them, and the step
goes on to the layer that guesses. A right guess gives two picks, the first returned and the second held for the next call. A
saved point remembers its guess, and whether the model's state pairs the held pick with what it read: such a point is gone on from
only by tokens that go on with that pick.

**Its pairs.** A model with a layer that guesses keeps two more states (`rheon_states::Paired`; GLM-5's state has the same
contract): the guessing layer's cache, whose entry for row `p` pairs that row with the token at `p + 1`, and the trunk's last row
while its next token isn't known (the row that *waits*), so that cache is a row behind the trunk's while one waits. A step that keeps
`k` rows adds `w + k − e` pairs, `w` 1 if a row waited before it and `e` 1 if its last kept row waits after it, as a prompt chunk's
does.

- **Room is reserved at staging:** `w` plus the step's rows. All of it is filled, the room past the kept pairs with other rows
  (GLM-5's host path copies in paired rows); a pair attends to no later one, so those change nothing before them, and they aren't
  published.
- **The count is decided once,** while the step runs (`Decided { pairs, waits }`), and kept with the step. A finish that keeps rows
  keeps that count or fails (`SequenceState::accepts`); keeping none discards the step, and the waiting row and the held pick stay
  as they were.
- **One pair goes on:** every pair fills the cache; only each sequence's last kept pair goes on to the guess.
- **Published together:** the trunk's kept rows, the guessing layer's pairs and the new waiting row, all or none. A failure in the
  guessing layer, after the head, publishes nothing either.

**Decided on the device.** A plan made with `PlanCtx::deciding` (GLM-5's, for a check of one sequence) has no cut after the head.
`Best` writes each row's best token (`best_token`: the highest score, the lowest id of a tie, `NOT_A_NUMBER` for a row with a NaN),
and `DraftInput { decided: true }` runs `decide` on those picks and the step's tokens: it keeps the first row and each guess that the
row before picked, up to the first it didn't, and takes the last kept row's pick as the next token. A NaN in a row it reads fails
it; one after the stop doesn't. It writes a record (rows kept, the next token, whether it failed, the index of the pair that goes
on) and the tokens after the pairs' rows, the room filled with valid tokens, also when it fails. It has no rule for an end token or a
limit: a caller that asks for the device's decision offers no guess that is one, or past it. (The plain scheduler doesn't ask for it,
and handles ends on the host.)

- **Sizes are fixed at staging.** How many pairs there are comes from the record, never from a buffer's size, as the room is
  always full. The pair that goes on is read at the index the device wrote, checked against the room.
- **Tokens the device wrote are checked there** (`Embedding::embed_written`), before the weights are read: one out of range fails
  the batch. On Metal, whose embedding kernel checks under a function constant, it reads row zero meanwhile.
- **Settling.** Once every segment has succeeded, before anything publishes, `SequenceState::settle` reads the record and checks
  it; a decision that failed fails the step. The record sets `Decided { pairs: w + kept, waits: false }`, and the host finishes
  with its count.

It is tested against the host's decision on the same picks, on the CPU and Metal, to the bytes of the next step. The plain engine
has its picks made on the device where the model can (`PlanCtx::picking`, on by default) and decides at the cut; it doesn't ask for
the device's decision.

**Planned pass landings (plan 41).** Extend `Pass` with optional preparation of cuts on the final rewritten plan
and a typed landing handler. The defaults contribute no cuts and do no work. After staging, preparation declares
candidate boundaries without pinning future reads. Tuple composition merges the passes' requests with
`Drive::cuts` and the decision cut in stage order. At a shared boundary commit once, run all owners' callbacks in
dependency order and retain the strongest cut (`Land` if any callback needs it). Dispatch each owner's payload to
its own handler. Existing model payloads keep their type. Report potential landings as an upper bound in `landings()`
and count actual boundaries in the run.

Extend segmented encoding to decide each optional storage cut at the boundary before Resolve. Try to pin the
resident range under [admission](../plans/41-kv-cache.md#budget-and-admission). Success removes only that pass's
landing request. Recompute the strongest remaining cut, continuing in the open batch if none remains. Transfer the
pin to the consuming batch or release it on abandonment. Otherwise commit the preceding segment, wait for the
selection and initiate lookup and I/O. Reuse an already landed list for later tiles of the same selection.
Resolve binds the result so Consume waits for readiness. A submission boundary can
release a previous tile's pins before the next tile needs its slots. Keep the existing segmented-step failure and
retirement rules.

## Sequence state

- **Facade.** `EngineApi` is a single-sequence, object-safe facade (`prefill`, `decode`, `reset`).
- **`SequenceState`.** Each sequence owns its state and committed position, with `checkpoint`, `restore`,
  `stage(tokens)`, `stage_checked(tokens)` and `publish(step, accepted)`.
- **Submission boundary** (`rheon_core::sequence`). A `Step` owns its batches and every sequence it advances, so staged
  state can't be separated from the batches that encode it:
  1. `Step::stage` reserves a step: its `Pending` holds the positions and memory it writes, while the committed state
     doesn't change. A sequence has at most one step outstanding, so its steps publish in order.
  2. `Step::encode` (or `encode_segmented`) lowers a plan into the step's batch. Lowering sees each sequence's
     committed state read-only, plus its staged step.
  3. `Step::submit` commits the last batch.
  4. `Submitted::finish(sequences, accepted)` waits for every segment. Only success publishes, for every sequence at
     once; any failure discards them all.
- **Guards.** Membership is frozen once a plan is encoded, and a plan is encoded at most once. Staged token counts must
  fit the shape: one per sequence for decode, the declared length for prefill, the draft plus the held token for
  verify. A plan rejected before anything is encoded leaves the step retryable but unsubmittable; a failure once
  encoding started poisons it. Every batch carries a backend-assigned `BatchId`, so a batch swapped out through
  `batch_mut` or `LowerCx::batch` is refused.
- **Cancellation never blocks.** Dropping a `Submitted`, or a `Step` with committed segments, while any segment is
  unresolved hands its staged state to the sequence's retirement list; the sequence stays busy (`stage` and `restore`
  are refused) until they resolve. Dropping a `Step` that committed nothing discards its steps. A refused `restore`
  hands the checkpoint back.
- **Dropping a sequence mid-flight** may return its memory to a pool early. This is deliberately not prevented by
  having the queue own retired state, which would need type erasure on the data plane. Safety comes from the
  memory-reuse rule: memory is not reused while its buffer is `in_use`.
- **Commit.** A checked step (`stage_checked`) keeps recurrent state after each of its rows, so any accepted prefix
  truncates in place (`Commit::Truncated`). A state that can't keep the accepted prefix answers `Commit::Replay`: the
  engine restores the pre-step checkpoint and re-reads the accepted tokens.
- **Rows stay where they are.** `Rows` keeps a sequence's rows in one memory where the backend places buffers behind
  each other (`Backend::alloc_after`, `Grown`), moved only when it is full. One attention layer after 128,000 rows:
  5.55 to 1.83 ms on an Apple silicon GPU. It replaced a tail of free rows that one state owned.
- **Shapes.** A prompt is read in chunks of at most `Settings::chunk` tokens, one step each. Where an architecture's
  exact contract fixes kernel shapes (GLM-5's does), the shapes kernels see stay fixed as occupancy changes.

## The plain engine

`rheon_sched_single::Engine` is one conversation on one host (its experts may be split over several), over any `Drive` model,
pass and queue. It reads, picks and goes back; text, requests and limits are [above it](text-and-serving.md).

**What it holds.** A token that was picked hasn't been *read* yet. So after the tokens it has read, the engine holds one of these
(`Held`):

| Held | `decode` | `read` of tokens that go on |
| ---- | ---- | ---- |
| **Nothing**: nothing was read yet, or a read stopped part of the way | Error: read first | Reads them |
| **A ready pick**: it ended a prompt, or is the second of a right guess, and wasn't returned | Returns it, reading nothing | Drops it; the same prompt again keeps it |
| **A returned pick** | Reads it and returns the next; an error if it is an end token | Reads it once, with them, if they go on with it; else it is dropped, and `read` may go back to an earlier point |

| Call | What it does |
| ---- | ---- |
| `read(tokens)` | Brings the conversation to `tokens`, which are the whole conversation, as an agent sends it: goes on from the longest saved point they start with, and reads the rest in chunks, one token too. Only the last chunk is scored. `Read` says how many tokens were reused and read |
| `decode()` | One token. An end token is returned once and stays unread, so that a tool's output after it is read as any follow-up |
| `check(draft)` | Reads the held pick and a given draft in one step; returns the part the model agrees with and its pick after that, or up to an end token; first a pick that wasn't returned |
| `checkpoint()`, `restore()`, `reset()`, `mark()` | A point of the conversation, going back to one or to the start, and saving the current one |

- **A step is all or nothing:** a chunk, a decoded token or a check is published with what the engine then holds, after its picks were
  read and found valid (a score that isn't a number fails it). If a read fails or is stopped between chunks, the chunks before stay
  read, `tokens()` says which, and nothing is held; if no chunk finished, it holds what
  the point it went on from held. A check whose state can't keep a
  part (`Commit::Replay`) reads that part again before anything is returned, and goes back to before the check if that fails.
- **A point** (`Point`) is the sequence's checkpoint and, at the same place, the tokens read, what is held, how it was chosen with
  its scores if the host has them, and the model's guess. The engine saves one at the end of each prompt and where the caller marks,
  and drops the least recently used past `Settings::points` (8). It shares its rows with the conversation, and
  its recurrent states with points at the same place.
- **Choosing** is greedy here; a runner gives each call a [chooser and a limit](text-and-serving.md#choosing-tokens).
- **`Observe`**, a type parameter that is `()` by default, is told when a step begins, is submitted and is published.

## Execution model

- **One expert-route landing per MoE layer.** In a decode step, the host lands once per routed layer for its route, after
  its router, unless the route stays on the device. Other landings are separate (a model with tables read from disk lands
  for their token ids and gathered rows even when its expert routes stay on the device). At a route landing the host reads and
  binds the picks; lowering what follows sends each owning peer its rows, issues demand reads for local misses and
  guesses for later layers, and lets the rest of the layer go on. [Planned file-backed KV](../plans/41-kv-cache.md#paying-for-a-read)
  can add a storage landing between an exact device selection and its consumer. Count backend-internal synchronization
  separately, including host validation of device picks inside a batch.
- **Judge by the latest branch.** Sending peer requests as soon as the route is known is measured, not a rule: staging
  them later shortened local work but lengthened the peer branch more, and decode got 15% slower in the reference
  prototype, on two Apple silicon hosts. A scheduling change is judged by the latest branch finish time per layer.
- **Device-side waits only on independent producers.** A GPU-side wait is allowed only on a producer that progresses
  independently of the waiting queue: an I/O lane, or a peer reply whose producing work isn't queued behind any wait
  for it. Otherwise submission is gated on the host.
- **Dependencies come from the architecture.** Each architecture declares what its router depends on (GLM-5's picks
  depend on the layer's own attention output, so nothing routes early) and its reduction order. Lookahead from an
  earlier hidden state is a guess and drives prefetch only. Going on into the next layer before its route is known is
  [put off](https://github.com/cylewitruk/rheon/issues/157): it needs its own numbers.
- **Keep the device busy.** An Apple silicon GPU lowers its clock on short kernels and gaps of about 2 ms. The host
  encodes ahead wherever the plan's dependencies and the one-outstanding-step rule allow, and the Metal backend can keep
  the GPU awake (`keep_awake`): GLM-5.3-Flash on two hosts, 181.5 to 155 ms a token
  ([measured](../benchmarks/backends/gpu-kept-awake.md)).
- **The expert call is the main cost.** Each expert-running rank's call (lookup, host–device handoff, kernels) costs
  far more than its weight traffic. On Apple silicon, one launch for all of a layer's experts brought a layer's experts
  from 1.33 to 1.06 times MLX's time, and experts found on the GPU brought 8 resident layers from 1.41 to 1.02 times.
- **Multi-row forwards.** A verify step reads the held token and the draft, so with a window of W rows drafts are
  capped at W − 1 tokens. Batching several sequences into one decode (`Decode { sequences }` over a decode window) is
  a shape the IR leaves room for; the plain engine runs one sequence.
