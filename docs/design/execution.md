# Execution

## Core traits

Dispatch is static throughout. [`EngineApi`](../../crates/rheon-core/src/engine.rs) is the one object-safe trait, so an
adapter can box any engine.

| Trait | Crate | Role |
| ---- | ---- | ---- |
| `Backend` | `rheon-core` (`backend`) | Device: buffers, queues, batches, completions and host signals; allocation and row moves |
| `Queue`, `Batch` | `rheon-core` (`backend`) | A batch records commands; `Queue::commit` never blocks and returns its `Completion`. `Batch::wait` orders it after a completion; `Batch::hand_over` has work done elsewhere in between ([Backends](backends.md)); `Batch::retain` keeps a lease until it completes |
| `DeviceBuffer`, `BufferWriter` | `rheon-core` (`backend`) | A buffer handle; write access only from `&mut`; `in_use` while a writer or an unfinished command holds it |
| `Completion`, `Signal` | `rheon-core` (`backend`, `host`) | One-shot completion point and its single host producer |
| `Architecture` | `rheon-core` (`arch`) | A model: its config, `SequenceState`, expert catalog; builds a `StepPlan` per `StepShape` and lowers the blocks it owns |
| `Drive` | `rheon-core` (`drive`) | What a step driver needs beyond that: end tokens, scores, where a step is cut and what the host does at each landing |
| `SequenceState` | `rheon-core` (`arch`) | One sequence's state: checkpoint, restore, stage, publish |
| `Lower` | `rheon-core` (`lower`) | Encodes the stages it owns; lowerers compose as tuples and share one `Bindings` table |
| `ExpertStore`, `Guesses` | `rheon-core` (`experts`) | Leases of expert slots; what a lowering tells a guesser of experts ([Experts](experts.md)) |
| `MtpHead`, `Persist`, `ExactOn`, `Hinted` | `rheon-core` (`capability`) | Capability bounds, each with a compile-fail test |
| `Pass` | `rheon-core` (`pass`) | A plan rewrite that names the lowerer for the blocks it inserts. Optional cut preparation and landing callbacks are proposed in [planning and scheduling a KV fetch](https://github.com/cylewitruk/rheon/issues/350). Passes compose as tuples (`(A, B)` runs `A` then `B`, `()` is the identity) |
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

## Execution failures

An operation and its engine can fail for different reasons. [`Error::primary`](../../crates/rheon-core/src/error.rs)
follows the earliest failing part in execution order, keeping the first diagnostic on ties. `Error::fault` reports
the first observed cause that prevents reuse. An upstream wait preserves both, even when unpinning also fails.
`Error::request` rejects invalid input. `Error::contract` reports an invariant failure with known committed state.
A backend can attach a typed source with `Error::backend`, `Error::device_lost` or `Error::integrity`.
Use the typed distinction for recovery and the source chain for diagnostics. Implementations supply a
concrete error implementing `std::error::Error + Send + Sync + 'static`. The type survives erasure at
the execution boundary. Use `rheon_testing::cause` to assert its fields in tests. Display text never
determines whether work can continue.

Routing keeps scheduler configuration errors separate from execution failures. A local placement,
agreement or handshake failure keeps its typed cause. Across a link, a peer's refusal is protocol data
in `TransportError::Rejected`. Its contents do not determine whether the link was lost.

An invalid extent, element type or shape returns `Mismatch`. A missing implementation returns `Capability`.
A plan or binding violation returns `Contract`. The source identifies the specific operand, stage, value or state.
A pinned resource reports a busy sequence, slot, host range or expert store. If a staged sequence is still busy
at publication, `finish` identifies its index and discards the step.

A step checks every accepted count, sequence, decision and buffer identity before publishing the first sequence.
Failure discards staged state. If the producer cannot establish that committed state is intact, it reports
`Integrity` and the engine refuses further work.

The scheduler shares one [fault record](../../crates/rheon-core/src/health.rs) with its sequence. A rejected
operation or a dropped producer leaves it usable. Losing a required link, device or worker, an unpin panic, or
uncertain committed state permanently faults it. The caller retains the engine for inspection. New mutations
return `Faulted` with the retained cause. Both forms of reset and marking a point are fallible. While work is
retiring, reset returns `Busy` and leaves pending rollback alone. It never schedules a future reset.

`TokenEngine` and `EngineApi` expose the same read-only `Health`. Implementations record synchronous faults
before returning. Retiring steps register each completion with `report_fault_to` before releasing the staging
guard. A late fault is visible before the sequence becomes available, even without another call. Health
subscribers wake outside completion locks. Keep the subscription alive to receive the notification. Subscriptions
for the same task share a wake. Dropping the last cancels it. Subscribing after a fault wakes immediately.
Marking during retirement saves the logical checkpoint, including any pending rollback.

The single-sequence scheduler distinguishes invalid construction settings, refused requests and step contract
violations. A missing landing identifies the cut stage. A failure before publication discards the step. After
publication a result that cannot be reconciled with the conversation is an integrity fault.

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
  `ResidualExit` writes `[streams]`. Each names its part (`ResidualStep` the one it enters, the others the one they enter or
  leave), so a model whose parts join the stream by unlike kinds lowers each by its own.
- **The final row is a value.** `ResidualMerge` writes it and `Head` reads it. A draft layer reads the trunk's last streams, or
  their rows merged, as its join says: `DraftInput` joins them with the next tokens' embeddings, so the draft never reruns the
  backbone. `Best` picks each row's token on the device.
- **Shared experts** are a `FeedForward` stage beside the routed experts, joined by `Add` after the combine, so the
  shared output is added once, after the ordered, rounded routed sum; or, where the model says so (`Moe`'s `shared`,
  DeepSeek-V4.1's), a last term of the experts' `f32` sum, before it rounds. Expert parallelism rewrites only `Moe`.
  `MoeShared` is the fused form; the fusion pass that would produce it isn't built.
- **States.** One stage writes a state in a step, and any number read it: what the step writes (`ReadsStep`, only after the
  writer) or only what was kept (`ReadsKept`). A plan writes all of a sequence's states or none, and then advances nothing.
  So a rewrite gives each effect to one stage. The whole plan is checked before anything is encoded, and a lowerer gets
  a state only as its stage declared it. A decoder's part names the states it uses, each once (`Uses`), and its mixer is handed one
  held state for each, in that order. A spec names states and values, and resolving gives the names these numbers; the IR keeps
  only numbers.
- **Values a part passes** to later parts (`Passing`) live in the step from the writer to the last reader, across its cuts. A model whose
  part reads one before a part writes it, or where two write it, is refused. They aren't kept with the sequence: after a check kept in
  part, or a fork, the next step makes them again from the kept states.
- **Carried mixes.** Where a residual's settings say that a sublayer enters by the mix of the one before, or that the head reads by the
  last (`MixReads`), the stage names that mix, also past token parts. Two things are refused there: a layer that guesses beside a merge
  by the last mix, or whose own merge reads one, and the backward of a part that uses several states or passes values, or of a stage that reads a carried mix.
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
  An unowned block returns `Capability` with `LowerError::Unowned`. An owner's error is final, including a
  shape mismatch or unsupported operation. Backend alternatives belong inside that owner.
  Decoder loading, composition, plan checks and execution have separate causes. `Error::Layer` adds the
  model's layer number while preserving the underlying failure and its effect on health.
- **Values go after their last reader.** `Bindings` drops a value once the stage after its last reader is lowered, or
  that reader takes it to go on in its memory, unless a driver keeps it. About 4 GB less in a 1,024-token prompt chunk of GLM-5.3-Flash, counted from tensor sizes.

### Cuts and landings

A router's route is produced on the device during the step. `Drive::cuts` says where a plan is cut, and
`Step::encode_segmented` commits it in segments:

- **`Cut::Land`**: the host takes part. The segment is committed, then the landing callback runs at once, before the
  step waits on it, so the host can start work early. A landing that reads a device result calls `Boundary::wait()`
  first: a route landing reads the picks and binds the route; a token-id landing reads the ids; a gathered-rows landing
  finishes the host's gather and binds its buffer. The MoE block's lowering then requests local expert reads, and the
  exchange's lowering sends requests to peers. After the callback, the step waits on the segment, and what follows waits on it too.
- **`Cut::Submit`**: the next segment follows at once in queue order and runs even if this one fails, so it may write
  only the step's own buffers. At most three such segments run ahead of the host by default (`Step::run_ahead`). A training step's
  forward and backward are [cut so](training.md#a-step-in-segments) to hold less scratch memory at once.
- **Routes that stay on the device.** `Bound::DeviceRoute` and `MoeRouted` run a layer's experts from a route the host
  never reads; then the router needs no landing. A layer does so when all of its experts are loaded and stay (`Lists`), as
  it is decided before the picks are known, and the backend's kernels compute their arithmetic (`MoeRouted::takes`). A list holds the experts' leases and a table of their addresses; a pick that
  isn't on it reads nothing and fails the batch.
- **Starting early.** `MoeEarly` starts the listed experts before the route reaches the host and finishes the rest after it,
  with the same bytes. Its list is what the store's rule means to keep (`ExpertStore::kept`), pinned for the layer's
  work alone and only as far as that leaves room for the experts it may ask for. The host still asks for every pick, so a rule counts
  each once. With nothing listed, nothing is submitted. Tests run it; no ready-made engine does
  ([open](https://github.com/cylewitruk/rheon/issues/298)).

Plan, lowerers and bindings are the same across segments, and publication waits for every segment.

**The model's own guess** of the token after a step's last is made in the step. `Drive::draft` says how: in a prompt chunk the
tokens after its rows are known before (`Draft::Known`), and nothing is guessed. Otherwise (`Draft::Decided`) the step is cut
after the head: the engine reads the picks, keeps the rows that the model agrees with, binds the tokens after them, and the step
goes on to the layer that guesses. A right guess gives two picks, the first returned and the second held for the next call. A
saved point remembers its guess, and whether the model's state pairs the held pick with what it read: such a point is gone on from
only by tokens that go on with that pick.

**Its pairs.** A model with a layer that guesses keeps two more states (`rheon_states::Paired`): the guessing layer's cache, whose
entry for row `p` pairs that row with the token at `p + 1`, and the trunk's last row while its next token isn't known (the row that
*waits*), so that cache is a row behind the trunk's while one waits. A step that keeps `k` rows adds `w + k − e` pairs, `w` 1 if a
row waited before it and `e` 1 if its last kept row waits after it, as a prompt chunk's does.

- **Room is reserved at staging:** `w` plus the step's rows. All of it is filled, the room past the kept pairs with other rows
  (GLM-5's host path copies in paired rows); a pair attends to no later one, so those change nothing before them, and they aren't
  published.
- **The count is decided once,** while the step runs (`Decided { pairs, waits }`), and kept with the step. A finish that keeps rows
  keeps that count or fails (`SequenceState::accepts`); keeping none discards the step, and the waiting row and the held pick stay
  as they were.
- **One pair goes on:** every pair fills the cache; only each sequence's last kept pair goes on to the guess.
- **Published together:** the trunk's kept rows, the guessing layer's pairs and the new waiting row, all or none. A failure in the
  guessing layer, after the head, publishes nothing either.
- **Its own residual:** the join says how the guessing layer's parts join its streams (`JoinKind::Shortcut`, the trunk's kind or
  another) and what it's fed of each trunk row (`Fed`): its streams, or the row merged, every row once, the head reading its rows of
  those.
  No step crosses kinds: the trunk exits, the join makes the guessing layer's streams, and its first part enters them. The waiting
  row is as wide as what it's fed. Its rows are the trunk's width and type, for the head and the embedding they share.

**Picked on the device.** A plan made with `PlanCtx::picking`, where the model plans picks (GLM-5's, and the shared decoder's after
each head, its guessing layer's too), gives each scored row's best token (`Best`, `best_token`: the highest score, the lowest id of a tie, `NOT_A_NUMBER` for a row
with a NaN) in place of its scores; the host reads those at the cut and decides what a check keeps. Deciding on the device as well,
with no cut after the head, waits on two hosts ([#177](https://github.com/cylewitruk/rheon/issues/177)).

Optional cut preparation and landings for passes, for KV pages fetched from storage, are proposed in
[planning and scheduling a KV fetch](https://github.com/cylewitruk/rheon/issues/350).

## Sequence state

- **Facade.** `EngineApi` is a single-sequence, object-safe facade (`prefill`, `decode`, `reset`, `health`).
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
- **Identity.** A plan lowered over a sequence of another model is refused, as is the engine's point of one; a
  checkpoint of another model is handed back by `restore` and changes nothing.
- **Cancellation never blocks.** Dropping a `Submitted`, or a `Step` with committed segments, while any segment is
  unresolved hands its staged state to the sequence's retirement list; the sequence stays busy (`stage` and `restore`
  are refused) until they resolve. Dropping a `Step` that committed nothing discards its steps. A refused `restore`
  hands the checkpoint back as `RestoreError::Busy` during retirement or `Incompatible` on state rejection.
  An explicit scheduler restore returns the whole point on either refusal or a prior engine fault. Only an internal
  rollback may wait for retirement. Incompatible rollback or an uncertain publication faults the engine and stops
  retries. An incompatible caller point alone leaves the conversation unchanged.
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
  the point it went on from held. A stop is looked at only before a chunk starts, not between a step's segments, so it waits for the
  chunk under way. A check whose state can't keep a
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
  guesses for later layers, and lets the rest of the layer go on. [Planned file-backed KV](https://github.com/cylewitruk/rheon/issues/350)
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
