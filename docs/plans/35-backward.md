# Backward passes

Training with rheon: the gradient of an objective for each trainable parameter, walked back through the same blocks, on the same
backends, stores and hosts as inference. That holds for a model held in memory and for one whose experts are read from disk on several
unequal hosts. The first use is LoRA and QLoRA, but nothing in the machinery names them: terms on products (LoRA, DoRA, VeRA),
trainable rows (prefix tuning, embeddings), trainable base matrices and biases, objectives (cross-entropy, distillation, preference
pairs, policy objectives, a router's balance, a draft head's) and optimizers (Adam, 8-bit Adam, updates from forwards only) are each a
slot that this plan fills with more than one choice, so its shapes are tried. What it leaves out is kept possible, and tried by [shape
tests](#what-stays-open).

It is step 14 of the [roadmap](../roadmap.md), to the constraints of [training](../design/training.md). Steps 5 to 10 and 13 to 19 need
nothing that isn't built; step 11's order of work by layer needs [plan 8](08-prompt-windows.md)'s windows. Whether training is *good*,
in step 12, waits on the [quality test](01-baseline.md#quality-test).

**Built,** steps 1 to 4: LoRA on a made-up Llama on the CPU, in `f32`, unquantized, one sequence a step, with one owner.

| | Described in |
| ---- | ---- |
| Backward plans derived from forward ones, expert parallelism's fragment, `Stats`, `Trains` and `TrainsPass` | [Backward plans](../design/training.md#backward-plans) |
| `Term`, `TermBack`, `LowRank`, `Stacked`, term files; terms on a composed model's parts and GLM-5's | [Terms](../design/training.md#terms) |
| The CPU's backward of what a Llama has: products, norms, the gated feed, rotations, attention's reads, plain residuals, the head's statistics in blocks | [Backward families](../design/training.md#backward-families), and the rustdoc of each |
| `rheon-train`: `Trainer`, `CrossEntropy`, `Adam`; saving a run and going on | [The trainer](../design/training.md#the-trainer), [saved runs](../design/training.md#saved-runs) |
| How close each is to its reference, and an update's time | [Records](../benchmarks/training/README.md) |

What follows is open: [what steps 1 to 4 left](#checks-that-steps-1-to-4-left), then the [steps](#order) from 5 on, whose contracts come
first.

## What is right

| Promise | For gradients and updates |
| ---- | ---- |
| **Right** | Within limits set per family, against the authors' public code differentiated by its own framework on tiny made-up models (`f32`, per stage and whole), and against numerical gradients on the CPU in `f32` |
| **Repeatable** | Every byte, for the same data, settings, chunk length, version and hardware |
| **Independent** | Every byte, on qualified paths and for a fixed chunk length, whatever the values backward reads are kept, recomputed or spilled; whatever stores hold weights and parameters (resident, on demand, read from disk) and whatever they keep; in either order of work (by sequence or by layer, on qualified kernels); and for any number of ranks and any placement. Not of the chunk length: another length sums a parameter's gradient in another grouping |
| **Forward unchanged** | An engine that trains, with no trainable terms or with each at its identity (LoRA's `B` zero), gives the plain engine's bytes; for a term that reads the base output, and for a zero bias given to a product that had none, where a test shows it, per layout and profile ([trainable terms](#trainable-terms), [biases](#trainable-base-weights)) |

Gradients don't pass through choices: which experts a router picks, which blocks an index picks, token ids. Rounding is passed through
as if it weren't there. A route's *weights* do have gradients, which flow through how
the model routes back to the router's input, also when the router isn't trained. *Native* and *Replay* are qualified apart, per
backend; a forward `Exact` claim says nothing of a backward's sums, which claim their own.

## Words used here

| Word | Meaning |
| ---- | ---- |
| **Gradient** of a value | How the objective changes with it: `dX` for `X` |
| **Trainable, frozen** | A parameter the optimizer changes, and one it doesn't |
| **Term** | What a logical product takes beside its matrix and adds to its output, with parameters of its own: a LoRA adapter is one |
| **Statistics, objective** | What a training forward measures of each row (the log-probability of its target, say), and the function of them all that training lowers |
| **Saved values** | What a backward stage reads of the forward |
| **Parameter record** | One trainable tensor set (an adapter's `A` and `B`, a base matrix, some rows of a table), its gradient sum and the optimizer's state for it, laid out as an expert's record is |
| **Trainable rows** | Rows of a table or of a state's starting rows that train, each row range a record |
| **Window** | A group of chunks run as one step, as [plan 8](08-prompt-windows.md) has them. A cache's *sliding window* is always called that in full |
| **Update** | One optimizer step, after the backward of one or more sequences; it makes a new model version |

## Where each rule lives

Each rule is set once, at the lowest layer that owns it; layers above reuse it. As a step is built, the rules it sets move into the
design documents (training.md, experts.md); this plan is closed with the last.

| Layer | Owns | Still to build |
| ---- | ---- | ---- |
| `rheon-core` (`ir`) | Each stage's backward declaration, the backward plan derived from them, what a training plan is asked for | `Router { scores }`; the draft head in a training prompt chunk |
| `rheon-core` (`capability`, `lower`, `sequence`) | Whether a model can make statistics and train on a backend, a pass train, and a state be replayed; a step that never publishes | `Replays`; captures of what a landing replaces (`Captures` keeps what terms' forwards do, in one encoding) |
| `rheon-core` (`params`) | Which parameters train and how they are leased | `ParamStore<B>`; `ParamKey`'s forms for experts, rows and base tensors (it has terms'); `Trainable` |
| `rheon-layers` (`base`) | What a term is, its backward, and where a product adds it; terms that several families take | `Decomposed` (DoRA), `Shared` (VeRA), `RowNorms`, `RowStats`, `Adam8Step` |
| `rheon-layers`, the other families | Each family's backward and its arithmetic, with defaults built from primitive backwards | The unbuilt rows of [families](#families): `RoutesBack`, `MoeExpertsBack`, `EmbeddingBack`, … |
| `rheon-states` | A state's gradient, replay into private state, and starting rows that train | The rest of `StateBack` (it has what one step wrote), `Prefix` |
| `rheon-mixers`, `rheon-decoder` | A part's backward, from its families' | `TokenPartBack`, and the mixers, feeds and joins of steps 6, 9 and 16 |
| `rheon-arch-*` | `Trains<B>` for an architecture of its own | `Glm5`'s |
| `rheon-parallel-expert` | Backward of the blocks it inserts; the backward exchange's framing (attempt, version, update, layer, chunk, range of tiles, probe and sign) and its service on a peer: parking, the room told at hello, framing and delivering the update's commands to a handler `rheon-train` gives | Its `TrainsPass` lowerer (it declares its fragment), and all of the exchange |
| `rheon-core` (`experts`), `rheon-experts`, `rheon-experts-ssd` | Stores generalized on their second use: over a key (`ExpertKey` as today, `ParamKey`) and over requests for ranges of a record, with a `Writer` beside the `Reader` (direct writes are new: spills, write-backs, targets); `ExpertKey`'s behaviour and bytes unchanged. Parameter stores; a keep rule that knows the update's reads | `ParamStore` for `Resident` and `OnDemand` with a `Writer`; `Planned` |
| `rheon-train` | A training update and its kinds, and the update protocol's commands: order of work, saving policy, objectives, optimizers, data order, saving a version | `Update`, with `Backward` and `Perturbed` as types, `Order`, `Saving`; the other objectives and optimizers; passes and an observer in the `Trainer` |
| `rheon-weights-safetensors` | Writing a checkpoint of trained base weights, as training.md says, with `Staging` | `Checkpoint::save` |
| `rheon` | Ready-made trainers | `rheon::ready::train` |

This plan owns the shared keyed stores, replacement primitives, range requests and direct I/O above.
If [live KV backing](41-kv-cache.md#code-and-order-of-work) needs them first, build that part here with plan 41
and record it in both plans. Training keeps resident `Rows` and its `StateBack`. Qualify backward and replay over
paged or backed rows separately against the resident gradients.

## The backward plan

How a backward plan is derived, and its sums' order, is [built](../design/training.md#backward-plans). What of it has no user yet:

- **Statistics apart from the head, and several roots.** A training forward may end in several `Block::Stats` and `HeadStats` stages (a
  draft head's, a router's scores), each a root with its seeds; only the trunk's `HeadStats` over tokens is lowered. Targets may be rows
  (a teacher's, for distillation), whose statistics are their distance. An objective over whole sequences (preference pairs,
  rewards with a reference) reads the whole update's statistics before it seeds any, which the trainer allows by running an update's
  forwards before its backwards; today's objectives give their seeds before the first forward.
- **Sums of the other kinds.** The trainer lowers a `GradSum` of activations only. A residual mix's gradient is the residual kind's
  own, possibly none (`Mix::Unit`); per-pick outputs' are per-pick outputs; a route's is one `f32` per pick.
- **Fused sums.** A family may add its contribution into a gradient itself instead of a `GradSum` stage: it rounds its own to `f32`
  first and adds it once, in the same order, with no fused multiply-add into the sum and no unordered atomics; tests show the bytes
  equal. A fused replacement names the places of every contribution it makes. Work that may run out of order (a pass moved the shared
  branch before the local experts) runs as it can, and a contribution that is ready early waits for its turn.
- **Expert parallelism's fragment** is declared and not lowered. It runs from the rows' `dY` and the captured route weights to
  `Back(MoeLocal)` and each `Back(Exchange)`, from their per-pick input gradients to the row gather (`Back(Dispatch)`), and from their
  per-pick weight gradients to the router's backward.
- **Experts' parameters** are known only once a route lands, so a use names a layer's expert parameters (terms, and base matrices that
  train) as a set (`ParamUse::Experts`). Two stages adding to one parameter (a matrix used twice, a shared table) are ordered by the
  plan, and so are their sums.

**Compile errors.** A model, pass or expert kind without `Trains` doesn't compile in a `Backward` update, with an `on_unimplemented`
message, and still compiles in the plain engine and in a `Perturbed` one; a model without `Stats` compiles in neither update. Today's
trainer takes no pass.

**Cuts.** A backward is segmented like a forward: it lands where the host must act, which is where it asks for experts' leases and
sends a peer its requests; the picks are known, so no landing reads a route. Today's training step is one segment.

**Planning.** `PlanCtx` carries what trains, so `Architecture::plan` lays out a training forward without `Trains<B>`. Still to come there:
the draft head in a prompt chunk ([step 16](#order)), and GLM-5's planner, which ignores it.

## Saved values

A slot of the trainer, `Saving`. Today's trainer does what `Kept` says, for a model whose forward is encoded at once: every value the
backward reads stays in the forward's `Bindings` and is moved to the backward's, and `Captures` keeps what its terms' forwards do.
Beyond that, values can't be kept in `Bindings`: a landing replaces a device route with a host one, and an exchange's output is a
placeholder whose rows the combine finds elsewhere. So the lowering that produces a value, a landing included, hands it to the capture,
through a handle that `LowerCx` and `Drive::land` carry (costing nothing in the plain engine): an owned copy or handle in the type the forward made it (activations in `T`), valid once its producer's completion succeeds, mapped from the forward
value to the backward stages that read it, and dropped once the last of them has completed. Only values a kept backward stage reads are
captured.

| Policy | What is captured | Costs |
| ---- | ---- | ---- |
| `Recomputed` | The streams where each layer starts, the routes it needs, and what a residual's backward reads of a MoE layer's output (a hyper-connection's exit does). Before a layer's backward, the forward stages that make what its backward reads run again, and no others | Part of one more forward of each walked layer |
| `Kept` | Every value a backward stage reads | The most memory |
| `Spilled<W>` | As `Recomputed`, the layer starts written to disk and read back in reverse | Each start written and read once, for updates whose layer starts don't fit |

Which is used is the trainer's choice, made from measured memory and replay cost; none is the default by rule. Under `Recomputed`, a
mixer's output (`rows × width`) may be captured instead of made again, where that is measured to pay, as a mixer otherwise runs in the
forward, its replay and its backward. An objective that reads the whole update before seeding keeps every window's captures until the
backwards run, so room for them, in memory or spilled, is sized over the whole update.

Routes (picks and weights) are captured under every policy, as the host has them after the route's landing (for `Parted`, the picks and
weights the landing made from the device's scores). A route that stayed on the device is read back after its step, off the critical
path, so backward's reads can be planned. A recomputed layer needs no route landing, and its experts can be asked for before it runs. A
recomputed router still runs, for the gradients of its weights; by Repeatable, its route is the captured one, which a test checks.
Where the host sends a recomputed value or a gradient to a peer, the segment that makes it is submitted and waited for first, as a
route landing waits today.

**Spilled layer starts** are written once each, with the same direct reads as experts and with direct writes, which are new (`Writer`,
`rheon-experts-ssd`), as write-backs' and targets' are, to a place given as data (a disk the experts aren't read from, where there is one). A
spill's buffer is freed only once its write has completed, and new spills wait when the writes in flight reach their bound; reads come
back in reverse, ahead of need. Whether a spill's writes go behind expert reads, and in whole records or pieces, is measured on the
same disk. A layer start is `rows × streams × width × size of T` bytes.

Memory for what is alive at once comes from each host's budget, beside its expert store, and the peak of each is reported: captured
values, layer starts and their gradients (`f32`, one per chunk in flight), chunk-start states, captured cache rows and recurrent
snapshots, state gradients (`f32`, per kept row of each walked layer, alive from the last chunk's backward to the first's), replay
scratch, parameter records (with `Adam` in `f32`, about 16 bytes a trainable number before staging; with `Adam8`, about 10; a trainable
base tensor's view in the model's type on top), gradient partials waiting for their turn, a perturbed copy, leases in flight and spill
buffers.

## States and layers alone

- **Layer boundaries are streams.** A training forward is planned with each layer's exit and the next one's entry as two stages
  (`ResidualExit`, `ResidualEnter`), not the fused `ResidualStep`, which gives the same bits (a decoder's plans are). So a layer begins and ends with streams,
  and a model far larger than memory can be handled one layer at a time.
- **Replaying a layer.** A recomputed layer, and a layer run alone, runs through `Replays` (`rheon_core::capability`, a bound of
  `Recomputed` and `Spilled`, so a state without it doesn't compile with them; `States` implements it for composed models, GLM-5's
  state for itself). It holds what the forward left, without a step that could publish. The forward captures each cache's rows of the
  chunk, before a sliding window trims any; a replayed layer reads its own and other layers' rows from that capture, also when it is
  replayed alone. What a writer's kernel writes in a replay (rows, a next latent, an index's keys, a recurrent state) goes to private
  scratch, staged after the chunk's starting state and discarded; a recurrent state is run again from the chunk's start there. The
  check that a plan writes all of a sequence's states or none is a step's; a replay isn't one.
- **Across chunks.** A sequence longer than a chunk is read chunk by chunk, keeping the state at each chunk's start. Backward walks the
  chunks in reverse. `StateBack<B>: State<B>` (`rheon-states`) gives a state's gradient type: one per kept row for a cache, a tensor of
  the state's size for a recurrent one. Within a chunk, the gradient of what the chunk read of the incoming state, what it wrote, and
  the outgoing state are kept apart; the outgoing state's gradient comes from the later chunk, and every reader of a shared state adds
  to it. The last chunk's is absent.
  Built: the gradient of what one step wrote (`StateBack::Written`), which the step's readers add to and its writer takes.

## Order of work

A slot of the trainer, `Order`. Today's trainer is `BySequence` with one chunk a sequence, and its records have one use each, so their
partials are added by sequence in data order, the first level of the fold below.

| Order | Forward | Backward |
| ---- | ---- | ---- |
| `BySequence` | Each chunk of each sequence through every layer, in data order | Each sequence's chunks, last first, through every walked layer, last first |
| `ByLayer` | A window of the update's chunks, sized from the budget, through layer `L` (a sequence's chunks in order) before layer `L + 1` | Layer by layer, last first; in each, the window's sequences in data order, a sequence's chunks last first |

- **`ByLayer` is a window,** in [plan 8](08-prompt-windows.md)'s sense, over chunks of one or more sequences: one step that holds
  several chunks, gives each its exact view of the states, and publishes all of them or none. It waits for plan 8's windows, and only
  goes where the states allow it: a layer that reads what a later layer keeps can't run ahead of it, so such a model trains
  `BySequence`.
- **Each expert read once a direction, per window.** A layer's experts are read once for the window's forward and once for its
  backward, given room for the owner's union of the window's picks and leases that last across the messages a layer is split into, or
  waves over them in a fixed order as plan 8 does, which may read an expert again between messages; recomputing a layer and its
  backward share those leases. `BySequence` reads them again for each chunk, unless they are still held.
- **The same bytes, on qualified kernels.** Each chunk's contribution to a parameter, for each of its logical uses, is a partial of its
  own: one fold over the chunk's rows in the family's order, never grouped with another chunk's rows. Where an expert's rows of one
  chunk come in several messages, its owner goes on with the same fold across them, in row order, instead of adding a subtotal per
  message; local and remote runs use the same tiles of rows, whatever the transport does. Each such message names its range of tiles; a
  serving rank that gets a later range first parks it, in room its budget counts, and goes on taking messages until the one before
  arrives, so it never waits inside a request for another. Parking room is the receiver's, given out as byte credits: a sender spends
  credits for what it sends, the receiver keeps room for the next range it needs and returns credits only when a parked range's storage
  is freed, and one expert-chunk's ranges are sent in order. So the room can't fill before the awaited range is taken, however many
  senders there are. Partials are folded on the record's owner in two levels, under both orders: for each use, the chunk partials by
  sequence in data order, a sequence's chunks last first; then the uses' sums in the order backward visits the uses. A record with one
  use (any term of one product) has the first level only. Under `ByLayer` a partial that comes early waits for its turn (an update `W1
  = [A0]`, `W2 = [A1, B0]` adds `A1`, `A0`, then `B0`). Room for the next partial in canonical order is kept free before early work is
  let in, or early partials are spilled, so the fold can't get stuck: the rule plan 8 keeps for ordered expert results. A partial that
  comes in its turn need not be stored whole: on a qualified kernel, each element finishes its fold over the chunk's rows, is rounded
  to `f32`, and is added once to its use's sum, tile by tile, in the kernel's last step; a fold is never seeded with the sum. A fold
  left unfinished between a chunk's messages, and a partial that comes early, are stored, and for a trainable base matrix either is as
  large as the matrix: the budget counts the peak of unfinished folds, and a `ByLayer` window holds whole sequences where it allows, so
  fewer partials come early. For activations, rows of several chunks run together only in calls whose bytes for a row don't depend on
  the others (their `Exact` forms); elsewhere, and in *Replay* (whose rounding depends on a chunk's length), each chunk runs alone, so
  each keeps its own arithmetic. Each chunk's request to a peer has its own identity.
- **Links.** In a layer, one chunk's exchange with a peer overlaps the next chunk's local work, up to a bound of requests in flight.
- **Its cost** is the layer starts of the window, and in backward their `f32` gradients: the window's size is set from the budget. A
  sequence that spans windows keeps its earlier windows' captures and chunk-start states until its last window's backward, so they, the
  state gradients and the chunk-start states are sized over all sequences alive at once, pages they share counted once, not by the
  window.
- **Stepping on completion.** When a window holds the whole update and the optimizer gathers nothing first (no `ClipGlobal`), a record
  is stepped as soon as its owner has closed it: every use of it (a tied head's embedding use too) and every chunk has folded, no
  device write to it is pending, and the plan has no stage left that adds to it, which also closes records nothing touched (`Adam`
  steps them, or counts them for its catch-up; `LazyAdam` doesn't) and, for rows, each row. Clipping per record works on whole records,
  and `Adam8` on whole blocks of its own, so a record of rows whose range splits a block waits for the block. The update's final
  command then only checks and publishes what was stepped early, and steps the rest. The step writes in place only ranges proven
  private: no later stage of the update reads or writes them (a `dX` that reads the matrix, a replay, a reference or a probe), and no
  version that can still grant a lease reaches them, whether or not a reader of it has leased them yet. Otherwise the step detaches the
  working range first, leaving the old bytes to that version, or waits for the update's end. The working file isn't a version: a
  version is what an update publishes and a save keeps, and a failed update rebuilds the working file from the last save, after every
  owner has drained and fenced the failed attempt's reads and writes. As it applies only with one window and no `ClipGlobal`, whether
  it pays is measured. A record that stays leased from its first partial to its step never writes its gradient sum back; one evicted
  before writes it back and reads it again. The bytes equal a step at the update's end.
- **Shared lower layers.** Forwards of one sequence that differ only from some layer on (a reference with terms off or of an older
  version, the signs and probes of a `Perturbed` update) run the layers below the first parameter or state in which they differ once,
  and branch there. What is shared is only finished, unchanging output of calls whose inputs, positions, state reads, arithmetic and
  lowering are the same for every branch: the streams and state rows it reads, not copies. Each branch has its own version identity,
  pending writes and publication; the shared part runs with the training branch's captures, kept until its last backward reader, as a
  trainable term at its identity still needs them for its gradients. After the branches part, a frozen matrix may run their distinct
  rows together, as any rows, and a result is reused only for identical inputs. Each branch keeps the call shapes it would have had
  alone. A trainable prefix, embedding or early router term moves the branch down to it.

## Families

The conventions of a backward family are [built](../design/training.md#backward-families), with those a Llama needs, on the CPU.

- **A `bf16` form** of an activation's gradient, which is `f32` today, is an option for later, if measured.
- **`MoeBlockBack`** defaults to `MoeCombineBack`, then `MoeExpertsBack`. Backends override composites with fused kernels of the same
  roundings. One whose forward groups products its own way (Metal's stacked gate and up) overrides the backward with it, or that
  backward isn't qualified there.
- **`LinearBack` on a GPU.** Today's `matmul_transposed` has one type for activations and rows, so it can't say that `dY` and `dX` are
  `f32` while the weights round to the forward's type. `LinearBack<Q>` takes the two apart and reuses `matmul_transposed`'s kernels
  where they mean the same. A paletted matrix goes through the product contract's one read decision ([how
  a matrix is stored](../design/backends.md#what-every-backend-provides)), which gains `LinearBack` as an operation: read in place, or decoded to its
  plain layout first, as every product is. Metal ties a product's activation type to its scales', so Metal and CUDA need kernels for
  `LinearBack` on their plain affine layouts. It is qualified per backend, layout, arithmetic and type, for leased expert records too.
- **A fold across messages.** `LinearGrad`'s fold goes on across the messages of one chunk and is finished at the chunk's end, its
  partial going to the owner's two-level fold.

| Family or part | Backward | First needed by |
| ---- | ---- | ---- |
| `Add` | Each input's gradient is its output's | The shared branch of routed experts |
| `Scaled` feed (a gated feed and a gate of its own) | `FeedBack`, over the same composed steps as `Gated`'s | Qwen3.5, Qwen4 |
| `Residual<K>` | `ResidualBack<K>`, per kind | `GatedStreams`, `HyperConnections` (`Plain` is built) |
| `MoeCombine`, `MoeExperts`, `MoeBlock`, `ExpertSteps` | Per-pick input gradients; route-weight gradients | Routed experts |
| Routes (`Routes<B>`: `Fused`, `Parted`, `Packed`) | `RoutesBack<B>`: scores made again for the fixed picks, from the route's gradient (and its scores' statistics' seeds) to the router's input and its product's term | Qwen3.5 (`Parted`), Qwen4 (`Packed`), GLM-5 (`Fused`) |
| `DraftJoin` (`StreamJoin`; GLM-5's own) | Into the trunk's final rows and the next tokens' embeddings | Training the layer that guesses |
| `NGramIds`, `StreamGate`, `ShortConv` (Qwen4's n-gram part) | No gradient to tables or ids; the gate's and the norms' gradients flow on into the incoming streams | Qwen4 |
| `GatedDelta`, `DeltaAttention` | Through rows of a chunk, and the state between chunks | Qwen3.5, Qwen4, GLM-5 |
| `LatentAttention`, `AttendPicked`, `PoolKeys` | Through what was read, sliced and transposed maps included; the index's picks have none. With it, a trait for a reading's backward: only attention by `Sources` has one | GLM-5, Qwen4 |
| `Embedding` | `EmbeddingBack`: each row's gradient added into its token's table row, rows in order | Trainable rows, tied heads |

**Routed experts.** The experts' backward (`MoeExpertsBack`) takes the rows' input `x`, each row's output gradient `dY` (unweighted),
and each pick's weight, and gives per pick its input gradient (`w · dY` through the expert) and its weight's gradient (`dY` dot the
pick's output, made again in the same call). So a pick of weight zero still gets its weight's gradient, and no pick's output has to be
kept or sent. The per-pick input gradients are a per-pick value (`Partial`): `Back(Dispatch)` gathers them into rows, per row in the
route's combine order, as one contribution in the MoE block's place. The layer's input gradient takes its contributions in backward's
visiting order of the unrewritten plan, shared branch, experts, router, on one rank and on several; the experts' is one contribution,
gathered in route-combine order. Experts with neither terms nor trainable base
matrices add to no parameter gradient; those with trainable base matrices add `dW` for them.

**Statistics.** The trunk's head has its statistics, whole or in blocks, forward and backward. Still to come:

- **Where a product's bytes for a row depend on the call's width** (*Replay* on Metal), a head keeps the chunk's call, and then holds a
  whole chunk's scores; blocks are taken where a test shows they don't.
- **A backend's tiled form** takes the vocabulary in tiles and never holds a row of scores whole, and is qualified against the default.
- **A trainable head's matrix** goes on with one fold across the blocks, in row order, finished at the chunk's end, so its gradient's
  bytes don't depend on the block size or the path: `EndsBack` does it, and the model trains it with [base
  weights](#trainable-base-weights).
- **GLM-5's head,** in its crate, through `Stats<B>` and `Trains<B>`.
- **`RowStats`** gives rows' statistics against target rows (their distance, the divergence of their scores), for distillation.

## Trainable terms

What a term is, its backward, where it is added and its files are [built](../design/training.md#terms), with LoRA. What trains beside a
frozen matrix belongs to a *logical product*, named by its matrix, not to a weight format. Still to build:

- **What a term reads and where it is used.** A term that reads the base matrix names the views it needs (whole, a slice, transposed,
  a leased expert record), and a family offers only those it can give. A term names the uses it implements (plain, sliced, transposed),
  since its own transpose isn't the base's; a term on a use it doesn't implement doesn't compile, and which products have one is model
  data checked when the model is built.
- **A choice of two term types.** A model's products take one term type, which may be a choice of two (as `Either` is for mixers).
- **A biased product whose term reads `base`** (refused today): `base` is the product without its bias, the matrix and the bias run
  apart, the bias is added after the term, unscaled, and identity gives the base's bytes only where a test shows it, per layout and
  profile.
- **A model whose contract adds a term inside the rounding** needs a kernel that does: only the CPU has one, and not for a
  biased product.
- **Terms that share an input** run together on the CPU ([`Stacked`](../design/training.md#terms)), with `x · Aᵀ` kept. Metal's and
  CUDA's kernels for it, their launches and time are step 10's; Metal's fused feed keeps its own grouping, and keeps nothing, until then.
- **Whole kernels.** A family that is one kernel without a composed default (`LatentAttention`, `DeltaAttention`, `GatedDelta`) has
  terms on its inner matrices only once a backend's kernel takes them; that is part of step 9 for each, not of step 3.
- **One logical matrix, many uses.** A matrix used in slices or transposed (GLM-5 slices one key-and-value map per head and applies the
  key part transposed) has one term: each use applies its slice and orientation of it, and every use adds to the one record's
  gradients, `A`'s shared ones included. Its only user today is GLM-5's key-and-value map, inside latent attention's one kernel, so it
  comes with step 9, as that kernel takes terms.
- **A leased record.** Parts lend their terms as `Terms<&T::Record>`, so that records leased from a parameter store fit the same calls.
- **Term files** of GLM-5: its records are written and read, but it lacks `SavesTerms`, which comes with its first run. `ParamKey` gains
  experts' and rows' forms with their users, and files follow.
- **Experts:** routed experts take terms in step 6, with the leases of
  [parameters](#parameters). The base record comes from the expert store, the term's from the parameter store, under the same key,
  asked for together so their waits overlap, and each matrix's term is added inside the expert, where its product is: gate and up
  before the activation, down after it.
- **The router's matrix** is a logical product like any other, so a term on it trains the router; its term is added before the pick, so
  trained scores pick, and its picks still have no gradient. `Parted` takes router terms in step 6, as its scores are a product's
  output on the device; `Fused` and `Packed` in step 15, once their kernels add a term's output to the scores before they pick.
- **The shortcut's products** (hyper-connections) take terms with step 9.
- **Terms to build,** each against its method's public reference code:

| Term | `t` | Reads | Tries |
| ---- | ---- | ---- | ---- |
| `Decomposed` (DoRA) | `(m / ‖W + s · B · A‖ − 1) ⊙ base + (m / ‖W + s · B · A‖) ⊙ s · (X · Aᵀ) · Bᵀ`, per output row; the bias, if any, added after, unscaled | `x`; `base`, the product *without* its bias, which a term is always given; the base's row norms (`RowNorms`, once, from the frozen matrix in `f32`); and `A` through the base's own product (`A · Wᵀ`) for the norm's cross term | A term that reads the base matrix and output. As its authors' code does, the norm is a constant in backward; the scaled gradient of `base` goes into the matrix's backward, and the bias gets its ordinary one |
| `Shared` (VeRA) | `Λ_b · B · Λ_d · A · x` | `x`; frozen `A` and `B`, made from a seed and sized for the largest product, each product reading their slices, as its reference code does; the seed and sizes are saved with the terms | Frozen records with many uses, sliced; trainable vectors |

`RowNorms` is a family with kernels for dense and affine matrices, paletted ones through the same read decision. DoRA's denominator
changes only when `A`, `B` or the base view does, so it is kept with the term's record as part of the version, made before its first
use and again when one of them has changed: for a term of a part, after the step; for an expert's, at its next demand, while the base
record is leased anyway, so no update reads every expert for it. A `Perturbed` forward whose probe changes `A`, `B` or the base view
makes a private one for its sign and probe. Biases (BitFit) aren't a term: they are base tensors that train ([trainable base
weights](#trainable-base-weights)). Terms are another model version ([model identity](../design/training.md#model-identity)).

QLoRA is a quantized base with `LowRank` terms, LoRA a `Dense` one. Running with an adapter made elsewhere is
this section with frozen terms.

## Trainable rows

- **Row keys.** A `ParamKey` may name rows of a table (an embedding, a head tied to it) or the starting rows of a state. A record holds
  a range of rows, for storage; *touched* is tracked per row, whatever the range, so `LazyAdam` steps only rows that were used. Changed
  rows of a record are written back together.
- **Tables.** `EmbeddingBack` adds each row's gradient into its token's row, rows in order; a token that appears twice adds twice, in
  row order. A trainable table is a trainable base tensor ([below](#trainable-base-weights)). A `LowRank` term on a table keeps the
  head's convention for a matrix `[vocab, width]`, `ΔW = s · B · A` with `B` of `[vocab, rank]` and `A` of `[rank, width]`: the head
  reads `s · (X · Aᵀ) · Bᵀ`, and the embedding of token `t` reads `E[t] + s · B[t] · A`. So `B` is a table of row records and `A` one
  record, under the same keys for a tied head and embedding, whose two uses fold as any record's.
- **Prefix rows.** A cache state may start from rows that train (`Prefix`, `rheon-states`): `n` rows of keys and values for a layer, as
  that layer's cache keeps them (keys already turned, at positions `0` to `n − 1`), and the sequence's tokens at positions from `n` on.
  They belong to the state that writes the layer's cache, so the layers that read it read them too; a sliding window never drops them.
  Once one has dropped rows after them, what a row reads is two spans apart, the prefix and its causal tail: attention reads keys as
  positioned spans (today `KeyedRows` has one first place, from which every range is counted), the visible set is the prefix and the
  tail, a row in both counted once, in the same order in a forward, its replay and its backward. Their gradients are those `StateBack`
  gives kept rows, from every reader, after the first chunk's backward. A recurrent state may start from a state that trains, the same
  way. The prefix is part of the model's version: a sequence started from one is refused by a model of another, and prefixes of one
  version are shared, never copied, by the sequences that start from them.
- **Tables read on the host** (Qwen4's n-gram tables from disk) don't train here ([what stays open](#what-stays-open)).

## Trainable base weights

- **`Trainable`** marks a base tensor that trains: an unquantized matrix, a bias or a table. Its record holds it in `f32` (the master
  copy), its gradient sum and the optimizer's state. A quantized matrix doesn't train: the format may hold a matrix either way (MLX's
  affine format leaves some unquantized), so this is checked per matrix when the model is built, and a quantized one is refused. The
  rest of the model stays as it is.
- **What the model reads** is a view of each trainable tensor in its own type and layout: a resident matrix, a tied table and head, an
  expert's record in its layout. At each update, every owner writes its views of the next version from its masters; the version is
  current, for every reader, only once every owner has, by the update's protocol. A failed update publishes no view.
- **Biases (BitFit)** are `f32` and trainable whatever their matrix's format. A product without a bias may be given a zero one that
  trains: it runs the biased product's entry, whose bytes equal the plain one's while the bias is zero only where a test shows it, per
  layout and profile; its gradient comes out either way.
- **Experts' base matrices** train the same way: an expert's view then comes from the parameter store, with write-back, so experts
  trained directly stream as terms do. A record keeps its view, its gradient sum, its master and the optimizer's state in ranges of
  their own, each asked for apart: forwards and backwards read the view; backward adds to the gradient sum, reading it back after an
  eviction if it isn't empty; a `Perturbed` forward and the step read the master; only the step reads the state. A store that reads
  whole records joins only adjacent ranges asked for together, and physical bytes are measured with small slots.
- **Views not changed** by an update (an expert no row picked, under `LazyAdam`) are those of the version before, not written again.
- **Saving** keeps the masters in `f32` and the optimizer's state exactly as it holds it (`Adam8`'s blocks and scales included) with
  every saved version, so a step smaller than the model type's rounding survives stopping and going on. That is the save training goes
  on from. A checkpoint of the trained weights in the model's type, for running them, is apart: written from the masters on request, by
  training.md's [rules](../design/training.md#writing-base-weights): written in a staging folder and renamed into place once synced, as
  contiguous copies are (`Checkpoint::save`); the published path never shows an unfinished checkpoint, and the reader refuses a staging
  folder, known by its staging name together with its writer's token, while a published folder that keeps a copy's mark opens as
  before. A first save never replaces anything; replacing a checkpoint is the manifest's rename, a separate operation, and each is
  tested. Replacing the source is `.enable_base_weight_modification()`'s alone, and doesn't compile without it.

## Parameters

- **`ParamKey`:** any matrix or table of the model by its place (part and name), an expert's (layer, expert, matrix), or a term's of
  one of those. Built: a product's term, by the product's address.
- **Today's records** are the model's own, in device memory, stepped into new memory and published at once; the trainer holds the
  optimizer's state of each. The stores below replace that where records stream or live on another rank.
- **`ParamStore<B>`** (`rheon-core`) gives a record's ranges as buffers of their own. Its parameters are leased read-only, as an
  expert's buffer is; its gradient sum and the optimizer's state through an exclusive write lease with `Fill`'s guarantees (one writer,
  held by the batch until its completion, readers waiting on it), which experts.md's slot rule gains when this is built. The step takes
  that lease on every range it writes (parameters, views, master, state) once no read lease is out. So an update never runs while a
  gradient is still being added, a `TermBack` reads `A` and `B` and writes their gradients in other buffers, and nothing is evicted
  while in use. A record is the term's parameters, its gradient sum and the optimizer's state, in a layout the optimizer makes from the
  term's (`Optimizer::layout`). Its gradient sum is part of it, so an update that touches many experts' terms holds no more than the
  store's slots; what changed is tracked by range, so evicting a record whose gradient alone changed writes back only that range.
- **Touched is tracked by key** (by row, for rows), whether or not the record is resident: a record some stage added a gradient to in
  an update, even a zero one, is touched.
- **Stores, reusing the expert stores:**

| Store | Holds |
| ---- | ---- |
| `Resident` | Every record in device memory: parts' terms, and experts' terms that fit |
| `OnDemand<B, R, K>` with a `Writer` | Slots, as for experts, with the same keep rules. A changed record stays until its write-back has succeeded, into a working file laid out as a contiguous copy is, each record at a fixed range on a block boundary, so a write-back is one write in place. Reads go through the reader as experts' do |

- **Base weights stay read-only** unless `Trainable`. A parameter store's files are its own, and the working file is never a saved
  version.
- **Who holds a record** is a parameter placement, data like the experts' `Placement`: today one owner each. An expert's terms live
  with the expert, on the rank that owns it, which adds their gradients and steps them; a part's terms live on the rank that runs the
  part. So no parameter gradient is summed across hosts; activation gradients cross the link, and are summed on the routing rank in the
  one-rank order.

## Updates

Built: `Adam` over resident records; an update that is all or nothing on one host, where a failure leaves the version before current; one
with nothing to learn skipped; and [saved runs](../design/training.md#saved-runs) of terms, the optimizer's state, the count and the
place in the data.

- **`Optimizer`:** per parameter record, through a family; a record may be a whole matrix. `Sgd`, `Adam` (`AdamStep`), and `LazyAdam`,
  which steps only touched records, or rows of a record of rows, and counts each one's own updates for its correction (a record of rows
  keeps a count per row). With `LazyAdam`, an expert's term that no row picked costs no read or write; with `Adam` every record is
  stepped, and over streamed records it may catch up instead: it counts an untouched record's steps and applies them, in order, when
  the record is next leased or saved, which gives the same bytes as stepping it each update; a counted step takes the rate its update's
  number gives. It catches up before any read of the record's version, and makes its views and DoRA's denominator again. `Adam8` keeps
  the moments in 8 bits as its public reference code does (`Adam8Step`): signed and unsigned maps for the two moments, blocks of its
  size with a scale each, counted within each tensor whatever its record's paging, and small tensors left in 32 bits. The layout is the
  optimizer's (`Optimizer::layout`). Each is a choice, named, with its own tests through eviction and resume.
- **Clipping,** if asked for: per record (`ClipPerRecord`), or by the norm of all gradients (`ClipGlobal`): in the update's gather,
  each owner makes each record's sum of squares as its gradient is finished, in a fixed order over its elements, a record with several
  uses counted once, and reports them in one gather, in messages of bounded size; the routing rank adds them in key order, so the
  factor doesn't depend on placement, and sends it with the step.
- **Sums in data order,** as [the same bytes](#order-of-work) says.
- **Nothing to learn, no update.** The objective alone says whether an update has anything to learn from, across all its roots: one
  with no observation at any root is skipped, and no parameter, moment or count changes; an empty token mask with a live auxiliary root
  is not.
- **An update is all or nothing.** Every request carries the run's attempt, the model version and the update's number. At the end of an
  update the routing rank may first gather what its optimizer needs of every record (`ClipGlobal`'s sums), then asks each owner to step
  the records its optimizer chooses (`Adam`: all, or those it doesn't count for catch-up; `LazyAdam`: touched) into the next version,
  checking those stepped early instead of stepping them again; it is current once every owner has answered that it has. Records are
  written back to the working file only when they are evicted and when the run saves; a failed write-back fails the update that sees
  it. A failed step, a lost reply or a failed write-back fails the update: gradients are dropped, and the trainer goes back to the last
  saved version. Before it goes on, every owner drops its work of the failed attempt and rebuilds its working file from the saved
  version, and the new attempt's number makes any late message of the old one refused. Nothing is retried, so nothing adds twice.
- **Saving** writes the terms, trainable rows, the optimizer's state, the count of updates, the place in the data and the random state
  together, as a new version in a folder of its own, by the [manifest rule](../design/training.md#writing-base-weights), only between
  updates: the run's manifest moves to it once every owner has reported its files for that version written and synced; trainable base
  tensors as [above](#trainable-base-weights). Stopping and going on gives the same parameters as not stopping. Still to come: rows and
  base tensors; the random generator's state, with the first choice that draws numbers; an `f32` master for a record whose model type
  isn't `f32`; and a schedule that changes an optimizer's settings, a capability of its own, saved with the run (going on with other
  settings is refused).
- **Owners on other hosts** save and clean up only inside a request of the routing rank's to save or to go on, before it takes it, never
  as a message of its own. That request carries the run's attempt, its own number, which grows with every request of the run, and the
  manifest's generation, which may be older than one the owner prepared (going on from generation 4 after 5 was prepared and never
  became current); an owner refuses a request of an older attempt, or whose number isn't past the last it took, as every late message
  is, so a late request can't remove a version saved after it.
- **Updates from forwards only** (`Perturbed`, as zeroth-order methods do, after the public reference code of MeZO): for each probe,
  each record's perturbation `z` comes from a counter-based generator keyed by the seed, the update, the probe, the record's key and
  the element, with its algorithm, counter encoding and conversion to `f32` fixed in the contract, the conversion only by exactly
  rounded operations (`+`, `−`, `×`, `÷`, `√`) or a table, in kernels built without fast math, so every backend makes the same `z`, in
  a kernel or in a copy, on any placement; a test compares `z`'s bytes across backends and paths, and against the reference it is
  compared in distribution, not in bytes. Each sign of each probe is a forward of its own, on private sequence states, choosing its own
  routes, reading perturbed copies `p ± ε · z` made in leased scratch from the records, which stay as they are; requests to peers carry
  the probe and sign. The objective gives one number per forward; the routing rank makes each probe's coefficient, `c_k = (L₊ − L₋) /
  2ε`, and sends the ordered coefficients to every owner. Each owner makes, for each element, `g = Σ_k c_k · z_k / K`, the probes in
  order and each `z_k` made again, as the record's gradient; then the update goes on as any does (the gather for clipping, then the
  step). Every trainable record is stepped, whether or not either sign's routes used it, as the reference does. It runs no backward, so
  it needs no `Trains<B>`. Each of the `2K` forwards of a sequence has its own states, picks and trainable values. Under `ByLayer` they
  are sequences of one window, in waves sized from the smaller owner's budget: products of frozen views they share run once over their
  rows, where row independence and *Replay*'s call widths allow, and products of perturbed values run per sign and probe (or in a
  grouped kernel qualified against that); frozen experts are read as [any window's](#order-of-work) are. A record's perturbed copies,
  of a `bf16` view made from its `f32` master plus `ε · z` and then rounded, are made as the window reaches its layer and dropped after
  it. Under `BySequence` the signs run one after the other, one perturbed copy alive at a time. A backend may add `ε · z` inside a
  product's kernel, making `z` there, instead of a copy, where a test shows the same bytes; its generator's cost is measured with it.

## Experts from disk, on several hosts

- **Reads go in reverse, and are known.** A layer's backward needs the experts of its forward, and its picks are captured. While a
  layer's backward runs, the next layers down are requested at `Priority::Prefetch`, the soonest needed first, as far ahead as a bound
  set from the free slots and reads in flight: guesses that are always right, through the same store, and dropped like any guess when
  slots are pinned. A serving rank knows its own: it notes, per update, the branch, chunk and order of the experts its forward requests
  named, so its predictions are exact. The bound is measured.
- **A keep rule that knows.** Once an update's forward is done, every read its backward will make is known. `Planned` (`rheon-experts`) lets
  go first of what is needed latest or never. It changes reads, never bytes, and whether it beats the others is measured: pins, guesses
  and write-backs make it no longer the fewest reads by construction.
- **Replay and backward share leases** on each owner: a layer's recomputed experts and their backward run in one call on the leases it
  took, on the routing rank and on a peer alike.
- **Expert parallelism.** The pass's blocks get backward stages: `Back(Exchange)` sends the owning peer the layer's input rows and
  their output gradients once each, and the picks with their weights, and gets back, per pick, its input gradient and its weight's
  gradient, in pick order, into landing buffers that wait for it as the forward's replies do; `Back(Dispatch)` gathers them as above.
  `Back(MoeLocal)` does the same on this rank. The peer makes what it needs inside each expert again from the rows it is sent, in the
  same call as the backward, adds to its experts' parameter gradients (terms', and base matrices' that train) and keeps their records;
  it keeps no activations between requests. Requests and replies carry the update, layer and chunk, so replies that arrive in another
  order find their place. Where a residual's backward reads what the layer's experts gave it (a hyper-connection's exit does), the
  value it reads is captured in the forward, one row a row: on GLM-5, the sum of the routed and shared outputs. So recomputing stops at
  that value and never sends a forward exchange again; a test counts none.
- **Asymmetric hosts** need nothing more: budgets size each rank's expert and parameter stores, and the placement says what each owns.
  With terms only on parts (no routed expert trained), every trainable record is on the routing rank, and peers only answer requests.

## Objectives

| Objective | Roots and statistics | Seeds |
| ---- | ---- | ---- |
| `CrossEntropy` (built) | `TokenStats` of the trunk | `(−1/N, 0)` per unmasked row, `N` the update's unmasked targets |
| `Distill` | `RowStats` against a teacher's rows or scores, given with the data: one number per row, its distance or divergence | `1/N` per row; `RowStats`' backward differentiates it |
| `Preference` (pairs, as DPO) | `TokenStats` summed over each sequence's completion tokens; the same of the reference | Per pair, from the margin of the two sequences' log-ratios, after all of the update's forwards, as its authors' trainer does |
| `Policy` (clipped ratios, as GRPO and PPO) | `TokenStats`, with the log-probabilities the sequences were sampled with and their advantages, given with the data; optionally the divergence from the reference by the estimator `exp(q) − q − 1`, `q` the reference's log-probability less the current one | Per row, the gradient of the loss `−min(r · A, clip(r, 1 − ε, 1 + ε) · A)` with respect to the current log-probability: `−r · A` where the unclipped term is the smaller or equal, else zero; plus the divergence's, `β · (1 − exp(q))`; over `N`. So, alone, a positive advantage at `r = 1` raises the sampled token's probability |
| `Balance` (a router's) | The router's balance probabilities (`Router { scores: true }`) and its picks, per layer | Its reference's balance loss, weighted, beside another objective |
| `Draft` (the layer that guesses) | `TokenStats` of the draft head: trunk row `t` with token `t + 1` gives scores for target `t + 2`, the last row of a sequence masked, across chunk boundaries | As `CrossEntropy`, weighted, beside the trunk's |

- **Several objectives add,** each with a weight, in a fixed order; each declares its roots, and whether the update has anything to
  learn from at them.
- **Router scores** are an optional second output of `Block::Router` (`scores`), as reading tokens is an optional input: each route
  form declares what it writes there, the probabilities its balance loss reads, made from the scores with the router's term and before
  any bias that only steers the pick (`Parted` from its device scores; `Fused` and `Packed` write them on every backend when asked). In
  `RoutesBack`, their gradient joins the pick weights' gradient into the scores' gradient, pick weights first.
- **Training the layer that guesses:** a training plan builds the draft head in a prompt chunk too, which today's planners leave out
  there. Its statistics are a root; a trunk row whose next token is in the next chunk waits for it, as the guessing layer's rows do
  today. `DraftJoin`'s backward carries gradients into the trunk's final rows and, where the embedding trains, the next token's row;
  the draft layer's states take gradients as the trunk's do.
- **Rollouts are the caller's.** Sampled sequences for `Policy` come from the inference engine; the trainer takes them as data.

## The trainer

`rheon-train`'s `Trainer` is to have the plain engine's slots (backend, model, passes, queue, observer) and its own: parameter stores,
`Order`, `Saving`, objectives, `Optimizer`. It has a backend, a queue, a model, one objective and an optimizer. `update` takes sequences
and their targets, and is to run one `Update`: `Backward`, all it does today, runs their forwards, the objectives' seeds and their
backwards, then steps, and needs `Trains<B>`; `Perturbed` runs forwards only. One fixed
version of the model and its parameters holds from an update's first forward to its step. The caller supplies data, by the
[rules for data](#data).

**The reference** an objective compares against is a version pinned for the run: by default the one it started from. Its identity is
saved with the run, so going on keeps it. Its forwards run on sequence states of their own, and their statistics take no gradient.
Where switching the terms off gives exactly that version (only terms train, and they started at their identity), the reference costs no
copy; otherwise it keeps that version's terms and views, which the budget counts. As it never changes, the statistics an objective
reads of it are made once and kept with the data, when the data is read more than once; a run that reads each sequence once doesn't
keep them. They are keyed by what decides their bytes: the tokens and targets, the starting state and positions, the reference's
version, the statistic, the mask where they are summed over it, and the arithmetic and cuts. Under `ByLayer` the reference's first
forward branches from the training forward's ([shared lower layers](#order-of-work)), and shares an expert's read only where both read
the same view: a directly trained expert and its pinned predecessor are two reads.

**One layer taught alone:** a range of layers runs forward, fresh, from given streams, a given starting state
and any state it reads of layers outside the range, on private state that `Replays` provides, and is captured; its backward reads that
capture, against target rows given with the data (a teacher's, written by the spill writer under the rules for data, and read
back as every target of `RowStats`, scores too, is: ahead of need, with a bound, from a place given as data, and kept until its last
reader, or read again for backward, which the measurements count), with `Distill` on `RowStats`. A layer has a
next state too: one run alone may keep its private scratch as a next state, a handle that its next chunk continues from, and is
never published.

**A student taught layer by layer** (40) is the same kind of model, with fewer experts, say, or fewer layers by a list that says which of
the teacher's each stands for. It stays a plan of its own. A layer's inputs are the teacher's (A), so that later layers meet inputs they
weren't taught with, or the student's own, from its layers that are done (B), so that each waits for the one before; both are tried on a
few layers, with the teacher's rows at the same place as targets. A layer is kept if it does better than untaught on text it wasn't
taught with; then the whole student is compared with the untaught whole, and only the quality test says whether it is good. Streams are
32 KB a token and layer, so 33 GB for a million tokens' inputs of *one* layer and as much for its targets: text is taken in portions,
made again when needed. Tested on a small made-up model, both ways, with a list of layers that doesn't fit refused.

### Data

- Text is split by repository *before* anything is captured: teaching, choosing and the quality test never share one.
- Each record names the teacher, the tokenizer, the cuts and the sources.
- Captured rows stay on the user's machines, in one folder that can be deleted.
- The maintainer checks the licenses of the text and the teacher.

## What stays open

Each item left out keeps a seam, and a *shape test* that shows the seam holds: in test code, never in the library, built by CI. A shape
test that can run, runs; one whose pieces don't exist yet implements this plan's traits with bodies that are never called (`todo!()`),
which shows only that the bounds accept it, and says so. Nothing left out has a stub in the library: a public item that panics would be
a refusal at run time where the design wants one at build time, code that clippy and the feature checks see as unused, and a promise no
test keeps.

| Left out | Why | Seam | Shape test |
| ---- | ---- | ---- | ---- |
| Data parallelism | Dense weights on every rank, sequences split over ranks, a broadcast of new parameters; with expert parallelism, a topology of its own | A parameter placement with copies: each copy sends its chunk partials to the record's owner, whose two-level fold is by sequence and chunk, not by rank, so its bytes don't depend on the count of ranks | Runs: partials of one update made on two and three emulated ranks fold to one rank's bytes |
| Pipelines over hosts | Splitting layers over ranks isn't built for inference either; blocks that send and receive activations are a change to core | A pass that splits layers gets its backward fragment as expert parallelism does | Partly: a `Pass` with `TrainsPass` compiles, and its fragment, of blocks that exist, passes `validate`; the blocks that send and receive are unproven |
| Gradients independent of the chunk length | Every reduction across chunks, attention's gradients of earlier chunks' keys and values included, would need one fold in row order | `LinearGrad`'s `Fold`, and the state gradients' sums, are types of their families' forms | Runs, on the CPU: a second `LinearGrad` form whose partials are fixed blocks of rows, through real calls split over chunks, gives the same bytes for two chunk lengths; attention's sums are unproven |
| Terms on tables read on the host (Qwen4's n-grams from disk) | Their rows are gathered on the host; their gradients would be added there, into records that stream | Row keys; a parameter store whose records are host memory | Compiles: a `ParamStore` over host rows with `TokenPartBack`, bodies unreached |
| Activation scales (IA³), other terms between parts | Plan 15's hook points aren't built | When they are, a hook that changes a value carries a backward, as `TermBack` does | None possible yet: no trait to implement. Plan 15's hooks take it into their design |
| A student with fewer layers, inputs from its own layers | A layer map, and data made layer by layer | A range of layers taught alone, `RowStats` | Unproven: step 19 teaches a layer from given inputs, not from a student's own layers |
| LoHa, LoKr, other terms | More of the same contract | `Term<B>`, `TermBack<B>` | Covered by three terms of unlike shapes |

## Against three families

| Family | Fits? |
| ---- | ---- |
| Llama (plain) | Yes: everything here is first built for it |
| Gemma (norms before and after a part; GELU; capped attention scores; capped output scores) | Yes, once its forward parts exist: a residual kind with two norms has its own `ResidualBack`; the attention cap is a step of its `Combine`, with that step's backward; the output cap is a step of its ends, before `TokenStats`, with its own; GELU is a feed with its own backward. Core doesn't change |
| Mamba (a selective scan, no attention) | Yes, if step 5's replay of a recurrent state over several rows and two chunks holds for a scan: its family's backward, and `StateBack` of its state between chunks. Nothing in the backward plan assumes attention, a feed, or experts |

And routers that differ (Qwen3.5's softmax, parted; Qwen4's, packed on the device; GLM-5's sigmoid, fused) each have their own
`RoutesBack`.

## Checks that steps 1 to 4 left

Planned with those steps and not shown yet. Each comes with the step named, or any time where none is.

| What | With |
| ---- | ---- |
| Backward plans of DeepSeek-V4.1's prompt plan, and of Qwen3.5's split over 2 and 3 ranks, as [the other families' tests](../../crates/rheon-arch-qwen4/tests/model.rs) derive theirs. A decoder refuses the backward of a part with several states or passed values, and of an entry or merge that reads a carried mix, so DeepSeek-V4.1 can't train yet | |
| A model whose second layer reads the step's rows the first writes, through the decoder and the trainer, against autograd: the writer trained and pruned below its reader, and the writer frozen while the reader trains. The mixers alone show the first; no model that trains shares a step's rows | 5 |
| The room of a training step: the bytes of captures counted (a group's kept `x · Aᵀ` are `rows × Σ rank × 4`), a backend's own scratch for the head's blocks reserved before the path is chosen, and the whole host's peak held against a budget. Today only the head's own buffers are, against the budget that `Decoder::with_head` is given | 5 |
| `Recomputed` and `Spilled` with a state without `Replays` don't compile | 5 |
| `LinearBack` with each arithmetic on leased expert records, against the weights the forward rounded | 6 |
| In a backward update, a pass without `TrainsPass`, an expert kind without a backward and a backend without a family's backward don't compile. The capabilities' own doctests show it of `Trains`, `Stats`, `TrainsPass` and `TermBack`, and the trainer's of a model without `Trains` | 6, 8 |
| A request of an older attempt that comes late is refused, and the run goes on from the manifest's generation and saves again, after an owner had prepared a newer one | 8 |
| A composed model with LoRA terms on Metal, which has no `TermBack`: at the identity its plain bytes, and nonzero ones against the CPU. Only a product and a feed-forward layer have run there; no attention with terms has | 10 |
| The head's statistics in blocks against the whole chunk in *Native* and *Replay* apart. On the CPU the head's product is the same in both | 10 |
| A term that reads its base output and overrides its product, through `TermBack::again`; none exists | 13 |
| A run's reference with its terms switched off gives the plain model's bytes | 15 |
| Neither kind of update compiles for a model without `Stats` | 17 |
| In `bf16`: the gated feed's and the composed attention's gradients with terms against autograd, and the composed attention's backward at all. The read's alone is tested | |
| Rotation and token statistics against numerical gradients at several shapes: each has one | |
| Gated attention's gradients with terms against numerical ones; the second arm of `Either`, and `Same`, run backwards | |
| More than three factors of the Llama's against numerical gradients (autograd has every one) | |
| A trainer gone on from a save whose writer died just after the manifest's rename, or whose folder then failed to sync, bitwise a run that saved there. The run's folder alone is tested so | |

## Order

Steps 1 to 4 are built, but for the checks above.

| Step | What | Shows |
| ---- | ---- | ---- |
| 5 | `Replays`, `Recomputed`, `Spilled`, and sequences longer than a chunk (`StateBack` of rows and of a recurrent state) | A layer replayed alone equals its part of the full run, a layer that reads another's rows too, and a chunk longer than a cache's sliding window; gradients bitwise equal to `Kept`; a spill whose writes are held back by their bound; a shared cache and a recurrence over several rows through two chunks against one chunk, within limits; a masked first chunk whose only gradient comes through its state; peak memory of each policy, and runs one byte below it and at it |
| 6 | Experts: their families' backward, `RoutesBack`, terms of parts and of experts in a resident parameter store; a made-up decoder with grouped attention and routed experts | Routed experts' terms, forward and backward, through the parameter leases: no terms and terms at their identity, the plain bytes on qualified paths; nonzero gate, up and down terms against a reference of each product; recomputed routes equal captured ones; step 1's tiny routed backward, through a cut, a shared state and an expert picked by several rows. Against numerical gradients and the authors' framework, through the router too; an expert picked by several rows; a pick of weight zero; an expert no row picked keeps its bytes under `LazyAdam`, and a touched zero gradient against an untouched record; a router term on `Parted` against the authors' framework |
| 7 | From disk: backward's known reads, `Planned`, `OnDemand` parameter stores with write-back | With nonzero expert terms, streamed outputs bitwise equal to resident ones through eviction. Gradients and updates bitwise equal to step 6 for every store kind, keep rule and guessing, and for slot counts from the least that holds one layer's request, through eviction and resume; recordings show, with prefetches, evictions and parameter reads and writes counted apart, physical bytes, demand waits and reads again per owner: at most one demand read of each expert in the reverse visit with room for one layer; `Planned` against the other rules on the same trace |
| 8 | Expert parallelism's backward; updates across owners | With a nonzero term on an expert a peer owns that rows pick, and guessing on, logits and guesses bitwise equal to one rank's on 2 and 3 emulated ranks with unequal budgets. 2 and 3 emulated ranks, uneven budgets, other placements, replies delayed and reversed, `Kept` and `Recomputed` with a made-up residual whose backward reads the MoE block's output (hyper-connections themselves once step 9 has them): gradients and updates bitwise equal to one rank, with inputs whose sums cancel and a remote pick of weight zero; a lost answer after one owner stepped, after an earlier update that succeeded and wasn't saved: going on from the saved version gives the parameters, moments and place in the data of a run without the failure; a save where one owner fails after another has synced resumes from the manifest before |
| 9 | Other layers, one at a time: `GatedDelta`, `DeltaAttention`, Qwen4's n-gram part, `GatedStreams`, `HyperConnections`, gated keys, latent attention; terms on their inner matrices, GLM-5's key-and-value map as one term over its sliced and transposed uses | Each against numerical gradients and the authors' framework, then made-up Qwen3.5, Qwen4 and GLM-5 with their ready-made routes; a term over sliced and transposed uses against the same model with that matrix merged, both uses' gradients reaching the one record's factors (`A`'s shared), and a term on a use it doesn't implement failing to compile; a record of two uses, its uses' partials folded apart and summed in backward's visiting order |
| 10 | Metal's kernels for the backward families, `LinearBack` on plain and paletted matrices first; terms' backward, and stacked `A`s in two halves (`LowRankStacked`); then CUDA's (tested on the CPU's terms until a GPU) | Each against the CPU within its limits; bitwise against itself across row counts where an `Exact` backward is claimed; *Native* and *Replay* apart; stacked `A`s bitwise the separate products, their launches and time measured |
| 11 | `ByLayer`, on plan 8's windows, and stepping on completion | The cases [below the table](#step-11) |
| 12 | Real checkpoints, measured: QLoRA, terms on parts first and routed experts frozen, on Qwen4-35B-A3B in 4 bits on one host, then on GLM-5.3-Flash in 4 bits with experts from disk on two hosts | Loss and the first updates against the CPU on a few rows; then the numbers below |
| 13 | More terms: `Decomposed` (DoRA) with `RowNorms`, `Shared` (VeRA) | Each against its method's public reference code; DoRA's denominator kept per version against one made in each forward, bitwise, with an expert's made at its next demand and a perturbed one per probe, a perturbed trainable base under frozen factors too, once steps 17 and 18 exist; DoRA's backward against its authors' autograd, and against numerical gradients with the norm held fixed, with a nonzero bias and magnitude on a quantized base; at their identity, the base's bytes where claimed; `RowNorms` against the CPU on every backend; VeRA's slices on products of several shapes, through save and resume |
| 14 | Trainable rows: row keys, `EmbeddingBack`, `LowRank` on a table, a tied head, `Prefix` rows, attention over positioned spans, and a trainable recurrent start | Against numerical gradients and the authors' framework; a token twice in a chunk; a tied table's two uses, with nonzero factors of unlike sizes and a dense head term, folded in use order; `LazyAdam` steps only used rows whatever a record's range; prefix rows through two chunks, and outputs and prefix gradients after a sliding window has opened a gap between them and the tail, against the authors' framework, and a reader of a shared cache; a sequence with prefix rows refused by a model of another version |
| 15 | Objectives: `Distill`, `Preference`, `Policy`, `Balance`, several at once, the pinned reference; `Router { scores }` on every route form; router terms on `Fused` and `Packed` | Each against its public reference code on the same statistics, `Policy` on both sides of the clip for both signs of advantage, and a positive advantage at `r = 1` raising the token's probability, with `β = 0` and one unmasked row; weights and order of several; a run started from nonzero terms, and resumed, keeps its reference; a reference branching from the training forward against a separate forward over several chunks, in *Replay*, with a trainable term at its identity: the same states and training gradients; reference statistics kept with the data against ones made again, bitwise, and not used under another reference, other cuts or another version of an expert; scores from each route form against the CPU's, and their gradient through `RoutesBack`; a router term changes the picks it should, on every form; an objective over whole sequences against the authors' framework, its reference over several chunks against a separate base forward; an empty token mask with a live auxiliary root updates |
| 16 | Training the layer that guesses: its head in a training prompt chunk, its root, `DraftJoin`'s backward, the draft layer's states | Against numerical gradients and the authors' framework, for `StreamJoin` and GLM-5's join, with rows `t`, `t + 1`, `t + 2` across a chunk boundary and a trainable embedding; trunk-only training still leaves the draft out |
| 17 | Updates: `ClipGlobal`, `Adam8`, `Adam`'s catch-up, `Perturbed` | `ClipGlobal`'s factor the same on 1, 2 and 3 emulated ranks, with a tied record; `Adam8` against its public reference code, small tensors included, through eviction and resume; `Adam`'s catch-up against stepping each update, bitwise, through eviction, save and resume, under a schedule of rates, from nonzero moments, with a versioned read during the interval; `Perturbed`'s estimate and step against its reference's formula for the same `z` on a made-up model, two distinct probes against the explicit vector sum, one window of all signs and probes against them one by one, with waves forced and a `bf16` view perturbed from its `f32` master, branching at the first changed layer against running each whole, and a perturbation made in a kernel against a copy: losses and resulting parameters the same on any placement, routes chosen per sign, records untouched until the step, and a model without `Trains<B>` running it |
| 18 | Trainable base weights: `Trainable`, views, biases, experts' base matrices, `Checkpoint::save` | Unquantized matrices and biases against numerical gradients, also unquantized matrices of an affine model; a quantized one refused when the model is built; a zero bias's bytes where claimed, and its gradient; an expert with a trainable base and no term gives `dW`, also on a peer and through eviction; a view no update changed isn't written again; the reference unchanged while base tensors train; a trained expert streamed and written back, bitwise as resident; a step smaller than `bf16`'s rounding survives save and resume; a failed update publishes no view on any owner; a save that stops at each point leaves no checkpoint or a whole one; replacing the source fails to compile without `.enable_base_weight_modification()`; an interrupted staging folder is refused and a published copy that keeps its mark opens |
| 19 | One layer taught alone, against given rows (after step 15's `Distill`) | Its gradients equal the same layer's in a full run with `Distill` on the same rows, also after a nonzero update of it; a layer that reads another layer's state; a second chunk continued from a layer's next state equals the full run's; a layer of a made-up model learns a known target; the [rules for data](#data) for the target rows |

Step 9's families can be built beside step 6 after 5; its whole routed models wait for step 6. Steps 13 to 19 can start now, but: step
13's check of an expert's refreshed denominator waits for step 6; step 14's prefix rows and step 19 for step 5's replay; step 15's routes for step 6; step 16 for step 9's draft layers; step 18's streamed experts for steps 7 and 8, and its check
of the reference for step 15; step 19 for step 15's `Distill`; their Metal kernels for step 10. They can be built beside each other, in
that order where they wait, and beside 10 to 12. Steps 15 and 17 deliver `BySequence` first; their tests in one window wait for step 11
and plan 8. On Metal, `LinearBack` on quantized and paletted records and tiled attention come before kernels for the small products of
terms. The shape tests of [what stays open](#what-stays-open) come with the step whose contract each tries, once that contract exists:
data parallelism's with step 8, the second `LinearGrad` form's runs (`rheon-backend-cpu/tests/backward.rs`), the pipeline pass's with step 8, host rows' with step 14.

### Step 11

On qualified kernels, gradients and updates bitwise equal to `BySequence`, and a step on completion's to a step at the end, in these
cases:

- Parameters, moments and counts with no record stepped twice (an `Adam8` block split by a record of rows, once step 17 has `Adam8`), a
  late failure after an early step, a forced eviction, a reader that takes its lease after an early step, and a later write-back
  failure; a reader that holds the old version while another owner's acknowledgement is delayed, then takes its first lease, sees the
  old bytes.
- A partial added in the kernel's last step against one stored and added, split over messages, onto a nonzero sum, with cancelling
  values.
- Several sequences and chunks in a window; the windows `[A0]` and `[A1, B0]` with cancelling contributions, through eviction and with
  one owner's replies reversed.
- A tied record whose contributions cancel; an objective over whole sequences across several windows.
- A layer's input gradient against the expected `f32` value with the shared branch giving `1`, the experts `−1e20` and the router
  `1e20`, on one rank and on two with the peer's replies reversed.
- One expert's rows of one chunk split over messages and not, with cancelling values and the messages delivered in reverse through the
  serving loop; several senders at a receiver's least room, credits returned only as parked ranges are freed; overlapping long
  sequences at the budget.
- The partial needed next arriving last at the least room; two chunks on both sides of *Replay*'s row threshold run apart; a model
  whose states keep it `BySequence`.
- Each expert read at most once a direction a window, given room and leases across messages; peaks of each policy and order, one byte
  below the budget and at it.

## Measuring

- **A model that fits in memory** (Qwen4-35B-A3B, 4 bits, one Apple silicon host): trained tokens a second and peak memory by what
  holds it (captures, layer starts, gradients, records, states), for each saving policy and order, against MLX's LoRA training of the
  same model and terms on the same machine.
- **A model that doesn't** (GLM-5.3-Flash, 4 bits, experts from disk, two hosts): trained tokens a second, bytes read and written an
  update (experts, spilled layer starts, parameter records), and time each rank waits for reads, link and peer, for each order and keep
  rule, beside two figures for scale: an update's experts read twice at disk speed from a cold store, and its arithmetic at the GPU's.
  Also the time each rank's GPU waits before a combine for a peer's reply; and, as a variant for the benchmark only, recomputing the
  MoE output against capturing it.
- **GPU time on Apple silicon:** time, launches, idle gaps and energy an update, by family; the GPU kept awake and not.
- **Stacked `A`s on a GPU:** launches and time of an update with terms one by one, stacked, and stacked with `x · Aᵀ` kept, as [on the
  CPU](../benchmarks/training/stacked-terms.md).
- **For the further steps:** bytes read and written an update with trainable base experts, by range, with and without stepping on
  completion; the peak of unfinished folds; `Perturbed` in one window, branching at the first changed layer, against one sign at a
  time; DoRA's denominator reads; a preference run's second epoch with kept reference statistics against making them again; time
  waiting for targets and the experts' demand waits, with targets read ahead and not, on the experts' disk and on another; link bytes
  per remote pick.
- **Kernels to come first on Metal,** after `LinearBack` and attention: attention over positioned spans in one submission, `HeadStats`
  tiled for the trunk's head and the draft's, and terms' and table rows' small products batched by shape, each row's order kept.
- Each with the workload, revision and setup named before its table, and only on hosts given to it.

## Not in this plan

Each kept possible, and tried, as [what stays open](#what-stays-open) says: data parallelism; pipelines over hosts; gradients
independent of the chunk length; terms on tables read on the host; hooks that train (IA³); a student with fewer layers, taught from its
own layers; quantized base weights that train.

## The maintainer decides

What to train first, which text may be used, and how long the machines may be busy.
