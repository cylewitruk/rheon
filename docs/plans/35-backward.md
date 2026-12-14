# Backward passes

rheon runs models forward only. This plan adds backward passes: the gradient of an objective for each trainable parameter, walked back
through the same blocks, on the same backends, stores and hosts as inference. That holds for a model held in memory and for one whose
experts are read from disk on several unequal hosts. The first use is LoRA and QLoRA, but nothing in the machinery names them: terms on
products (LoRA, DoRA, VeRA), trainable rows (prefix tuning, embeddings), trainable base matrices and biases, objectives (cross-entropy,
distillation, preference pairs, policy objectives, a router's balance, a draft head's) and optimizers (Adam, 8-bit Adam, updates from
forwards only) are each a slot that this plan fills with more than one choice, so its shapes are tried. What it leaves out is kept
possible, and tried by [shape tests](#what-stays-open).

It is step 14 of the [roadmap](../roadmap.md), to the constraints of [training](../design/training.md). Steps 1 to 10 and 13 to 19 need
nothing that isn't built; step 11's order of work by layer needs [plan 8](08-prompt-windows.md)'s windows. Whether training is *good*,
in step 12, waits on the [quality test](01-baseline.md#quality-test).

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

Each rule is set once, at the lowest layer that owns it; layers above reuse it. When this is built, the rules it sets move into the
design documents (training.md, experts.md), and this plan is retired.

| Layer | Owns | New |
| ---- | ---- | ---- |
| `core` (`ir`) | Each stage's backward declaration, and its place in the plan before passes rewrote it; the backward plan derived from them: order, gradient sums by kind, gradients nobody needs left out; what a training plan is asked for (`PlanCtx`) | `Block::Back` (never nested), `Block::Stats`, `Block::HeadStats`, `Block::GradSum`, `ir::backward(&forward, &seeds)`, `ValueKind::Weights`, `Grads`; `Router { scores }` |
| `core` (`capability`, `lower`, `sequence`) | Whether a model can make statistics and train on a backend, a pass train, and a state be replayed; who lowers a statistics or backward stage; a step that never publishes, for replays, with `Step`'s completion and discarding | `Stats<B>`, `Trains<B>: Stats<B>`, `Replays`, `lower::ArchStats`, `lower::ArchBack`, a capture handle in `LowerCx` and `Drive::land` (`()` in the plain engine); `TrainsPass<B>` in `plan` |
| `core` (`params`, `saving`) | Where trainable parameters live, how they are leased; how a forward value is captured for backward | `ParamStore<B>`, `ParamKey` (rows too), `ParamUse`, `Trainable`; `Capture` |
| `layers-base` | What a term is, its backward, and where a product adds it; terms that several families take | `Term<B>`, `TermBack<B>`, `AddAt`, `NoTerm`, `LowRank` (LoRA), `Decomposed` (DoRA), `Shared` (VeRA); `RowNorms`, `EmbeddingBack` |
| `layers-*` | Each family's backward and its arithmetic, with defaults built from primitive backwards | `LinearBack`, `LinearGrad`, `RmsNormBack`, `RoutesBack` (`layers-moe`), … `TokenStats`, `RowStats`, `AdamStep`, `Adam8Step` |
| `states` | A state's gradient, replay into private state, and starting rows that train | `StateBack`, `Prefix` |
| `mixers`, `decoder` | A part's backward, from its families'; `Trains<B>` for `Decoder` | `MixerBack`, `FeedBack`, `TokenPartBack`, … |
| `arch-*` | `Trains<B>` for an architecture of its own (`Glm5`) | |
| `parallel-expert` | Backward of the blocks it inserts; the backward exchange's framing (attempt, version, update, layer, chunk, range of tiles, probe and sign) and its service on a peer: parking, the room told at hello, framing and delivering the update's commands to a handler `train` gives | its `TrainsPass` lowerer |
| `core` (`experts`), `experts`, `experts-ssd` | Stores generalized on their second use: over a key (`ExpertKey` as today, `ParamKey`) and over requests for ranges of a record, with a `Writer` beside the `Reader` (direct writes are new: spills, write-backs, targets); `ExpertKey`'s behaviour and bytes unchanged. Parameter stores; a keep rule that knows the update's reads | `ParamStore` for `Resident` and `OnDemand` with a `Writer`; `Planned` |
| `train` (new) | A training update and its kinds, and the update protocol's commands: order of work, saving policy, objectives, optimizers, data order, saving a version | `Trainer`, `Update`, with `Backward` and `Perturbed` as types, `Order`, `Saving`, `Objective`, `Optimizer` |
| `weights-safetensors` | Writing a checkpoint of trained base weights, as training.md says, with the staging, lock, sync and rename that contiguous copies use, moved down from `experts-ssd`, which then uses them from here | `Checkpoint::save` |
| `rheon` | Ready-made trainers | `rheon::ready::train` |

This plan owns the shared keyed stores, replacement primitives, range requests and direct I/O above.
If [live KV backing](41-kv-cache.md#code-and-order-of-work) needs them first, build that part here with plan 41
and record it in both plans. Training keeps resident `Rows` and its `StateBack`. Qualify backward and replay over
paged or backed rows separately against the resident gradients.

## The backward plan

**Declared per stage, derived in core.** Each planned stage carries its backward declaration (`Grads`), set by whoever plans it, since
it can depend on the objective or the residual kind chosen: which of its inputs are differentiable, which of its inputs and outputs its
backward reads, and the kind of each gradient. Core derives the rest from those declarations alone, so no lowerer orders anything:

- **Statistics, then an objective.** A training forward ends in one or more `Block::Stats` stages, each reading scores or rows and
  targets, and writing per-row statistics: for tokens, the log-probability of the target and the log of the softmax's sum; for rows (a
  teacher's, for distillation), their distance. Targets carry a mask and the next-token alignment. The trainer's `Objective` turns the
  statistics of the whole update into a seed for each statistic, and says whether the update has anything to learn from across all its
  roots: mean cross-entropy seeds an unmasked row's `(log p, log Σ)` with `(−1/N, 0)`, `N` the update's unmasked targets, known before
  the first chunk; an objective over whole sequences (preference pairs, rewards with a reference) reads them all first, which the
  trainer allows by running an update's forwards before its backwards. Several `Stats` stages (a draft head's, a router's scores) are
  several roots, each with its seeds.
- **Reverse, from the seeds.** `ir::backward(&forward, &seeds)` walks stages in reverse from its seeds, one `Block::Back(Box<Block>)`
  per forward stage that a gradient reaches. The seeds are the statistics and the states the chunk leaves, whose gradients come from
  the next chunk: a chunk whose targets are all masked still has a backward, when what it wrote reaches a later target. Stages no
  gradient reaches (a draft layer's, when no root is there) get none.
- **Only as far as a parameter.** Two things are derived apart. *Gradients:* a backward stage runs only on a differentiable path
  between a trainable use and a root, followed across chunks through state edges; with terms on the last layers only, no gradient is
  made below them, and the embedding's backward never runs. *Saved values:* whatever those backward stages read is kept or can be made
  again, also from below the paths: the frozen layer under the lowest term gives that term's input `X`, which `dA` needs, and a frozen
  layer that writes cache rows a trained layer reads gives those rows. Routes are captured for the layers whose backward or replay
  needs them, no others.
- **Gradient kinds.** An activation's gradient is an activation (`f32`); a residual mix's is the residual kind's own, possibly none
  (`Mix::Unit`); per-pick outputs' are per-pick outputs; a route's is one `f32` per pick, in the route's pick order
  (`ValueKind::Weights`). Tokens and pick sets have none. `validate` checks backward stages against the derived signatures, and refuses
  a `Back` of a `Back`.
- **Several readers, one sum.** A value several forward stages read gets a gradient from each, in the order backward visits its readers
  in the plan *before passes rewrote it*: each stage carries its place in that plan, set by the planner and kept by passes, as its
  states are, and a pass's stages take the place of the block they replaced, so the order doesn't depend on placement. `ir::backward`
  turns that order into explicit dependencies of the sum: work that may run out of order (a pass moved the shared branch before the
  local experts) runs as it can, and a contribution that is ready early waits for its turn; a fused replacement names the places of
  every contribution it makes. The first contribution is written, and each next one added in `f32`: by a `Block::GradSum` stage of its
  kind, or by the contributing family itself adding into its output, where it rounds its own contribution to `f32` first and adds it
  once, in the same order, with no fused multiply-add into the sum and no unordered atomics; tests show the bytes equal. A gradient
  nothing added to is absent, not a zero buffer.
- **Passes first.** Passes rewrite the forward plan, and the backward is derived from the rewritten one. A pass that replaces a block
  declares the backward of its replacement as one fragment: its backward stages and the edges between them, from the replaced block's
  output gradient to its input gradients. Expert parallelism's runs from the rows' `dY` and the captured route weights to
  `Back(MoeLocal)` and each `Back(Exchange)`, from their per-pick input gradients to the row gather (`Back(Dispatch)`), and from their
  per-pick weight gradients to the router's backward; the gather's contribution takes the replaced `Moe` block's place among its
  input's readers. `validate` checks a fragment's edges as it checks stages.
- **Parameters are effects.** A stage declares the parameters it reads and adds gradients to (`ParamUse`), as it declares the states it
  uses: a dependency for ordering and a reason for `drop_unread` to keep the stage. Keys may be known only once a route lands
  (experts'), so a use names a layer's expert parameters (terms, and base matrices that train) as a set. Two stages adding to one
  parameter (a matrix used twice, a shared table) are ordered by the plan, and so are their sums.
- **Values inside a block stay inside.** A feed's gate and up, attention's weights: a block's backward makes them again from its saved
  operands, unless its family says it keeps them. The IR stays coarse.

**Lowering.** A model's forward lowering can't need backward families, or a backend without them couldn't run it. `Trains<B>: Stats<B>`
(`rheon_core::capability`) has `lower_back` and its own bounds, as `ExactOn<B>` is claimed; `Decoder` implements it in `rheon-decoder`
for every model whose parts have backwards, and `Glm5` in its own crate. `lower::ArchBack<A>` wraps it as a `Lower`, as `lower::Arch` wraps
`Architecture`, so backward stages go through `lower::check`, `lower::encode` and tuples of lowerers. A pass's backward mirrors
`Pass::Lower` and `Takes`: `TrainsPass<B>` names a `LowerBack` that takes the model's experts, with `()` and tuples. Statistics are a
forward a model makes: `Stats<B>: Architecture<B>` lowers `Stats` and `HeadStats` stages (`lower::ArchStats`), with the statistics families
as its bounds; both kinds of update need it, and `Trains<B>: Stats<B>`. `GradSum` stages are lowered by the trainer. A model, pass or
expert kind without `Trains` doesn't compile in a `Backward` update, with an `on_unimplemented` message, and still compiles in the
plain engine and in a `Perturbed` one; a model without `Stats` compiles in neither update.

**Cuts.** A backward is segmented like a forward: it lands where the host must act, which is where it asks for experts' leases and
sends a peer its requests; the picks are known, so no landing reads a route.

**Planning.** `PlanCtx` carries the training request and what trains, beside what it carries for scoring, picking and deciding, so
`Architecture::plan` lays out a training forward (exits and entries apart, the draft head in a prompt chunk, `Grads`, `ParamUse`)
without `Trains<B>`.

## Saved values

A slot of the trainer, `Saving`. Values aren't kept in `Bindings`: a landing replaces a device route with a host one, and an exchange's
output is a placeholder whose rows the combine finds elsewhere. So the lowering that produces a value, a landing included, hands it to
`Capture` (core), through a handle that `LowerCx` and `Drive::land` carry (`()`, costing nothing, in the plain engine): an owned copy
or handle in the type the forward made it (activations in `T`), valid once its producer's completion succeeds, mapped from the forward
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
`experts-ssd`), as write-backs' and targets' are, to a place given as data (a disk the experts aren't read from, where there is one). A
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
  (`ResidualExit`, `ResidualEnter`), not the fused `ResidualStep`, which gives the same bits. So a layer begins and ends with streams,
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

## Order of work

A slot of the trainer, `Order`:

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

- **One optional backward trait per family,** the forward family as its supertrait. Its rustdoc states its arithmetic and its sums'
  order, as the forward's does; an `Exact` form of a backward is claimed apart.
- **Gradients of activations are `f32`** at first, whatever `T` is; parameter gradients and their sums always are. A `bf16` form is an
  option for later, if measured.
- **Composites default to their parts' backward,** in reverse: `FeedForwardBack` from `LinearBack`, `LinearGrad` and `SwigluBack`,
  `MoeBlockBack` from `MoeCombineBack` then `MoeExpertsBack`. Backends override them with fused kernels of the same roundings.
- **Through a frozen product, `dX = dY · W`** with the forward's effective weights: as stored, or, for `Rounded`, each weight rounded
  to the forward's activation type, while `dY` and `dX` are `f32`. Today's `matmul_transposed` has one type for both, so it can't say
  that. `LinearBack<Q>` takes the two apart (the forward's type and arithmetic, and `f32` rows) and reuses `matmul_transposed`'s
  kernels where they mean the same. A paletted matrix goes through the product contract's one read decision ([how
  a matrix is stored](../design/backends.md#what-every-backend-provides)), which gains `LinearBack` as an operation: read in place, or decoded to its
  plain layout first, as every product is. Metal ties a product's activation type to its scales', so Metal and CUDA need kernels for
  `LinearBack` on their plain affine layouts. It is qualified per backend, layout, arithmetic and type, for leased expert records too.
  A frozen product computes no weight gradient.
- **A trainable matrix's `dW += dYᵀ · X`** is `LinearGrad`, on `Dense` `f32` matrices; terms and trainable base matrices use it. It
  adds into a fold (`Fold`), a type of the family's form that carries what a sum in its order needs across calls (for today's order,
  the running sum): a fold goes on across the messages of one chunk and is finished at the chunk's end, its partial going to the
  owner's two-level fold. Another order is another form.

| Family or part | Backward | First needed by |
| ---- | ---- | ---- |
| `Linear`, `BiasedLinear` | `LinearBack`; `LinearGrad` | Every model |
| `RmsNorm`, `RmsNormOnce`, `Add`, `Elementwise` | Their backward | Every model |
| `SwigluActivation`, `FeedForward` | `SwigluBack`; `FeedForwardBack` by default | Every model |
| `Rotate` | The opposite rotation | Llama, Qwen |
| `Attend<S>` with `Softmax`, `Sink` | Weights made again in blocks, never held whole, from what a training forward writes of each row's and head's normalization (its maximum and sum, the sink included), in the form its arithmetic profile says; qualified against the CPU's (which sums in `f64`) with extreme scores, a sink and rounded outputs | Llama, Qwen |
| `Residual<K>` | `ResidualBack<K>`, per kind | `Plain` first; `GatedStreams`, `HyperConnections` |
| `MoeCombine`, `MoeExperts`, `MoeBlock`, `ExpertSteps` | Per-pick input gradients; route-weight gradients | Routed experts |
| Routes (`Routes<B>`: `Fused`, `Parted`, `Packed`) | `RoutesBack<B>`: scores made again for the fixed picks, from the route's gradient (and its scores' statistics' seeds) to the router's input and its product's term | Qwen3.5 (`Parted`), Qwen4 (`Packed`), GLM-5 (`Fused`) |
| `DraftJoin` (`StreamJoin`; GLM-5's own) | Into the trunk's final rows and the next tokens' embeddings | Training the layer that guesses |
| `NGramIds`, `StreamGate`, `ShortConv` (Qwen4's n-gram part) | No gradient to tables or ids; the gate's and the norms' gradients flow on into the incoming streams | Qwen4 |
| `GatedDelta`, `DeltaAttention` | Through rows of a chunk, and the state between chunks | Qwen3.5, Qwen4, GLM-5 |
| `LatentAttention`, `AttendPicked`, `PoolKeys` | Through what was read, sliced and transposed maps included; the index's picks have none | GLM-5, Qwen4 |
| `Embedding` | `EmbeddingBack`: each row's gradient added into its token's table row, rows in order | Trainable rows, tied heads |

**Routed experts.** The experts' backward (`MoeExpertsBack`) takes the rows' input `x`, each row's output gradient `dY` (unweighted),
and each pick's weight, and gives per pick its input gradient (`w · dY` through the expert) and its weight's gradient (`dY` dot the
pick's output, made again in the same call). So a pick of weight zero still gets its weight's gradient, and no pick's output has to be
kept or sent. The per-pick input gradients are a per-pick value (`Partial`): `Back(Dispatch)` gathers them into rows, per row in the
route's combine order, as one contribution in the MoE block's place. The layer's input gradient takes its contributions in backward's
visiting order of the unrewritten plan, shared branch, experts, router, on one rank and on several; the experts' is one contribution,
gathered in route-combine order. This supersedes the reader order earlier drafts used. Experts with neither terms nor trainable base
matrices add to no parameter gradient; those with trainable base matrices add `dW` for them.

**Statistics.** A training forward scores every row (`Scored::Every`), and the mask says which count. `TokenStats` takes scores and
target ids, and gives each row's statistics; its backward takes each row's seeds and gives the scores' gradient. A training plan has
`Head` and `Stats` as one `HeadStats` stage, laid out by the model when the plan's context asks for training, lowered by the model with its own head (`Ends` for composed models, GLM-5's head in its
crate) and `TokenStats` inside, so a term on the head or a cap on its scores stays: its forward through `Stats<B>`, which an update
from forwards only uses too, its backward through `Trains<B>`. Its default runs them over blocks of rows, of a size that is a setting
of the run checked against the budget, so scores of one block at most are held. Its scores, and its backward's operands, equal the
head's run on the whole chunk where a test shows a product's bytes for a row don't depend on the call's width (*Replay* included);
where they do, it keeps the chunk's call, and then holds a whole chunk's scores. The path is chosen before the step, and the room it
needs is what the budget is checked against. A trainable head's `LinearGrad` goes on with one fold across the blocks, in row order,
finished at the chunk's end, as across a chunk's messages, so its gradient's bytes don't depend on the block size or the path. A
backend's tiled form takes the vocabulary in tiles and never holds a row of scores whole, and is qualified against the default.
`RowStats` gives rows' statistics against target rows (their distance, the divergence of their scores), for distillation.

## Trainable terms

[Plan 15](15-composable-models.md) settled it: what trains beside a frozen matrix belongs to a *logical product*, named by its matrix,
not to a weight format. The base matrix keeps its format, layout, encodings and leases.

- **`Term<B>`** (`layers-base`) is what a product takes beside its matrix and its `WeightArithmetic`: the layout of its parameters,
  which operands it reads, and its forward, `y = base + t(x, base)`, added where `AddAt` says. `TermBack<B>: Term<B>` is its backward,
  a capability of its own so that a backend without it still runs a model with terms: given `dy`, its parameters' gradients, its share
  of `dx`, and, for a term that reads the base output, the extra gradient of the base output, `(∂t/∂base)ᵀ · dy`, which is added to
  `dy` before the base product's own backward. A term that reads the base matrix names the views it needs (whole, a slice, transposed,
  a leased expert record), and a family offers only those it can give. A term names the uses it implements (plain, sliced, transposed),
  since its own transpose isn't the base's; a term on a use it doesn't implement doesn't compile, and which products have one is model
  data checked when the model is built. `NoTerm` is none. `LowRank` is LoRA: `s · (X · Aᵀ) · Bᵀ`, in `f32`, reading only `x`. A model's
  products take one term type, which may be a choice of two (as `Either` is for mixers); which products have a term, and its sizes, is
  data.
- **What a family takes.** A family with several products takes their terms as it takes their arithmetic (`SwigluWeights<Option<R>>`
  beside `SwigluWeights<WeightArithmetic>`), and an expert one for each matrix of its record.
- **How a term runs.** A family's composed default calls its products' terms through `Term<B>`, generic over the term, and never names
  a term type. A term runs what it does by calling backend families (`LowRank` through `LowRankProduct`); adding before the base's
  rounding, or inside a whole kernel, is a family of its own that a term's impl bounds on and a backend implements. So a term from
  another crate brings its own bounds, never an impl of a backend's family. Every product a model makes goes through a term-aware entry
  (`Product::encode` with its term, or a family that takes terms): `Ends` and GLM-5's lowering call it instead of `matmul`, in step 3.
  A composed model takes its term type as a parameter of `Decoder`, `NoTerm` by default, and GLM-5 on `Glm5`, so models written today
  compile unchanged.
- **In a composed model.** Each part kind that runs products (`Feed`, `Mixer` and the `Keys` and `Reading` it is made of, `TokenPart`,
  `DraftJoin`, `Ends`) names its terms as it names its weights, `type Terms<R>`, a slot for each of its products (grouped keys'
  queries, keys, values and output, and gated keys' gates; an index's queries and key; a gated SwiGLU's three; a scaled feed's own and
  its gate's; n-grams' key and value; a stream join's two; `Table`'s head), each an `Option<(R, AddAt)>`, empty by default. The model
  holds `Terms<T::Record>`; the calls that run products take `Terms<&T::Record>`, which each part kind borrows from its own, so records
  leased from a parameter store later fit the same calls. A whole kernel's (`GatedDelta`) take none until step 9, `Either` and `Same`
  take both arms', and a table's rows wait for step 14, so `Table` takes its head's only, also where the head is the embedding's table,
  whose lookups stay as they are. `Decoder<M, B, E, T = NoTerm>` holds them beside `Loaded`: each part's (the feed beside routed
  experts too), the head's, and the layer that guesses' parts' and join's. `Decoder::new` and `with_experts` give none. `with_terms`
  takes them as the model is built and gives a decoder of a new identity, so a sequence made with the base model's weights is refused
  by it. Each part kind checks its terms against its weights, settings and state use (a reader that makes no keys takes no key terms,
  an arm not chosen takes none), each record's dimensions through `Term::fits` (new) against `Linear::shape`; so a record of another
  shape, or in a place the part has no product, is refused there, not at a step. A part's rows don't depend on each other, and a
  decoder picks rows (the last ones it scores, the guessing layer's last pairs) and scores in blocks on that, so its terms must give
  each row alone: `T: ExactTerm<B>`, which promises that the same bytes of a row, of its base output (or sums, inside the rounding),
  record and arithmetic give the same bytes whatever the call's width (`NoTerm` and `LowRank` claim it; an outside term that reads the
  base output, DoRA and VeRA can). It says nothing of the base product's own rows, whose qualifications stay as they are. The head's
  statistics take the term type (`EndsStats<B, Q, T>`, `EndsBack<B, Q, T>`) and score through the same terms; `Blocks` keeps `T:
  ExactTerm<B>` beside `ExactLinear` for callers without a decoder, `AtOnce` takes any term, and a compile-fail test calls a blocked
  head directly with an outside term without it. A blocked backward is qualified again in step 4. A term says what scratch a call holds
  for its rows (`Term::scratch`), and the head's room counts what its batch keeps of it. Routed experts and the router take theirs as
  the Experts and router bullets below say; the shortcut's products (hyper-connections) with step 9.
- **Where it is added** (`AddAt`) is part of the product's arithmetic, set by the model's contract per product and profile: after the
  base's rounding, `Y = T(base + term)`, which every backend can compose, a term's zero being added as `−0.0`, which leaves every base
  value's bits as they are, both zeros included, for every value but a NaN; or before it, which only a kernel with the base can do. A
  kernel that can't add it where the contract says doesn't support it; tests use values for which the two differ.
- **Composed and fused.** Each family's composed default applies its products' terms. A backend's fused override handles them, or runs
  its base products alone with the grouping its fused form uses (Metal's stacked gate and up, say) and the terms after them; so with
  every term at its identity the bytes are the base's, and its gradients still come out. With no term it runs as today. Biased products
  add the bias as today, then the term per `AddAt`, unless the term reads `base`: then `base` is the product without its bias, the
  matrix and the bias run apart, the bias is added after the term, unscaled, and identity gives the base's bytes only where a test
  shows it, per layout and profile.
- **A term's backward.** `TermBack<B>: Term<B>` is given the rows of the forward's `x`, the base output a term that reads it was
  given (before the term was added), and `dy`, the gradient of the product's output (`f32`, the rounding passed through wherever the
  term was added). Each of what it gives is asked for apart: its parameters' gradients, added to a gradient in progress
  (`TermBack::Grads`, the term's own, made for a record, the rows of each call after those it holds, and finished once per use and
  chunk into `TermBack::Gradient`, a partial the record's owner adds in canonical order); its share of `dx`; and, for a term that reads
  the base output, `(∂t/∂base)ᵀ · dy`. It is always given its record and its product's use, whatever is asked for: the lowest trained
  term makes no `dx`, and a frozen term above a trained one is asked for no parameters' gradients, but for its share of `dx` and, if
  it reads the base output, its base gradient, both of which its product's `dx` needs. A product's backward with its term (`product_back_with`, beside `product_with`) makes its `dx` whole in `f32` and then gives
  it as one contribution: a term that reads the base output gives its base gradient first, `dy` is added to it, and the base product's
  `dx` is made from that sum; then the term's share is added. `LowRank`'s is what autograd makes of PEFT's forward: `g = s · dy`;
  `h = x · Aᵀ`, made again as the forward makes it; `dh = g · B`; `dB = Σ gᵀ · h`; `dA = Σ dhᵀ · x`, `x` of the activation type;
  `dx = dh · A`; every sum in order, in `f32`. A family, `LowRankBack`, makes `h`, `g`, `dh` and the share of `dx`; its `Grads` are
  two of `LinearGrad`'s folds, which sum `dA` and `dB` over rows across calls as they sum a matrix's gradient. What a term keeps from
  its forward instead of making it again (a stacked product's `h`) comes with its first user, stacked `A`s. A backend without
  `TermBack` still runs a model with terms, as one without `Trains` still runs the model.
- **Terms that share an input may go together.** Products that read the same input (queries, keys and values; gate and up; an expert's
  gate and up) may run their `LowRank` terms' `X · Aᵀ` as one product of the stacked `A`s, on shapes where a test shows the bytes equal
  separate products, and, under `Kept`, capture its result (`rows × Σ rank`, `f32`) for backward instead of making it again (a replay
  makes it again otherwise); `dA` still reads `X`. Their shares of `dX` add into one buffer in the canonical order. They come with step
  4, where `Kept` captures their product: stacked against separate products, both under `Kept`, their CPU work and peak bytes measured
  there, and their launches and time on a GPU with step 10.
- **Whole kernels.** A family that is one kernel without a composed default (`LatentAttention`, `DeltaAttention`, `GatedDelta`) has
  terms on its inner matrices only once a backend's kernel takes them; that is part of step 9 for each, not of step 3.
- **One logical matrix, many uses.** A matrix used in slices or transposed (GLM-5 slices one key-and-value map per head and applies the
  key part transposed) has one term: each use applies its slice and orientation of it, and every use adds to the one record's
  gradients, `A`'s shared ones included. Its only user today is GLM-5's key-and-value map, inside latent attention's one kernel, so it
  comes with step 9, as that kernel takes terms.
- **Term files.** A model's terms are one safetensors file of rheon's own names (`rheon-weights-safetensors`' streaming writer), each
  record's tensors under its product's address, `ProductKey` (`rheon-core`, new): a path whose first segments its model owns (the
  decoder's part numbers, `parts.4`; GLM-5's layers, `layers.2`; `ends`, `join`) and whose last the part kind owns (`keys.queries`,
  `feed.gate`, `head`), rendered with dots, then the record's own fields (`a`, `b`); a segment or field name holds no dot, and one that
  would is refused, and no address starts with `rheon`, which the file's own metadata keeps. `ParamKey` (step 4) wraps it, and gains
  experts' and rows' forms with their users. A part kind names its slots from its loaded weights, so `Either` and `Same` name only the
  arm that was loaded, and the feed beside experts and the join only where they are; one declaration of names serves reading and
  writing. That naming is a trait of its own beside each part kind's, which file operations bound on, so a kind from another crate runs
  without it. A term kind reads and writes its record through `TermFile`, beside `Term`: writing reads its buffers back (`ReadBack`),
  reading uploads them after checking their descriptors (`LowRank`: `f32`, `a` `[rank, inputs]`, `b` `[outputs, rank]`, the rank their
  own and matching the metadata's). The metadata holds the term kind's name and each record's `AddAt`, with what the kind's codec adds
  (`LowRank`: rank and scale, by its bits); the base model it is for, by a name and revision its caller gives, which reading compares
  with the loaded model's; and the term set's own name and revision, given when it is written. The adapted model is named for both, so
  two term sets on one base are two models, and a file renamed and read again is the same one. A file may hold no terms or some; a
  record missing a field, a tensor no slot takes, or metadata of another kind is refused, so nothing is dropped unseen, and
  `with_terms` checks the rest as today: reading checks a record's kind, fields, types, rank and where it is added before uploading it,
  and the model its product's widths when it takes it. A file is written beside its destination and renamed into place, so a failed
  write leaves the one before; step 4's saved versions write terms with the same codec under their manifest. Checks: a hand-written
  file of some slots (an arm of `Either`, the feed beside experts, the join) reads into those slots; a written file read back gives the
  same records' bytes; a file of terms at their identity gives the plain model's bytes; two term sets name two adapted models, and a
  renamed file the same one; transposed factors, a wrong rank, a tensor no slot takes, a name with a dot in a segment, another term
  kind and another base model are refused.
- **Experts:** the feed beside routed experts takes terms in step 3, routed experts in step 6, with the leases of
  [parameters](#parameters). The base record comes from the expert store, the term's from the parameter store, under the same key,
  asked for together so their waits overlap, and each matrix's term is added inside the expert, where its product is: gate and up
  before the activation, down after it.
- **The router's matrix** is a logical product like any other, so a term on it trains the router; its term is added before the pick, so
  trained scores pick, and its picks still have no gradient. `Parted` takes router terms in step 6, as its scores are a product's
  output on the device; `Fused` and `Packed` in step 15, once their kernels add a term's output to the scores before they pick.
- **Terms built here,** each against its method's public reference code:

| Term | `t` | Reads | Tries |
| ---- | ---- | ---- | ---- |
| `LowRank` (LoRA) | `s · (X · Aᵀ) · Bᵀ` | `x` | The simplest term; stacking |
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
  one of those.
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
  tensors as [above](#trainable-base-weights). Stopping and going on gives the same parameters as not stopping.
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
- **A keep rule that knows.** Once an update's forward is done, every read its backward will make is known. `Planned` (`experts`) lets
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
| `CrossEntropy` | `TokenStats` of the trunk | `(−1/N, 0)` per unmasked row, `N` the update's unmasked targets |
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

`rheon-train`'s `Trainer` has the plain engine's slots (backend, model, passes, queue, observer) and its own: parameter stores,
`Order`, `Saving`, objectives, `Optimizer`. `update` takes sequences and their targets, and runs one `Update`: `Backward` runs their
forwards, the objectives' seeds and their backwards, then steps, and needs `Trains<B>`; `Perturbed` runs forwards only. One fixed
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

## Order

| Step | What | Shows |
| ---- | ---- | ---- |
| 1 | The contracts (`Grads`, `ir::backward`, `Stats<B>`, `lower::ArchStats`, `GradSum`, `ParamUse`, `Capture`, `Trains<B>`, `TrainsPass<B>` and its fragments, `Replays`, `ParamStore<B>`, `Fold`), and a tiny backward on the CPU (run in step 4, its routed layer in step 6): `Linear`, `RmsNorm`, `Add` and a made-up routed layer, through a cut, a shared state and an expert picked by several rows | Derived plans for every architecture's forward, with and without expert parallelism on 2 and 3 emulated ranks: signatures and the expert fragment's edges valid, sums in backward's visiting order of the unrewritten plan, with each stage's place kept through the pass, draft stages left out without a root there, a masked chunk's backward kept for its state, nothing walked below the lowest trainable parameter. The tiny run against numerical gradients. Compile-fail doctests: for `Backward`, a model without `Trains`, a pass without `TrainsPass`, an expert kind without a backward, a backend without a family's backward, `Recomputed` and `Spilled` with a state without `Replays`; a model without `Stats`, in either update; and a plain engine on that backend still compiles |
| 2 | Backward of the base families on the CPU: `LinearBack` (dense, affine, paletted), `LinearGrad`, norms, `Elementwise`, SwiGLU, `Rotate`, `Attend` with `Softmax` and `Sink`, `Residual<Plain>`, `TokenStats`, `HeadStats` | Each against numerical gradients in `f32`, at several shapes, and against the authors' framework on the same inputs; `LinearBack` with each arithmetic against the forward's effective weights, with a `dY` that `bf16` can't hold against weights the forward rounded, leased experts too (with step 6); a family that adds into its output against a `GradSum`, bitwise; `HeadStats` in blocks against the head on whole chunks, in *Native* and *Replay*, a trainable head's gradient blocked against whole, bitwise, and a budget between the blocked and the whole-chunk path's peaks; cross-entropy's seed's sign against the authors' framework |
| 3 | Terms forward: `Term<B>`, `NoTerm`, `LowRank`, `AddAt`, terms in the families composed of products (`Linear`, `BiasedLinear`, `FeedForward`, the mixers' products, the feed beside experts; routed experts' in step 6), term files and their identity | No terms and terms at their identity: the plain engine's bytes, fused kernels included, as the *Forward unchanged* promise says, with base outputs of both zeros, and the reference that switches terms off; a nonzero term against a separate simple program, with values for which the two places to add differ; streaming, two hosts and guessing on, routed experts frozen, the same bytes; a second term kind, made outside the crate, that reads the base output |
| 4 | The trainer, one host, `BySequence`, `Kept`, `Resident`, cross-entropy, `Adam`, `TermBack` for `LowRank`: LoRA on a made-up Llama on the CPU; stacked `A`s with their capture under `Kept` | Whole-model gradients against numerical ones and the authors' framework; `B` zero gives a nonzero `dB`; the outside term's backward, through the base output; a made-up layer reaches a known best result; an update with no observation at any root is skipped; a frozen prefix feeding the only term, and a frozen layer whose cache rows a trained one reads; stop and go on; a crash while saving, and one owner failing after another has synced its files (owners simulated here, end to end in step 8), going on from the manifest before; base files unchanged; stacked `A`s against separate products, both under `Kept`, bitwise, forward and backward, their CPU work and peak bytes measured; a model with terms runs on a backend without `TermBack` |
| 5 | `Replays`, `Recomputed`, `Spilled`, and sequences longer than a chunk (`StateBack` of rows and of a recurrent state) | A layer replayed alone equals its part of the full run, a layer that reads another's rows too, and a chunk longer than a cache's sliding window; gradients bitwise equal to `Kept`; a spill whose writes are held back by their bound; a shared cache and a recurrence over several rows through two chunks against one chunk, within limits; a masked first chunk whose only gradient comes through its state; peak memory of each policy, and runs one byte below it and at it |
| 6 | Experts: their families' backward, `RoutesBack`, terms of parts and of experts in a resident parameter store; a made-up decoder with grouped attention and routed experts | Routed experts' terms, forward and backward, through the parameter leases: no terms and terms at their identity, the plain bytes on qualified paths; nonzero gate, up and down terms against a reference of each product; recomputed routes equal captured ones; step 1's tiny routed backward, through a cut, an expert picked by several rows. Against numerical gradients and the authors' framework, through the router too; an expert picked by several rows; a pick of weight zero; an expert no row picked keeps its bytes under `LazyAdam`, and a touched zero gradient against an untouched record; a router term on `Parted` against the authors' framework |
| 7 | From disk: backward's known reads, `Planned`, `OnDemand` parameter stores with write-back | With nonzero expert terms, streamed outputs bitwise equal to resident ones through eviction. Gradients and updates bitwise equal to step 6 for every store kind, keep rule and guessing, and for slot counts from the least that holds one layer's request, through eviction and resume; recordings show, with prefetches, evictions and parameter reads and writes counted apart, physical bytes, demand waits and reads again per owner: at most one demand read of each expert in the reverse visit with room for one layer; `Planned` against the other rules on the same trace |
| 8 | Expert parallelism's backward; updates across owners | With a nonzero term on an expert a peer owns that rows pick, and guessing on, logits and guesses bitwise equal to one rank's on 2 and 3 emulated ranks with unequal budgets. 2 and 3 emulated ranks, uneven budgets, other placements, replies delayed and reversed, `Kept` and `Recomputed` with a made-up residual whose backward reads the MoE block's output (hyper-connections themselves once step 9 has them): gradients and updates bitwise equal to one rank, with inputs whose sums cancel and a remote pick of weight zero; a lost answer after one owner stepped, after an earlier update that succeeded and wasn't saved: going on from the saved version gives the parameters, moments and place in the data of a run without the failure; a save where one owner fails after another has synced resumes from the manifest before |
| 9 | Other layers, one at a time: `GatedDelta`, `DeltaAttention`, Qwen4's n-gram part, `GatedStreams`, `HyperConnections`, gated keys, latent attention; terms on their inner matrices, GLM-5's key-and-value map as one term over its sliced and transposed uses | Each against numerical gradients and the authors' framework, then made-up Qwen3.5, Qwen4 and GLM-5 with their ready-made routes; a term over sliced and transposed uses against the same model with that matrix merged, both uses' gradients reaching the one record's factors (`A`'s shared), and a term on a use it doesn't implement failing to compile; a record of two uses, its uses' partials folded apart and summed in backward's visiting order |
| 10 | Metal's kernels for the backward families, `LinearBack` on plain and paletted matrices first; then CUDA's (tested on the CPU's terms until a GPU) | Each against the CPU within its limits; bitwise against itself across row counts where an `Exact` backward is claimed; *Native* and *Replay* apart |
| 11 | `ByLayer`, on plan 8's windows, and stepping on completion | The cases [below the table](#step-11) |
| 12 | Real checkpoints, measured: QLoRA, terms on parts first and routed experts frozen, on Qwen4-35B-A3B in 4 bits on one host, then on GLM-5.3-Flash in 4 bits with experts from disk on two hosts | Loss and the first updates against the CPU on a few rows; then the numbers below |
| 13 | More terms: `Decomposed` (DoRA) with `RowNorms`, `Shared` (VeRA) | Each against its method's public reference code; DoRA's denominator kept per version against one made in each forward, bitwise, with an expert's made at its next demand and a perturbed one per probe, a perturbed trainable base under frozen factors too, once steps 17 and 18 exist; DoRA's backward against its authors' autograd, and against numerical gradients with the norm held fixed, with a nonzero bias and magnitude on a quantized base; at their identity, the base's bytes where claimed; `RowNorms` against the CPU on every backend; VeRA's slices on products of several shapes, through save and resume |
| 14 | Trainable rows: row keys, `EmbeddingBack`, `LowRank` on a table, a tied head, `Prefix` rows, attention over positioned spans, and a trainable recurrent start | Against numerical gradients and the authors' framework; a token twice in a chunk; a tied table's two uses, with nonzero factors of unlike sizes and a dense head term, folded in use order; `LazyAdam` steps only used rows whatever a record's range; prefix rows through two chunks, and outputs and prefix gradients after a sliding window has opened a gap between them and the tail, against the authors' framework, and a reader of a shared cache; a sequence with prefix rows refused by a model of another version |
| 15 | Objectives: `Distill`, `Preference`, `Policy`, `Balance`, several at once, the pinned reference; `Router { scores }` on every route form; router terms on `Fused` and `Packed` | Each against its public reference code on the same statistics, `Policy` on both sides of the clip for both signs of advantage, and a positive advantage at `r = 1` raising the token's probability, with `β = 0` and one unmasked row; weights and order of several; a run started from nonzero terms, and resumed, keeps its reference; a reference branching from the training forward against a separate forward over several chunks, in *Replay*, with a trainable term at its identity: the same states and training gradients; reference statistics kept with the data against ones made again, bitwise, and not used under another reference, other cuts or another version of an expert; scores from each route form against the CPU's, and their gradient through `RoutesBack`; a router term changes the picks it should, on every form; an objective over whole sequences against the authors' framework, its reference over several chunks against a separate base forward; an empty token mask with a live auxiliary root updates |
| 16 | Training the layer that guesses: its head in a training prompt chunk, its root, `DraftJoin`'s backward, the draft layer's states | Against numerical gradients and the authors' framework, for `StreamJoin` and GLM-5's join, with rows `t`, `t + 1`, `t + 2` across a chunk boundary and a trainable embedding; trunk-only training still leaves the draft out |
| 17 | Updates: `ClipGlobal`, `Adam8`, `Adam`'s catch-up, `Perturbed` | `ClipGlobal`'s factor the same on 1, 2 and 3 emulated ranks, with a tied record; `Adam8` against its public reference code, small tensors included, through eviction and resume; `Adam`'s catch-up against stepping each update, bitwise, through eviction, save and resume, under a schedule of rates, from nonzero moments, with a versioned read during the interval; `Perturbed`'s estimate and step against its reference's formula for the same `z` on a made-up model, two distinct probes against the explicit vector sum, one window of all signs and probes against them one by one, with waves forced and a `bf16` view perturbed from its `f32` master, branching at the first changed layer against running each whole, and a perturbation made in a kernel against a copy: losses and resulting parameters the same on any placement, routes chosen per sign, records untouched until the step, and a model without `Trains<B>` running it |
| 18 | Trainable base weights: `Trainable`, views, biases, experts' base matrices, `Checkpoint::save` | Unquantized matrices and biases against numerical gradients, also unquantized matrices of an affine model; a quantized one refused when the model is built; a zero bias's bytes where claimed, and its gradient; an expert with a trainable base and no term gives `dW`, also on a peer and through eviction; a view no update changed isn't written again; the reference unchanged while base tensors train; a trained expert streamed and written back, bitwise as resident; a step smaller than `bf16`'s rounding survives save and resume; a failed update publishes no view on any owner; a save that stops at each point leaves no checkpoint or a whole one; replacing the source fails to compile without `.enable_base_weight_modification()`; an interrupted staging folder is refused and a published copy that keeps its mark opens |
| 19 | One layer taught alone, against given rows (after step 15's `Distill`) | Its gradients equal the same layer's in a full run with `Distill` on the same rows, also after a nonzero update of it; a layer that reads another layer's state; a second chunk continued from a layer's next state equals the full run's; a layer of a made-up model learns a known target; the [rules for data](#data) for the target rows |

Steps 2 and 3 can be built side by side; so can 6 and 9's families after 5. Step 9's whole routed models wait for step 6. Steps 13 to
19 each wait for step 4; step 13's check of an expert's refreshed denominator for step 6; step 14's prefix rows and step 19 for step
5's replay; step 15's routes for step 6; step 16 for step 9's draft layers; step 18's streamed experts for steps 7 and 8, and its check
of the reference for step 15; step 19 for step 15's `Distill`; their Metal kernels for step 10. They can be built beside each other, in
that order where they wait, and beside 10 to 12. Steps 15 and 17 deliver `BySequence` first; their tests in one window wait for step 11
and plan 8. On Metal, `LinearBack` on quantized and paletted records and tiled attention come before kernels for the small products of
terms. The shape tests of [what stays open](#what-stays-open) come with the step whose contract each tries, once that contract exists:
data parallelism's with step 8, the second `LinearGrad` form's with step 2, the pipeline pass's with step 8, host rows' with step 14.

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
- **For the further steps:** bytes read and written an update with trainable base experts, by range, with and without stepping on
  completion; the peak of unfinished folds; `Perturbed` in one window, branching at the first changed layer, against one sign at a
  time; DoRA's denominator reads; a preference run's second epoch with kept reference statistics against making them again; time
  waiting for targets and the experts' demand waits, with targets read ahead and not, on the experts' disk and on another; link bytes
  per remote pick.
- **Kernels to come first on Metal,** after `LinearBack` and attention: attention over positioned spans in one submission, `HeadStats`
  tiled for the trunk's head and the draft's, and terms' and table rows' small products batched by shape, each row's order kept.
- Each with the workload, revision and setup named before its table, and only on hosts given to it.

## Where it stands

**Step 1 built:** each stage's backward declaration, its place before passes and the trainable parameters it uses (`ParamUse`);
`ir::backward`, from seeds of values (each a contribution like any other) and of states, down to the lowest trainable parameter, also
through the kept part of a state an earlier chunk trained (`Seeds::kept`). Backward visits stages latest place first, which every
gradient's dependencies keep whatever passes moved, so every sum (of a value's gradients, a state's, a parameter's) adds in that
order; a plan whose places a pass broke is refused. Backward stages keep their states' gradients (`GradientUse`) in their block, and a
plan orders and keeps them, and those that add to parameters, by those effects. Expert parallelism's fragment is built only for a
training plan (`StepPlan::for_training`, or stages that use parameters): it covers the stateless stages a pass put in one block's
place, named by what they write, each of its stages with its own parameters. It runs on the gradient of the one covered value stages
of later places read, whole or, with that gradient absent, not at all, and contributes only to what its covered stages read with a
gradient. `Stats<B>`, `Trains<B>`, `TrainsPass<B>` and their lowerers come with compile-fail tests. Backwards are derived from
GLM-5's, Qwen4's, Qwen3.5's and Llama's prompt plans, with every attention, feed and block of experts trained: each has a backward,
and Qwen4's guessing layer has none; GLM-5 and Qwen4 also on two and three ranks, every value's gradient summing the same
contributions in the same order. The contracts that have no user yet come with their first: `Fold` with step 2's `LinearGrad`,
`Replays` with step 5, `ParamStore<B>`, `ParamKey` and `Capture` with step 4, `PlanCtx`'s training request with the trainer. The tiny
backward run moves to step 4 for its dense layers and to step 6 for its routed one, once step 2's families exist.

**Step 2 built:** on the CPU, `LinearBack` (dense, affine and paletted, with the weights the forward used for each arithmetic, and a
`dY` that `bf16` can't hold), `LinearGrad` and its fold (one running sum in row order across calls; its partial's layout is the
form's, and a second form, of fixed blocks of rows, made in a test and folded as an owner folds, gives the same bytes for two chunk
lengths that are multiples of a block), both norms' backward, `Elementwise`'s, SwiGLU's, the feed-forward layer's by default from its
parts', and `AddGradient`, which adds a gradient into another. Each is checked against `torch`'s autograd, within 1e-5 of the larger
of a value and one (1.8e-6 measured, for the feed-forward layer), and against numerical gradients at several shapes, within 1e-3
(9.5e-5 measured, for the widest product), a bound that a norm's gradient without its mean's term fails; and a contribution added in
place, or by `AddGradient`, against the sum of two, bitwise. Where a function bends, gradients follow the reference's autograd: none
through a clamp at or past a limit, a rectifier passes `NaN`'s. Then `RotateBack` (the opposite turn); `AttendBack` with `Softmax`,
`Sink` and score steps, whose training forward writes each row's and head's largest score and sum in the layout and form its backend's
arithmetic keeps them (`AttendBack::norms`; the CPU's sum in `f64`, as it summed), its output the plain read's bytes in `f32` and
`bf16`, and whose backward makes each weight again from them, one key at a time and never kept, giving the gradients asked for of
queries and of every key and value it reads, the cache's rows before the step included, in `f64`, none through a score step where it
stops; `ResidualBack` with `Plain`'s, its mix's gradient returned by `exit_back` and taken by `enter_back` as the forward's mix is,
with the saved operands each kind reads and the gradients asked for; and `TokenStats` with `TokenStatsBack`, each row's `[log p, log
Σ]`, its `log p` unchanged by a shift of a row's scores and its `log Σ` moved by it, the backward making its normalization again from
the scores, a target out of range failing the batch, and mean cross-entropy's seed giving the reference's gradient. Attention is
checked against autograd within 1e-6 (2.4e-7 measured) and numerically within 1e-4 (1.4e-5), on two sequences in a call, grouped
heads, a window, a sink and a soft cap, a bound that a read without its sink fails; equal large values give the scores no gradient, a
row that reads nothing reads zeros and one of all `-∞` scores `NaN`, as the reference's softmax, and a `bf16` read's gradients are
those of its values in `f32`, bitwise. And `HeadStats` at the decoder's `Ends`: `EndsStats` runs the head and `TokenStats` over a
`Blocking` of a chunk's rows, holding one slot of buffers for each size of block, reused, and `EndsBack` makes each block's scores
again for the rows' gradient, the head owning its own backward (`score_back`, with the rows and an optional fold of its matrix's
gradient, going on across the blocks in row order). Blocks are a form of `Table` (`Table<_, Blocks>`, only where the backend claims
`ExactLinear`, and `ExactLinearBack` for the backward; `Table<_, AtOnce>` elsewhere, refusing blocks), each form with implementations
of its own, so a backend's tiled form is a type with its own. `EndsStats::path` (statistics alone) and `EndsBack::path` (a training
step, both directions) choose before the step, against the room each pass's own layout of buffers holds (`EndsStats::room`) and the
widths the backend copies: blocks where the head takes them for the passes that run and they fit, else the whole chunk, which copies
and keeps nothing, where it fits. `room` counts the call's own buffers; the trainer (step 4) reserves a backend's own scratch for
running them apart before it chooses, and checks the whole host's peak there. Blocks give the whole chunk's statistics, rows' gradient
and head gradient bitwise, in `f32` and `bf16`, at two shapes and blocks of every size; the head's gradient against central
differences of its weights and a fold of cancelling rows on the host, in row order, bitwise. The table head's product is the stored
one under either profile, so *Native* and *Replay* give it the same bytes on the CPU. A backend's tiled form over the vocabulary comes
with its kernels. `Add`'s backward, each input's gradient its output's, comes with its lowering in step 4; `LinearBack` joins the
product contract's read decision with the first backend that makes one (Metal's, step 10), and runs on leased expert records with step
6.

**Step 3 built:** `Term<B>` (`layers-base`): a product's term is an `Option` of its record beside its arithmetic, added where
`AddAt` says; a term runs what it does through families its impl bounds on. `NoTerm`'s record can't be made, so a product never has
one. A term is given its product's widths (`TermUse`), which the matrix's own shape (`Linear::shape`, new) and its record must fit, and
makes its product (`Term::product`): after the base's rounding by default, inside it through `Linear::matmul_plus`, an addend's zero
added as `−0.0` there too, which a backend whose kernels add there implements (the CPU's does; by default it is refused). `LowRank` is
LoRA through `LowRankProduct` (`((x · Aᵀ) · Bᵀ) · scale`, in `f32`, its rank explicit) and `AddTerm` (`T(out + term)`, a term's zero
added as `−0.0`); with `B` zero, and `x · Aᵀ` and the scale finite, it adds zero. `Product::encode_with` and
`FeedForward::feed_forward_with` (`SwigluTerms`) are the term-aware entries, each all encoded or, if it fails, none; with no term, the
feed-forward layer is `feed_forward` itself, and its default with terms runs the products one by one, the grouping of the CPU's and
CUDA's forms; Metal's override keeps its fused form's grouping (gate and up each at the width of both where stacked), each term after
its product. On the CPU: LoRA against PEFT's forward written out in `torch`, with the same weights (in `f32` within 1e-6, 2.4e-7
measured; in `bf16` within one rounding, none measured); against a host program bitwise, added after the rounding and inside it, with
values for which the two differ; a record for another product of as many bytes refused; at its identity (`B` zero) every bit of the
plain product, both zeros included, added after the rounding or inside it, and of the plain feed-forward layer; widths the matrix
doesn't have refused; a biased product adds its bias, then its term, bitwise where the other order differs; a refused term leaves its
batch as it was. A term that reads the base output of a biased product is refused until one needs it (DoRA, step 13). Metal and CUDA
have `LowRankProduct` and `AddTerm`, whose zero term leaves every bit but a NaN's, subnormals included; neither adds a term inside a
product's rounding yet, which is refused. CUDA's tests take the CPU's bytes for low-rank products, additions and terms on plain and
biased products, and for the feed-forward layer the steps its device's `exp` carries through the sums, as for the experts block; at the
identity, every bit of its plain ones. They wait for a GPU, and pass with the CPU in CUDA's place. Metal's take the CPU's within bounds
of the largest value (in `f32` 2e-6, 7.5e-7 measured; in `bf16` 2^-7, 2.4e-3 measured) and its additions bitwise, but where a nonzero
term meets a subnormal or makes one, which Metal flushes; at the identity, every bit of Metal's plain product and layer, stacked or
not, over widths among which stacking changes its bytes; a term inside a layer's product refused, its batch left as it was. A composed
model's parts take terms as the bullet [in a composed model](#trainable-terms) says: `Feed`, `Mixer` with its `Keys` and `Reading`,
`TokenPart`, `DraftJoin` and `Ends` name a slot for each product (`GatedDelta` none yet), `Decoder<M, B, E, T>` holds them, and
`with_terms` checks them and gives a model of its own; `EndsStats` takes the term type, and `EndsBack` stays without terms until a
term's backward gives its share (step 4). On the CPU, a made-up Qwen4 with experts, n-grams and its layer that guesses: every term at
its identity leaves every byte of its scores and guesses; each of its 41 products' terms alone, in `f32`, gives the model with that
product's matrix merged (`W + s · B · A`) within 2e-6 of the larger of each value and one (5.7e-7 measured), and moves it 5e-4 at least
from the plain model (6.3e-4 measured); in `bf16`, a term added inside its product's rounding gives other bytes than after it, on each
product where the two round apart; records of another shape, of rank 0, of another kind of part, of another layer's experts, of a join
without a layer that guesses, and of keys or values in a layer that only reads are refused as the model is built, and a sequence of the
model without terms is refused by the one with. A head's term gives the statistics of its scores bitwise, whole or in blocks, and its
values count in the head's room; a blocked head refuses a term without `ExactTerm` (a compile-fail test); in `bf16` a feed-forward
layer adds each term after the rounding or inside it, as its products do, and the two differ. On Metal the parts' families are the ones
its tests above qualify. GLM-5 takes them on `Glm5<B, P, S, D, T>` (`Glm5Terms`): each layer's dense layer or shared experts, the head
and the join of its layer that guesses; its attention, one kernel, none until step 9. On the CPU, a made-up GLM-5 with its layer that
guesses, decoding a token a step: every term at its identity leaves every byte of its logits and guesses; each of its 14 products'
terms alone, in `f32`, gives the model with that product's matrix merged within 4e-6 (1.3e-6 measured) and moves it 0.1 at least (0.14
measured); records of another shape, a layer too few, a feed-forward layer's on a layer without one, a join's without a layer that
guesses, and a sequence of the model without terms are refused. On that GLM-5, its layer that guesses on, with a term on each product,
routed experts frozen: a store that evicts experts and loads them again (as its recording shows) gives the bytes of one that loads each
once; experts split over 2 and 3 emulated ranks give one rank's logits and guesses, bitwise, which the terms change. A term made
outside `rheon-layers-base` that reads its product's base output (`T(base + T(c · base))`) leaves every byte at `c = 0`, and on each
product alone gives the model with that matrix grown to `(1 + c) · W` within 2e-6 (7.2e-7 measured), 0.1 at least from the plain model
(0.17 measured); a biased product refuses it. A model with terms on a backend without `TermBack` is checked with step 4, which brings
it. Term files as their bullet says: `ProductKey` (`rheon-core`), `TensorFile` and `rheon-weights-safetensors`' `save` (beside its
destination, then renamed), `TermFile` with `encode` and `decode` (`rheon-layers-base`), and each part kind's naming trait
(`MixerSlots`, `KeysSlots`, `ReadingSlots`, `FeedSlots`, `TokenSlots`, `EndsSlots`, `JoinSlots`); models give their records
(`term_records`) and take them (`DecoderTerms::from_records`, `Glm5::terms_of`), never a file. On the CPU, the made-up Qwen4 and GLM-5:
terms written to a file, on disk, and read back give the same records' bytes and the same model's bytes; a file of terms at their
identity gives the plain model's; a file of some slots (an attention layer's queries, the feed beside experts, the join) reaches those
slots; transposed factors, a rank the factors haven't, another term kind, another base, a record no slot takes and one missing a field
are refused; two term sets name two models, and a file read again the same one. Stacked `A`s come with step 4, where `Kept` captures
their product and what they save can be measured; with that, step 3's own work is done. Uses sliced and transposed come with step 9.
Routed experts' terms are step 6's; the router's, steps 6 and 15's.

**Step 4, in pieces,** each a pull request of its own, in this order, each contract with its first user: (1) `TermBack`, `LowRank`'s
on the CPU and the outside term's, and `product_back_with`; (2) the parts' backwards with their terms (attention's mixer, the gated
feed, the head's blocked backward qualified again), called directly in tests; (3) the lowering of the backward (`GradSum`'s, `Trains<B>`
for `Decoder`; `Add`'s with step 6's routed fixture) with what it reads, `ParamKey`, a resident record store and capture under
`Kept`, then cross-entropy, `Adam` and `rheon-train`'s trainer with `BySequence`: LoRA on a made-up Llama, the tiny backward run's
dense layers; (4) saving and going on, under the manifest rule; (5) stacked `A`s, measured. Piece 1's checks: `LowRank`'s gradients against
autograd of PEFT's forward in `torch` and against numerical gradients in `f32`; in `bf16`, after the base's rounding and inside it,
against a host program that passes the rounding through, with a `dy` that `bf16` can't hold; `B` zero giving a nonzero `dB`; a fold
over two calls giving one call's bytes; each gradient asked for alone giving the bytes it gives with the others; `product_back_with`
with no term giving `LinearBack`'s bytes, and one added to a gradient that isn't zero giving the bytes of its whole `dx` added once;
the outside term's gradients through the base output against numerical ones; and compile tests: a term without `TermBack` has no
backward, and a product with a `LowRank` term (`product_with`) on a backend without `LowRankBack` still runs.

**Step 4, piece 1 built:** `TermBack<B>` (`layers-base`), each of what it gives asked for apart (`TermGrads`), from the rows of the
forward (`TermRows`); `NoTerm`'s, which never runs; `LowRank`'s, through `LowRankBack`, which makes only what is asked for, and two of
`LinearGrad`'s folds, which keep the sizes of the record they were made for and refuse another's; and `product_back_with`, all
encoded or none. On the CPU: LoRA's
gradients against autograd of PEFT's forward in `torch`, in `f32` and of rows rounded to `bf16`, within 1e-5 of the larger of a value
and one (4.1e-7 measured), and against numerical gradients at three shapes within 1e-4 (1.1e-5 measured; each is of a function linear
in what it moves, so a step of 0.5); `B` zero gives a nonzero `dB`; folds over two calls give one call's bytes, in `f32` and `bf16`;
each gradient asked for alone gives the bytes it gives with the others; a product's backward with no term is `LinearBack`'s, bitwise,
and in `bf16`, with its term added after the rounding and inside it, a host program's that passes the rounding through, bitwise, with a
`dy` that `bf16` can't hold and a scale that isn't a power of two; a whole `dx` added once to a gradient of one, where its base's and
term's shares cancel, gives one; a fold for another record of as many bytes a call is refused after the base's `dx` is encoded, and
leaves the batch as it was; GLM-5's outside term that reads the base output, through it, against numerical gradients; a base output
given to a term that doesn't read it, or its gradient asked of one, is refused; and the compile tests.

**Step 4, piece 2: the parts' backwards with their terms.** Called directly in tests; their lowering is piece 3's.

- **Terms in a backward.** A part's backward takes its terms as its forward does (`Terms<&T::Record>`), and beside them the
  gradients in progress of those that train, `&mut Terms<T::Grads>`: a slot there is a term that trains. Before anything is
  encoded, a gradient whose term's slot is empty, says another place, or is of an arm that didn't run is refused. Each product's
  pair goes to `product_back_with` as piece 1 has it, reborrowed for each call. `TermBack::Grads` becomes `Send + Sync`, as a
  part's `Terms<R>` asks of a tree of them (`LowRank`'s where its backend's fold is `Sync`); `LinearGrad::Fold` stays `Send`. Making a model's gradients for its terms comes with piece 3, their first user.
- **What is asked.** Each part's backward takes `dx: Option<Contribution>` and the gradients of the terms that train. Inside it,
  a gradient is made where `dx` or a term's gradient needs it: with only the gate's term training and no `dx`, the down product's
  and the activation's backward still run, the gate's product gives only its term's gradients, and the up product's backward
  doesn't run. A part adds its `dx` once, its products' shares summed in `f32` first.
- **Made again, as the forward made it.** A part's backward makes what is inside it again from its input rows and its states,
  through the forward's own code with its terms. `product_again_with` (new, beside `product_with`) writes the product's output and,
  for a term that reads the base output, gives that base output, through `TermBack::again` (new): by default, the base product
  into new memory and again into the output, then `Term::add`, as `rounded` makes it, the only form that gives such a term a base
  output, inside the rounding refused until a term needs it; a term that overrides its `product` overrides `again` with it. `Product`
  (biased) gains `again_slot` and `back_slot`, whose `dx` is its matrix's, the frozen bias giving none; the terms it refuses in its
  forward (inside its rounding, or reading its base output) it refuses here too. A backend whose forward override groups products
  otherwise (Metal's stacked gate and up) overrides the backward with it, or that backward isn't qualified there (step 10).
- **The base product's gradient.** `product_back_with` gains the base matrix's fold, `LinearGrad` going on in it, its sizes
  (`LinearGrad::sizes`, new) checked against the matrix's before anything is encoded: so a trainable
  head (and step 18's base matrices) folds the base output's whole gradient, `dy` plus what a term that reads the base output
  gives, made once for the fold and for `dx`, whichever is asked. The head's `table_back` runs through it.
- **The gated feed.** `FeedForwardBack::feed_forward_back_with<T: TermBack<Self>>`, beside `feed_forward_with`: with no terms it is
  `feed_forward_back` (when `dx` is asked), so a backend's fused override stays. Its default makes the gate and up products again
  with their terms, and the activation, which the down product's term reads, only when that has one; then runs the down product's,
  the activation's, the gate's and the up's backward, as asked, the up's `dx` added to the gate's, then the whole added once. The
  decoder's part gains `FeedBack<B, Q>: Feed<B, Q>` (`encode_back<T: TermBack<B>>`): `Gated`'s plain weights through
  `feed_forward_back_with`, its biased ones through the same composed steps over its `Product`s, one code for both. `Scaled` waits
  for its first model's training.
- **States' gradients within a step.** `StateBack<B>: State<B>` (`rheon-states`) begins here with its first part,
  `StateBack::Written`, the gradient of what one sequence's step wrote: for `Rows`, an `f32` tensor of the step's rows for each of
  its tensors; `Either` takes its arm's. The caller owns one place for it per sequence, state and step, empty until a contribution
  comes, and gives it to a part only where the backward plan has it add or read there (`GradientUse`'s `adds_step`, `reads`). A
  part that reads the step's rows (`Effect::ReadsStep`) and is given it adds its contribution, the first written, each next added,
  in backward's visiting order; the part that wrote them (`Effect::Writes`) takes the sum, if any, adds its own read's gradient
  last, and runs it back through its products. The gradient of kept rows, the incoming state's, is step 5's, as is the outgoing
  state's; until then a read makes it and drops it.
- **Attention's mixer.** `MixerBack<B, Q>: Mixer<B, Q>` with `encode_back<T: TermBack<B>>`, given the forward's input rows `x`, `dy`
  if its output has a gradient (a writer whose only gradient is its readers' has none), how it used its state (`Effect`), its
  states as the forward's step left them, unpublished (each `Held` with its step's part as `Access::Read`, or `Access::None` for
  `ReadsKept`; under `Kept`, piece 3's captured step), and each sequence's place for `Written`, if given. `Either` and `Same` take their arm's.
  `Attention` with a reading by `Sources` runs its choices' backwards:
  - `KeysBack` (`Grouped`, `GatedGrouped`): `again` makes the queries (normed, then rotated) and what `output` needs (the gates),
    keeping what their backward reads (each product's output before its norm, and the base outputs its terms read); `output_back`
    gives the read's gradient, the output product's terms' gradients, and the gates' (`T(read · T(sigmoid(gate)))`'s, by
    `ElementwiseBack`); `make_back` takes the queries' gradient and, for a writer, the step's keys' and values' (`Written`, joined
    over its sequences), and gives `dx`: queries and keys back through their rotation, then each through its norm (`RmsHeads`
    leaves values as they are), then its product; the products' shares summed in the order the forward runs them (gates,
    queries, keys, values), then added once.
  - The reading's backward, for a reading by `Sources`: `attend_normalized` (the read and its norms) made again, then
    `attend_back`; a trait of its own for it comes with a second reading (step 9's index),
    asking for keys' and values' gradients of a writer that needs its own (for `dx`, or a key's or value's term) and of a reader
    given a place for `Written`; a reader without one asks for none. They cover every row the step read: each sequence's last
    rows, the step's, go to its `Written`, or straight to `make_back` for a writer given none; the rows before them are kept rows.
  - `HeadNormsBack` (`NoNorms` gives the gradient back as it is; `RmsHeads` through `RmsNormOnceBack`) and `RotationBack`
    (`NoRotation` as it is; `Rotary`, `PartialRotary` through `RotateBack`). Their weights and tables don't train.
  - An indexed reading, gated delta and latent attention come with step 9.
- **The head.** `EndsBack<B, Q, T: TermBack<B> = NoTerm>`: `score_back` and `score_stats_back` take the head's terms and their
  gradients, and `dx` as asked, scoring each block again with its terms; the term's gradients go on block after block in row
  order, as the head's own fold does. Blocks take a term that claims them for its backward, `ExactTermBack<B>: TermBack<B> +
  ExactTerm<B>` (new; `NoTerm` and `LowRank` claim it): a row's share of `dx` and of the base output's gradient are its own whatever the
  call's width, and its gradients summed over rows in order across calls give the same bytes however the rows are split. A
  backward's room and path come from one layout of what is asked (`dx`, the term's and the head's gradients), the layout the
  encoding runs: for each block its batch keeps, what the term's backward holds (`TermBack::scratch_back`, new: `LowRank`'s `h`,
  `g` and `dh`), the base output it reads, made again, and what `product_back_with` holds (the base output's gradient for a term
  that reads it, a whole `dx` when added); the joined `dx` only when asked.
- **Checks**, on the CPU: the feed, plain and biased, with a `LowRank` term on each product: `dx` and the terms' gradients against
  autograd of PEFT's forward in `torch` (`f32`, and rows rounded to `bf16`) and numerical gradients at several shapes; without
  terms, `feed_forward_back`'s bytes; the gate's term alone training, without `dx`, against autograd. Attention's mixer, `Grouped`
  with `NoNorms`, `Rotary` and a sink, and `GatedGrouped` with `RmsHeads` and `PartialRotary`, grouped heads, key and value widths
  apart, two sequences in a call with kept rows before the step, and a `LowRank` term on every product: `dx` and every term's
  gradients against autograd in `torch` and numerical gradients; a layer that reads the step's rows of another, the loss on the
  reader alone and terms on the writer's keys and values, a chunk longer than the sliding window, against autograd of the two;
  a reader not given the place adds nothing, and two readers and the writer whose contributions cancel give the sum in
  visiting order; each `Either` arm. For every part: the terms' gradients without `dx` give the bytes they give with it; `dx` added to a nonzero
  gradient where its shares cancel gives the bytes of its whole added once; a gradient for an empty slot, another place or an arm
  not run is refused, with nothing encoded. The head with a `LowRank` term and one made in the test that reads the base output:
  blocks against the whole chunk, bitwise, in `f32` and `bf16` and blocks of every size, for the rows' gradient, the head's and
  the term's, with and without `dx`; the head's and the terms' gradients against numerical ones; the room counted by hand, scoring the
  head again, a term that reads the base output and a short last block included, and a budget at it taking blocks and one byte below
  not; the base matrix's fold of another shape refused, the fold and batch as they were; a term that overrides its product, through
  `again`; and compile-fail tests of a blocked backward with a term without `ExactTermBack`,
  one that has `ExactTerm` among them.

**Step 4, piece 2 built:** the parts' backwards with their terms, as its design above says, called directly in tests on the CPU.
`layers-base`: `TermBack::scratch_back` (of each call, as `TermAsked` says what it is asked) and `again`, `ExactTermBack`, `product_again_with`, `Product`'s `again_slot` and
`back_slot`, `product_back_with` with the base matrix's fold (`ProductGrads`, checked by `LinearGrad::sizes`), `trained_slot`
(`TrainedSlot`), and `Shares`, the part's input gradient summed in its products' order and added once, zeros where no share comes.
`layers-ffn`: `feed_forward_back_with` and `swiglu_back_with`, which runs a SwiGLU's products as `SwigluProducts` gives them, plain
or biased, one code; `rheon-decoder`: `FeedBack` for `Gated`, `EndsBack<B, Q, T>` with `score_again`, `scratch_back`, `room_back`
and `Asked`; `rheon-states`: `StateBack::Written`, for `Rows` and `Either`; `rheon-mixers`: `MixerBack` for `Attention` by
`Sources` over keys kept as rows, `Either` and `Same`, with `KeysBack` (`Grouped`, `GatedGrouped`), `HeadNormsBack` and
`RotationBack`, and `StatesBack`. Attention checks every term's gradient and the places of what a step wrote before encoding, reads
back only to what is asked (a term of its output alone stops at the read, and keys and values are asked only of a writer that needs
theirs or of a reader given a place), and changes those places only once all is encoded. The term made in GLM-5's tests that reads the base output is shared by the tests that need one
(`rheon-testing/src/grown.rs`). Checks, on the CPU, in `f32` against autograd within 1e-5 and against numerical
gradients within 1e-3 of the larger of a value and one: the feed, plain and biased, with LoRA on each product, against autograd of
PEFT's forward (2.4e-7 measured) and numerically at two shapes (2.3e-5); its gate's term alone training without `dx`; without terms,
`feed_forward_back`'s bytes; in `f32` and `bf16`, the terms' gradients without `dx` their bytes with it, and `dx` added to a
gradient its whole added once; a gradient of another place or for a product without a term refused, `dx` as it was. Attention,
`Grouped` with `Rotary` and a sink and `GatedGrouped` with `RmsHeads` and `PartialRotary`, four query heads to two, keys 6 wide and
values 4, two sequences of kept rows and steps in one call, LoRA on every product: `dx` and every term's gradients against autograd
(4.2e-7) and, for the first, numerically (6.2e-5), the kept rows held as the incoming state; the terms' gradients without `dx` their
bytes with it; a layer reading the step's rows another writes, under a window of 3 rows and a step of 5, the loss on the reader
alone and terms on the writer's keys and values, against autograd of the two; a reader not given the place adds nothing, two
whose contributions cancel give their writer zeros, and two large ones that cancel, then the writer's own, its bytes alone;
`dx` added to a gradient, its whole added once; a refusal once a read's or a writer's backward is encoded leaves the places as
they were; `Either`'s first arm its bytes, the other arm's gradients refused; a gradient for a reader's keys refused with nothing
encoded, the batch run. The head with a `LowRank` term and one that reads the base output: blocks of
every size against the whole chunk, bitwise, in `f32` and `bf16`, for the rows', head's and term's gradients, and those without
`dx` their bytes with it; against numerical gradients (9.8e-5), the head's of the base output's whole gradient; rooms counted by
hand, a frozen term's with a short last block among them, a budget at the blocked room taking blocks and one byte below not; a
base matrix's fold of other sizes refused, nothing encoded; and the compile-fail test. Not checked here: against
autograd in `bf16`, and a term that overrides its product (there is none yet).

**Step 4, piece 3: lowering the backward, and the trainer.** Its first user is LoRA on a made-up Llama on the CPU, which is also
the tiny backward run's dense layers; its routed layer, and `Add`'s backward, come with step 6's routed fixture. Each sequence is
one step here: sequences longer than a step, and states' gradients between steps, are step 5's.

- **A training plan.** The trainer resolves the keys that train (`ParamKey`, `rheon-core`, new: a term's product address,
  `ProductKey`; experts' and rows' forms come with their users) against the loaded model, which names the stage that runs each
  product (`Trains::uses`, failing on a key it has no record for, or whose term has no parameter tensors to step and rebuild, which
  may still run frozen), and chooses its head's path once, for what the backward is asked
  (`EndsBack::path` with the `Asked` the uses give: the rows' gradient where a part trains, the head's term's where it does), from
  the decoder's training setting (a wanted `Blocking` and a budget, whole and unbounded by default); statistics alone choose through
  `EndsStats::path` (`Stats::statistics`, new), needing neither. `PlanCtx` carries what that gives (`Training`: the uses, and the
  head's rows a block, none for the whole chunk), so `Decoder::plan` lays out a training forward: every row scored, `HeadStats` in place of `Head` with the targets as an input and its rows a block (`Block::HeadStats` gains
  it), each
  layer's exit and the next one's entry as two stages instead of `ResidualStep`, and `train` on exactly the stages the uses name:
  `ParamUse::Part` for a part's, and `ParamUse::Ends` (new) for the head's term.
- **Statistics and backward lowering.** `Decoder` implements `Stats<B>` (`HeadStats` through `EndsStats::score_stats`) and
  `Trains<B>`: `Back` of `Attention` (`MixerBack`), `FeedForward` (`FeedBack`), `ResidualEnter`, `ResidualExit`, `ResidualMerge`
  (`ResidualBack`) and `HeadStats` (`EndsBack`, its gradient of the head's term too), both lowerings over the blocks the stage
  names. A block without a backward in this model (token parts, routed experts,
  `ResidualStep`) isn't owned, so `lower::check` refuses its plan before anything is encoded. `GradSum` is lowered by the trainer's
  lowerer (`Sums`): the first contribution copied, each next added with `AddGradient`, in the stage's order.
- **States in a backward.** Backward stages keep no forward effects. `Back` records the forward block's uses as reads alone
  (`Back::reads`, set by `ir::backward`, not counted by `validate`'s effects or by a step's all-or-none writing), and `lower::check`
  compares them with `ArchBack`'s, which are its forward block's. Lowering gives a backward stage a read-only view of the step as the
  forward left it (`StageSequences::read`: the step's part as read for `Writes` and `ReadsStep`, none for `ReadsKept`); the lowerer
  knows each part's original effect from its loaded layout. The places of what a step wrote (`StateBack::Written`) are kept for the
  step by the trainer, per state and sequence, and a stage gets its state's places where its `GradientUse` says it adds there or
  reads them. `Step::encode_training` (new) preflights the forward and the backward plan before encoding either, lowers both into the
  step's batch, and poisons the step if either fails partway; `Submitted::discard` (new) waits for every segment and publishes
  nothing, so a training sequence's state is never kept.
- **Capture under `Kept`.** The trainer keeps every forward value the backward plan saves (`Backward::saved`): marked kept in the
  forward's `Bindings` before it is encoded, and moved, after, to the backward plan's inputs. This is the dense model's way, inside
  the trainer; `Capture`, a handle in `LowerCx` and `Drive::land`, comes with the first value a lowerer or landing replaces (piece
  5's stacked `x · Aᵀ`, step 6's routes).
- **Gradients and records.** `Trains<B>` gains the model's record types: `Grads` (a use's gradient in progress), `Gradient` (its
  partial), made and finished through it, and the tensors of a record's parameters and a gradient's, `f32`, in one order (from
  `TermBack::params` and `gradients`, new). A use's gradients in progress, one per use and step, are held for the step in a map by
  key (`Folds`, `rheon-train`), lent to `lower_back` through `ArchBack`; the step's batch then finishes them and adds the partials to
  the update's working sums, private to the update's attempt, and is waited for before the next sequence. Parameter records are a
  store of their own (`Resident`, `rheon-train`): each trained record's optimizer state and count, read while work is pending and
  replaced only when an update publishes; the parameters stay the model's records. A term kind rebuilds its record from new
  parameter tensors (`TermBack::rebuilt`, beside `params` and `gradients`); one whose parameters aren't buffers gives none, and has
  nothing to step. `OnDemand` (step 7) needs the shared keyed stores, which may land earlier with [plan 41](41-kv-cache.md).
- **Sums of partials.** A record's partials are summed in two levels, as [the same bytes](#order-of-work) says: for each use, the
  sequences' partials in data order, the first written, each next added; then the uses' sums in backward's visiting order. Each
  record here has one use, so the second level's first user is GLM-5's key-and-value map of two uses (step 9).
- **Objective.** `Objective` (`rheon-train`) says whether its seeds need the update's statistics. `CrossEntropy` doesn't: before the
  first forward it gives `(−1/N, 0)` for each unmasked row and `(0, 0)` for a masked one, `N` the update's unmasked targets, or says
  the update has nothing to learn, which then changes nothing. One that needs the statistics runs every forward first and keeps their
  captures, with its first user (step 15). The data gives each sequence its tokens and its targets with a mask: the next token, the
  last masked; a masked row's target is any valid id, its statistics not counted. The update's loss is the mean over unmasked rows.
- **Update, `BySequence`.** `rheon-train`'s `Trainer` holds the backend, queue, model, record store, objective and optimizer, and
  its backward update (`update`) is bounded by `Trains<B>`, so a model without it doesn't compile there. For each sequence in data
  order: one step of its forward and backward, its partials added to the working sums, waited for and discarded. Then the optimizer's
  step makes each record's next parameters and state into new buffers, in one batch, and each term kind rebuilds its records from
  them; once that batch has succeeded, the trainer publishes them together: the model's terms take the rebuilt records
  (`Trains::publish`), the store the new state and count, and the model a new identity. A failure at any point before drops the
  working sums and leaves the model, the store and the count as they were, the current version intact; recovery from a failed
  attempt across owners, under [updates](#updates)' protocol, goes on from the saved manifest.
- **`Adam`.** `AdamStep` (`layers-base`): `torch.optim.Adam`'s single-tensor path on the CPU (`foreach=False`): `m.lerp_(g, 1 − β₁)`,
  `v.mul_(β₂).addcmul_(g, g, 1 − β₂)`, `p.addcdiv_(m, v.sqrt() / sqrt(1 − β₂ᵗ) + eps, −lr / (1 − β₁ᵗ))`, its bias corrections
  computed as it computes them (in `f64` on the host, then `f32`), each element in that order into new moments and parameters.
  `Adam` (`rheon-train`) is the `Optimizer` slot's first choice; `Sgd`, `LazyAdam`, catch-up and `Adam8` come with their steps.
- **Checks**, on the CPU, a made-up Llama (grouped attention, a gated feed, a plain residual, a table head) with LoRA on each
  attention and feed product and on the head: the training forward's statistics bitwise the plain plan's head scores' statistics;
  every term's gradient of the mean cross-entropy against autograd of the same model in `torch` (`f32`) and numerical gradients, also
  with sequences of unequal masks, each compared at the update's `N`; `B` zero giving nonzero gradients of `B` and zero of `A`; a
  term on the last layer alone, no backward stage below it, and a head term alone; a test model whose second layer reads the step's
  rows the first writes, and a writer pruned below its reader, against autograd; the sums of partials, unit-tested with three
  cancelling partials, in data order; an update whose targets are all masked changing nothing; `AdamStep` against `torch.optim.Adam`
  over several steps, both moments and the parameters, within 1e-6 of the larger of a value and one; one update against `torch`'s
  update of the same model; a failure on the second sequence after the first contributed, and one in the step after a record was
  stepped, each leaving model, store and count as they were; a
  sequence of the model before an update refused after it; a model that memorizes a sequence whose next tokens its context decides,
  whose best loss is zero, below 1e-2 after repeated updates; a model whose part has no backward refused before encoding; and a
  compile-fail test of a model without `Trains` in the trainer.

**Step 4, piece 3 built:** as its design above says. `rheon-core`: `ParamKey`, `ParamUse::Ends`, `Training` in `PlanCtx`, the
head's block in `Block::HeadStats`, `Back::reads` and `Back::wiring`, `StageSequences::read`, `Lent`, `ArchBack` with its lender,
`Stats::statistics`, `Trains`' records (`state`, `uses`, `grads`, `finish`, `gradients`, `params`, `rebuilt`, `publish`),
`Step::encode_training` and `Submitted::discard`; `rheon-layers-base`: `TermBack::params`, `gradients`, `rebuilt` and `fits_as`, and
`AdamStep` with the CPU's; `rheon-decoder`: the training plan, `Stats` and `Trains` for `Decoder`, and its head's setting
(`with_head`); `rheon-train` (new): `Folds`, `Sums` and `add_partial`, `Objective` and `CrossEntropy` with `Example`, `Optimizer`
and `Adam`, and `Trainer` with `gradients` and `update`. Checks, on the CPU, on the `plain_f32` Llama of `rheon-arch-llama`'s
fixtures with a `LowRank` term on each of its 21 products and its head, rank 2, against its authors' public code with the same terms
differentiated by `torch` (`fixtures/generate_train.py`): the mean cross-entropy of two sequences of unequal masks, exactly; every
term's gradient within 1e-5 of the larger of a value and one (5.4e-7 measured); one update against `torch.optim.Adam`'s within 1e-6
(6e-8 measured); three terms' gradients against numerical ones within 1e-3 (4.9e-5 measured); `B` zero, each term's gradient of `A`
zero and of `B` not; terms on the last layer alone with no backward stage below it, and the head's term alone, their gradients the
same; the training plan's statistics bitwise the plain plan's scores' statistics; an update with every target masked, nothing
changed; a failure in the optimizer's step after a record was stepped, and one in the second sequence's step after the first's ran,
each leaving the records and the count as they were, and the next update on each then bitwise a clean trainer's; a publication with a
record of other sizes, or of rank zero, after one that fits, leaving every record and the model's sequences as they were; a sequence of
the model before an update refused after it; a key that no stage of the backward takes, or that one takes and doesn't give back,
refused; a backward of `ResidualStep` refused before encoding; and a sequence whose next tokens its context decides, learned to a loss below
1e-2. `AdamStep` against `torch.optim.Adam`'s single-tensor path over four steps, both moments and the parameter, within 1e-6 (6e-8
measured), and one case bitwise, whose first moment is scaled before it is divided, as the reference's; partial sums in their order, with large
partials that cancel. Not checked yet: a model whose layer reads the step's rows
another writes, through the decoder (piece 2 checks it at the mixer); that waits for a model whose layers share a step's rows.

**Step 4, piece 4: saving and going on.** Its first user is piece 3's trainer, LoRA on the made-up Llama on the CPU, with one owner;
several owners are simulated here and run end to end in step 8. Trainable base tensors come with their step.

- **Staged folders, moved down.** The contiguous copy's way of publishing a folder (a lock held by one writer, the staging folder
  named in it before it is made, an owner file with the writer's token, a folder left by a writer that died removed by the next, the
  rename that refuses to replace, the parent synced, a guard that removes the staging folder on failure) moves to
  `rheon-weights-safetensors` as `Staging`, as [training.md](../design/training.md#writing-base-weights) says it will, taking the lock
  file it records in and its staging folders' prefix. The contiguous copy moves onto it with its lock, names and bytes unchanged, and
  its tests unchanged: its destination's rename is still what commits it. A file replaced whole (`save`'s staged file, synced, renamed
  over, the folder synced, and the error that says so when only that last sync failed) takes bytes as well as a `TensorFile`
  (`replace`), so a manifest is written the same way.
- **A run's folder.** `Run` (`rheon-train`) is a folder the caller names, made for a run's name and its base model's `Version`
  (`Run::create`), and opened for that base (`Run::open`, refusing a run of another): a writer's lock (`.lock`), held while it is
  open; a manifest (`manifest.json`), replaced whole, the one record of which version is current; and a folder per saved version and
  owner, `g{generation}.{owner}`, the generation zero-padded to ten digits, each owner staging under a lock of its own
  (`.{owner}.lock`) and a prefix of its own (`.{owner}.staging.`) whatever the generation, so no owner's record overwrites another's.
  `Run::create` makes the run's folder whole, as `Staging` publishes one, with a manifest of generation zero, no owners and the run's
  own random id: a run always has a manifest, and one that can't be read is refused, never taken as empty. Each owner's folder holds a
  file naming the run's id and the owner, which proves it theirs. A generation is the save's own number, past every one the manifest
  or a folder names, apart from the update count, so a run may save again without an update (one with nothing to learn moves the data
  place, not the count). The manifest holds its format's version, the run's name and base, the generation, the count, and each owner's
  folder with each file's name, size and sha256, as training.md's manifest rule asks, since a saved version is copied and shared;
  reading refuses another format's version, and going on checks each file it reads against its size and sum. The sum is made as the
  file is written: the copy's hashing writer (`Hashing`) moves down to `rheon-weights-safetensors`, which gains `sha2`, and wraps the
  file before its header, so it covers header, padding and data; `save` and `replace` give the bytes written and their sum, and keep
  the error that says only the folder's sync failed. Saving reads nothing back. Going on reads each file once into memory, checks that
  buffer's length and sum, and parses the same buffer (`Safetensors::parse`), so the bytes checked are the bytes decoded. The copy's
  own sums are unchanged. Updates and forwards never hash. Saving a version: each owner stages its folder, writes its files into it,
  each synced, publishes it and reports it; once every owner has, the manifest is replaced, naming them all. Until that rename the
  version before is current, after it this one.
- **The manifest decides what is removed.** A folder is removed only as the manifest says: one of a generation past the manifest's is
  of a save that never became current. A save that fails before the manifest's rename removes its own folders; one whose rename
  happened or may have happened (its directory's sync failed, the process died) removes nothing. An owner, on opening the run, first
  removes its staging folder a dead writer left, as `Staging` does, then its folders of generations past the manifest's whose file
  proves them the run's and its own; any other folder is left as it is. In step 8, an owner on another host does the same only inside
  a request of the routing rank's to save or to go on, before it takes it, never as a message of its own. That request carries the
  run's attempt, its own number, which grows with every request of the run, and the manifest's generation, which may be older than one
  the owner prepared (going on from generation 4 after 5 was prepared and never became current); an owner refuses a request of an
  older attempt, or whose number isn't past the last it took, as every late message is, so a late request can't remove a version saved
  after it. Versions the manifest no longer names stay: removing them is the caller's, outside the run.
- **What a version holds,** for one owner: its terms (`terms.safetensors`), written by step 3's codec (`files::encode`) for model
  `Adapted { base, terms }`, the run's base, and its name with the generation as the terms' revision; and the trainer's state
  (`trainer.safetensors`): each trained record's optimizer state, by key, with the update count, the generation, the trained keys, the
  optimizer's kind and settings, the same `Adapted`, and the caller's place in the data, a string the trainer gives back and doesn't
  read. The trainer draws no random numbers yet; the first that does saves its generator's state here. The masters are the records
  themselves, which are `f32` (`LowRank`), so a saved version holds them exactly; a record whose model type isn't `f32` keeps an `f32`
  master, saved here, with the first such record.
- **A model's terms, written and read.** `SavesTerms<B>` (`rheon-layers-base`, beside `TermFile`), the model's capability for its term
  file: `write_terms(&self, &Adapted) -> TensorFile` (`term_records`, then `encode`) and `read_terms(&mut self, &TensorFile, base:
  &Version) -> Adapted`, which decodes, then refuses, before anything changes, a file of another base, one whose products aren't
  exactly the model's occupied slots, frozen terms included, a record added at another place (`AddAt`) than its slot's, and a record
  of other sizes (`TermBack::fits_as`); then takes them all and a new identity, so a sequence of the model before is refused.
  `Decoder` implements it from `term_records`, `decode` and `replace_records`; GLM-5's comes with its first run.
- **An optimizer's state, written and read.** `SavesState<B>: Optimizer<B>` (`rheon-train`), a capability of its own that `save` and
  `go_on` need, so an optimizer that never saves needs no codec: its kind (`KIND`), its settings as metadata, `write(backend, &State)
  -> Vec<(field, TensorDesc, bytes)>`, read back, and `read(backend, params, fields) -> State`, checking each field's descriptor
  against the record's tensors. `Adam`: its rate, betas and `eps` by their bits, and each tensor's `m` and `v`, `f32`, its element
  count. Going on with other settings is refused, since its next step would differ; a schedule that changes them is a capability of
  its own, saved with the run.
- **Saving and going on.** `Trainer::save(&mut Run, data: &str)`, between updates: the trainer's own owner, its two files, then the
  manifest; it gives the generation. `Trainer::go_on(&Run)` reads the current version whole and checks it before anything changes: the
  manifest; the trainer's file, whose generation, count, name and base are the manifest's and whose `Adapted` is the terms file's, of
  the trainer's optimizer kind and settings, of exactly the trainer's keys, with a state for every key when the count isn't zero
  (every update steps each one) and none when it is; each state's fields against the model's records; then the terms (`read_terms`),
  whose own checks run before it changes anything; then it takes the states and the count, and gives back the place in the data. A
  refusal leaves the model, its identity, the states and the count as they were. Going on from the version before a failed update is
  piece 3's recovery from a failed attempt.
- **Checks,** on the CPU, the `plain_f32` Llama with piece 3's terms and fixture update: two updates, a save, two more; and a new
  trainer of the base model with terms of the same products at their identity, gone on from that save, two more: records, moments and
  count bitwise the first's, and the data place given back; a second save at the same count, after an update with nothing to learn,
  gives back its own data place. The saved terms file, read as a serving model reads it (`decode`, `from_records`, `with_terms`),
  gives the trained model's statistics bitwise. Saves that stop: after the terms file; with a second simulated owner failing after the
  first published and synced its folder; with the writer gone just before the manifest's rename and just after it, and with the
  directory's sync failing after it (each as the save's steps, driven by the test): the manifest names the version before or this one
  as the rename did or didn't happen, going on from it is bitwise a run that saved there, a version the manifest names is never
  removed, and the next open removes the rest, each owner its own; a staging folder and lock record a writer left behind are removed
  by the next save, which succeeds; a first save that stops after an owner published, then a retry that succeeds, with a folder in the
  run that isn't an owner's, which is kept; and, with owners simulated, a new attempt going on from generation 4 after an owner
  prepared 5, then the old attempt's late request refused, and the run going on from 4 and saving again. Refused, each leaving the
  model usable as it was, its states and count: another optimizer's state or settings, a missing state at a nonzero count, other keys,
  a terms file of another base, products or `AddAt`, two files consistent with each other but of another generation than the
  manifest's, moments of other sizes, a manifest naming a missing file, one of another size, or one with a data byte changed, its size
  and header still valid, a manifest of another format's version, a run of another base. The base checkpoint's files are the same
  bytes after training and saving. The contiguous copy's tests pass unchanged on `Staging`.

**Step 4, piece 4 built:** as its design above says, but for the request numbers that fence an owner on another host, which come with
step 8's requests, the first that carry them: on one host an owner cleans up only when the run is opened. `rheon-weights-safetensors`:
`Staging`, `Published` and `Stage` (moved from the contiguous copy, whose files, names and tests are unchanged), `Hashing`, `FileSum`,
`plain_name`, `replace`, `save` giving each file's length and sha256, and `save_new`, which never renames over a file, also one the
file system takes for the same name; `rheon-layers-base`: `SavesTerms`, `adapted_of` and `name_adapted`; `rheon-decoder`: `SavesTerms`
for `Decoder`; `rheon-train`: `SavesState` and `Adam`'s, `Run` with `Manifest`, `Owned`, `Owning` and `Receipt`, and `Trainer::files`,
`save` and `go_on`. A commit takes only receipts of its run, its save attempt (a random id, new with each save and each opening) and
its generation; a commit whose outcome it can't read back stops the run handle, reads included, until the run is opened again; each
save first removes the folders of saves that never became current. Checks, on the CPU, on the `plain_f32` Llama with a `LowRank` term
on each of its 21 products and its head: two updates, a save, two more, against a new trainer of terms at their identity gone on from
the save and updated twice: every record, every moment and the count bitwise; a second save after an update with nothing to learn
gives back its own data place; the saved terms file read as a serving model reads it gives the trained records and the update's loss
bitwise; a save that stopped after its terms file, and one whose second simulated owner failed after the first published, leave the
version before, gone on from bitwise as a run that saved there; going on from another optimizer's kind or settings, other keys, a
missing state, moments of other sizes, a terms file of another base, products or place, and files of another generation than the
manifest's, each refused for that reason, leaving the records, the count and the model's sequences as they were; the base checkpoint's
bytes unchanged. And `rheon-train`'s run folder: a version current all at once; one writer at a time; a run of another base refused; a
second owner's failure, and a writer gone before the manifest's rename, leaving the version before, the next open removing the rest;
after the rename, kept; a manifest renamed whose folder then fails to sync is current and nothing is removed; a first save that
stopped, then a retry, with folders not the run's kept; a staging folder a dead writer left, removed by the next save; a file with a
data byte changed, of another size or missing, and a manifest of another format, unreadable, missing, or naming a folder or file not
its own, refused; a retry on the same handle removing the failed save's folders; a receipt of an earlier attempt, also across opening
the run again, refused; a commit whose manifest can be neither replaced nor read stopping the handle until reopened; an owner's file
of a name that isn't plain, is the run's own, or is one already written, refused, also by case on a volume that ignores it.

**Step 4, piece 5: stacked `A`s, measured.** Its first users are the made-up Llama's attention (queries, keys and values) and gated
feed (gate and up), with `LowRank` terms on the CPU; Metal's and CUDA's kernels, and their launches and time, are step 10's, and
Metal's fused feed override stays as it is until then.

- **Two halves of a low-rank product.** `LowRankStacked: LowRankProduct` (`layers-base`, new): `low_rank_down`, `h = x · Aᵀ`, `f32`
  `[rows, rank]`, for several `A`s in one pass over `x`, each term's `h` in a buffer of its own; and `low_rank_up`, `t = (h · Bᵀ) ·
  scale`. Each sum runs over its terms in order in `f32`, so `low_rank_up` of `low_rank_down`'s `h` is `low_rank`'s bytes, each row's
  its own, however many `A`s a call stacks; with `B` zero it adds zero for finite `h` and scale, NaN payloads outside the bitwise
  promise, as `LowRank`'s contract says. The CPU implements it; a backend without it runs each term as today.
- **A group of terms on one input, opt-in.** `StacksTerms<B>: Term<B>` (new): a term kind that promises that, added after its
  product's rounding, its product is the base and then [`add`](#trainable-terms), and that runs a group of such terms on one input
  together (`add_group`), keeping each term's `h` where asked (`Kept`). `Stacked<T>` (new) is a term kind that is `T` in every way
  (record, file, backward, `ExactTerm`) and implements `StacksTerms` where `T` does: `LowRank` on a `LowRankStacked` backend, one
  `low_rank_down` of the group's `A`s, then each term's `low_rank_up` and `add_term`. A model chooses it as its term type (`Decoder<…,
  Stacked<LowRank>>`), as it would any capability. A part reaches it through `Term::group` (provided): given the slots of its group
  that are added after the rounding, unbiased and not reading their base output, and a closure that encodes their base products as
  today, it either declines, encoding nothing (the default, so every other term kind runs exactly as today), or encodes the bases
  through the closure and then the group's terms; `Stacked<T>` overrides it where `T: StacksTerms<B>`. A part that is declined, and
  every other slot (a term added inside its rounding, a biased product's), runs its own product call as today. Groups, in each part's
  canonical order: gate and up (`feed_forward_with`'s default), queries, keys and values (`Grouped` and `GatedGrouped` keys, keys and
  values where the layer writes them).
- **Capture under `Kept`.** `Captures<B>` (`rheon-core`, new), one for each `Step::encode_training`, which gives it to both passes
  through `LowerCx` (`cx.captures`): buffers keyed by the forward stage's index in the plan the step runs (its occurrence after every
  pass, not its `origin`, which pass replacements share) and a name the part gives its slot. It is made from the backward plan
  (`Back::forward`, that index, new, set by `ir::backward`) and the trainer's keys (`ParamKey`, each a product's address; the plan's
  uses name a part, not its products), and wants only stages whose backward the plan runs, and in them only slots whose product
  address is a trained key, which the part matches as it names its slots: a pruned frozen prefix keeps nothing, and a frozen term's
  remake makes its `h` again. A part asks it which of its slots are wanted before keeping anything; a plain step carries none. A
  backward takes its stage's captures; what is left at the end of the step is dropped with it; one that finds none makes `h` again, as
  a replay will. Its bytes, `rows × Σ rank × 4` a group, count in the step's room. It records what was put and taken, so a fallback
  shows.
- **Kept `h` in a backward.** `TermRows` gains `kept: Option<&B::Buffer>`, the term's own `h`, taken once and lent to both of its
  readers: `TermBack::again`, which gives the product again from it (base, `low_rank_up`, `add_term`, no `x · Aᵀ`), and
  `LowRankBack::low_rank_back`, whose `dB` fold reads it in place of a new `h`. A biased product's remake (`again_slot` through its
  slot) doesn't group or keep. `dA` still reads `x`, each product's `dx` is made whole (base share, then term share) before it adds
  into the part's sum, in the canonical order, as today, so every gradient's bytes are the same as without them.
- **Checks,** on the CPU: `low_rank_down` then `low_rank_up` bitwise `low_rank`, for one `A` and for two and three stacked of unequal
  ranks, at several widths; each part's forward with `Stacked<LowRank>` bitwise with `LowRank`, terms at their identity bitwise the
  base part, also with keys and values not written, a term overriding its rounded product and a group mixing terms added after and
  inside the rounding each running as today; a part's backward with kept `h` bitwise one making it again: raw `dA`, `dB` and `dx`,
  unequal ranks, `dx` added onto a nonzero destination where shares cancel; the Llama's update with `Stacked<LowRank>` under `Kept`
  bitwise with `LowRank`, every record, moment and the loss; `Captures` keyed by occurrence, two stages of one origin and one name
  apart, put twice refused, a frozen prefix pruned from the backward keeping zero bytes, and a layer training only its queries' term
  keeping only that `h`. **Measured,** on the CPU, of a made-up Llama large enough to time (sizes given with the numbers), three arms:
  separate terms, stacked with nothing kept, and stacked with `h` kept and taken; each update's time over alternating repeated runs,
  with their spread; in an untimed run of each arm, `Captures`' puts and takes and the CPU's low-rank down products counted by where
  they ran (forward, by group width; remake; backward), so a fallback, or an `h` taken and made again anyway, shows; and each arm's
  peak CPU heap above a warmed baseline, by a counting allocator in a measurement of its own.

**Step 4, piece 5 built:** as its design above says, but for counting the kept bytes in the step's room: a training step has no room
of its own yet, so they are measured below instead. `rheon-layers-base`: `LowRankStacked`, `Term::group` with `GroupTerm`,
`StacksTerms` with `LowRank`'s, `Stacked<T>`, `Keep`, `encode_group` and `Member`, `TermRows::kept` and `TermBack::again` from it,
`LowRankOuts::h`; the CPU's `low_rank_down` and `low_rank_up`, its low-rank operations counted on the encoding thread
(`low_rank_counts`), and its feed keeping what its terms keep (`feed_forward_kept`, by default `feed_forward_with`, so Metal's grouping stays); `rheon-layers-ffn`:
`swiglu_with` and `FeedForward::feed_forward_kept`, and `swiglu_back_with` reading kept `h`; `rheon-mixers`: `Grouped`'s queries, keys
and values as a group, `KeysCx`'s `keep` and `kept`, `MixerLayer` and `LayerBack` carrying them; `rheon-core`: `Captures`,
`LowerCx::at` and `captures`, `Back::forward`, and `Step::encode_training` with them; `rheon-decoder`: a part's keep from its stage's
captures and its backward's from them; `rheon-train`: `Trainer::captured` and `keeping`. Checks, on the CPU: `low_rank_down` then
`low_rank_up` bitwise `low_rank`, for one `A` and two and three of ranks 1, 3 and 2, at three widths, in `f32` and `bf16`; the gated
feed with `Stacked<LowRank>` bitwise with `LowRank`, its terms at their identity bitwise the plain feed, and a gate or an up added inside
its rounding running alone while the other is stacked; its backward from kept `h`, `dA`, `dB` and `dx` added onto a destination that
isn't zero, bitwise the one making them again, with no `x · Aᵀ` of the gate or up made again; attention with `Stacked<LowRank>` bitwise
with `LowRank`, its queries, keys and values stacked, also a gated one, a writer under a window, and a reader that makes no keys or
values; the `plain_f32` Llama's two updates with `Stacked<LowRank>`, keeping and not, every loss, record and moment bitwise with
`LowRank`'s, sixty `h` kept and taken, and the CPU's low-rank operations counted to the one; its last layer's queries alone trained,
one `h` a sequence kept, none below; `Captures` by place and key, two stages of one origin apart, refused where no backward reads or twice, taken once; a
term kind that declines its group running each product through its own call, in the members' order; a feed whose keeping is refused
leaving its keep and its batch as they were; an attention whose output fails after its keys' group ran keeping nothing,
and its retry with the same keep keeping all, a part's keeping staged until all of it is encoded; an attention and a scaled
feed whose keeping is refused, a name kept already, writing nothing of their output and keeping what was kept; and, on Metal, a feed asked to keep running Metal's grouping, keeping nothing.

**Measured,** on the CPU of an Apple silicon host, in release: one update of two sequences of 256 rows each, of a made-up Llama of 4
layers, 256 values a row, 768 between, 8 query heads and 2 of keys and values, 512 tokens, with a `LowRank` term of rank 16 on each of
its 29 products, all trained, Adam. Time (`stacked_measure`): nine rounds after one untimed update of each arm, each round every arm
once, the first a round after the last's; heap (`stacked_heap`, a counting allocator, which the timing doesn't run under): one update
after a warming one; the low-rank operations, as the CPU counts them on the encoding thread, of the untimed update:

| Arm | Median update | Fastest | Slowest | Peak heap above a warmed baseline | `x · Aᵀ` made whole, stacked calls (of `A`s), from `h`, in a backward | `h` kept and taken |
| ---- | ---- | ---- | ---- | ---- | ---- | ---- |
| Terms one by one (`LowRank`) | 1393.8 ms | 1388.4 ms | 1397.3 ms | 92.92 MiB | 100, 0 (0), 0, 58 | 0 |
| `Stacked<LowRank>`, nothing kept | 1394.7 ms | 1386.5 ms | 1396.9 ms | 93.24 MiB | 60, 16 (40), 40, 58 | 0 |
| `Stacked<LowRank>`, `h` kept | 1367.5 ms | 1360.6 ms | 1370.9 ms | 92.92 MiB | 20, 16 (40), 80, 18 | 40 |

The loss is the same in every arm. On the CPU, stacking alone changes nothing measurable, its one product for a group's `A`s being
the same work in one pass; keeping `h` makes an update 1.9% faster (the median, the arms' ranges apart) at the same peak, as each kept
`h` stands for two `x · Aᵀ` (the remake's and the backward's). Both stay: neither changes an answer, and stacking's launches are a GPU's,
step 10's.

## Not in this plan

Each kept possible, and tried, as [what stays open](#what-stays-open) says: data parallelism; pipelines over hosts; gradients
independent of the chunk length; terms on tables read on the host; hooks that train (IA³); a student with fewer layers, taught from its
own layers; quantized base weights that train.

## The maintainer decides

What to train first, which text may be used, and how long the machines may be busy.
