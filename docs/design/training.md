# Pruning and training

rheon trains LoRA terms on made-up dense and routed decoders on CPU, Metal, CUDA and Vulkan. See [device coverage](../status.md#gpu-correctness).
Routed training walks through frozen resident experts and routers, with experts on one rank or split among peers. Owners
can also train projection terms on their resident experts. Training the base expert and router weights, recurrent layers and other residuals,
gradients of recurrent states between chunks, replayed or spilled values, pruned models and direct training are planned:
[backwards](https://github.com/cylewitruk/rheon/issues/322), [experts](https://github.com/cylewitruk/rheon/issues/324).

| | Built | Where |
| ---- | ---- | ---- |
| [Backward plans](#backward-plans) | Derived from forward ones, for the blocks of GLM-5, Qwen4, Qwen3.5 and Llama, not yet DeepSeek-V4.1's; expert parallelism declares its blocks' | `rheon_core::ir` |
| [Terms](#terms) on products | LoRA on CPU, Metal, CUDA and Vulkan | `rheon_layers::base` |
| [Backward families](#backward-families) | Dense and resident routed LoRA on CPU, Metal, CUDA and Vulkan | `rheon_layers`, `rheon-mixers`, `rheon-decoder` |
| [The trainer](#the-trainer), and [saved runs](#saved-runs) | Cross-entropy and Adam, one sequence at a time, whole or in chunks, one manifest for the trainer and its owners | `rheon-train` |

See the [gradient comparisons](../benchmarks/training/README.md) and [Metal LoRA update timings](../benchmarks/training/metal-lora-step.md).

## What is right

Training promises accurate gradients and updates, beside [accurate forward passes](numbers.md#promises). The rest is tested, not promised, for
what is [built](#pruning-and-training):

| | For gradients and updates |
| ---- | ---- |
| **Promised: right** | Within limits set per family, against the authors' public code differentiated by its own framework on tiny made-up models (`f32`, per stage and whole), and against numerical gradients on the CPU in `f32` |
| **Tested: repeatable** | Every byte, for the same data, settings, chunk length, version and hardware. A run that goes on from a save is compared byte for byte with one that never stopped |
| **Tested: moved work** | Every byte, for a fixed chunk length and the same kernels, whatever the values backward reads are kept, recomputed or spilled; whatever stores hold weights and parameters (resident, on demand, read from disk) and whatever they keep; in either order of work (by sequence or by layer); and for any number of ranks and any placement. Spilling, and one order of work against the other, wait until they are built |
| **Tested: forward unchanged** | An engine that trains, with no trainable terms or with each at its identity (LoRA's `B` zero), gives the plain engine's bytes. For a term that reads the base output, and for a zero bias given to a product that had none, only where a test shows it, per layout and profile ([terms](#terms); biases in [trainable base weights](https://github.com/cylewitruk/rheon/issues/336)) |

Another chunk length sums a parameter's gradient in another grouping, and so gives other last digits.

Three rules are exact, as training is wrong without them:

- **A backward pass uses the numbers of its own forward pass.** It keeps them, or computes them again to the same bytes.
- **A term at its identity adds exactly nothing** ([terms](#terms)).
- **A save holds everything that a run needs to go on,** and gives it back unchanged.

*Native* and *Replay* are tested apart, per backend. A forward `Exact` claim says nothing of a backward's sums, which claim their
own.

## Pruned models

Not built.

- **Layers may have different numbers of experts.** A mask hides experts; a pruned checkpoint leaves them out. GLM-5's loader
  refuses a layer whose expert count isn't the config's (`check_experts` in `rheon-arch-glm5`); that check must give way to a
  count per layer.
- **An expert has an id and an index.** The id is the one it had before pruning; the index is where the checkpoint keeps it.
  Routes, leases, placement and combine order (`CombineOrder::ExpertId`) use ids. The catalog maps ids to indices, and the
  router maps its rows to ids before it chooses, since ties go to the lower id. Without a map, the two are the same.
- **Choosing what to prune** reads scores and output sizes from a calibration run through an observer that changes no output.

## What can be trained

| Mode | What changes |
| ---- | ---- |
| Adapters, one layer at a time | Adapters; each layer learns to match a target alone |
| Adapters, the whole model | Adapters; gradients walk back through all layers |
| Direct | Base weights, in either way |

- **Adapters** stay apart from base weights, in memory and on disk: they are [terms](#terms) on products. Without them, tests
  find the plain engine's outputs bit for bit.
- **Backward passes are optional,** like exact forms: a backend without them still runs the model, with its terms, and an update that
  runs backwards on it doesn't compile (`Trains<B>`); an update from forwards only needs none (`Stats<B>` is its bound; no such update
  is built). Each family has its own backward, written by hand.
- **Trainable parameters live in parameter stores,** leased for reading and for adding gradients, never in the base checkpoint's
  files. An expert's adapter lives with the expert, on the rank that owns it, so no parameter gradient is summed across hosts;
  activation gradients are, on the routing rank, in the order one rank sums them. An update is current only once every owner has
  stepped its records.
- **A layer can run alone.** A plan must cover one layer or a range, not only the whole model from the embedding. A layer run
  alone is given, and owns until it ends, its residual streams, position, starting cache or recurrent state, and the chunk's
  weight choices and, for a replay, its picks. Values kept in `Bindings` aren't enough: they can be replaced and hold no state.
- **Replayed picks aren't constants.** Their weights depend on the router's input, so the gradient of pick `i`'s weight,
  `dot(dY, output_i)`, flows on through the router even when the router isn't trained. The experts' backward makes it, beside each
  pick's input gradient.
- **Expert leases are taken again for the backward pass;** its picks are known, so its reads can be planned. A step can keep
  values and commit nothing to its sequence.
- **Across ranks,** the owning peer gets the rows, their unweighted output gradients and the picks' weights, and returns each
  pick's input gradient and weight gradient ([#326](https://github.com/cylewitruk/rheon/issues/326)).
  The backward uses its own frame and reuses the existing links.

The trainer has model adapters and the frozen resident paths below. Trainable expert parameters, layer-only
updates and replayed activations remain planned.

### Resident routed layers with frozen weights

Training can walk through a resident routed layer to a trainable term in an earlier part. Its expert and router weights are frozen.
Backward support is a separate capability of the expert part, expert kind, route and backend. A model can still use a forward-only
piece for inference. The layer uses the expert catalog's records and the forward plan's arithmetic for each matrix.

- **Keep the route that ran.** A training forward captures the landed route by its producer's plan position, before binding the
  host route in place of its device value. Routes used on device stay there for the forward. When its completed step makes those
  routes readable, decode and capture their packed picks and weights for the backward. The snapshot belongs to that chunk and step,
  with the original pick positions and combine order. It is kept under both activation-keeping policies.
- **Request the same experts again.** When lowering a resident backward block, group the captured picks and obtain the records.
  The batch waits on and retains the leases through completion. The route was kept by the forward, so recording the backward
  needs no host landing. A future store that loads records on demand can request them at a landing.
- **Differentiate at the weighting point.** With output weighting, run the expert backward from `w · dY` and give its weight the
  dot of `dY` with the unweighted output. With activation weighting, send `dY` through the down product first, then give the activation
  its weighted gradient and the weight its dot with the pre-weight activation. A zero-weight pick still gives a weight gradient.
  Repeated picks have separate slots. Gather per-pick input gradients in the route's combine order, then add the gathered rows,
  router input gradient and shared branch in the order of the backward plan. A shared expert in the combine receives `dY`.
- **Differentiate scores with fixed picks.** Each route's backward follows its score and weight rules: the sigmoid and fixed
  epsilon of `Fused`, the selected `Score` and `Weigh` rules of `Parted`, and the device score and weight rules of `Packed`.
  Selection bias only ranks picks. Normalization uses the original pick order, epsilon, scale and forward values at rounding
  points. A softmax over all experts can give an unselected score a gradient. As in the other backwards, casts pass gradients
  through. The router matrix products and the expert and gradient row operations run on the backend that ran the forward.

The [routed training fixture](../../crates/rheon-arch-llama/tests/train/resident_moe.rs) trains an adapter before a routed layer
with a shared expert. It compares whole and segmented, chunked updates under both activation policies, including a failed lease
and retry. Fixed-pick checks differentiate the three route forms numerically. Expert checks cover repeated and zero weights, both
weighting points, and dense and MLX affine records. Device replay is checked with listed dense and paletted affine experts.
The host route keeps only its derivative factors, typically one float per score or none for raw scores.

The single-rank fixture also runs subsets on the CPU and the tested backend, then checks numerical agreement after assembling
reversed replies in route order.

### Distributed backward with frozen experts

The trainer applies a tuple of passes before deriving each chunk's backward. Each pass contributes its forward and
`TrainsPass` lowerers. Expert parallelism keeps the landed route and each owner's picks from that forward, under either
activation-keeping policy. The model's parts, including the router and shared expert, stay on the routing rank. Only it
updates parameters. A routing rank needs the layouts of remote records and loads only the experts it owns.

- **Differentiate each owner's picks.** The existing fragment's `Back(Exchange)` sends the saved rows and their unweighted
  `f32` output cotangents once per used row and peer. It sends every pick with its weight, including repeats and zeros.
  The owning service leases its resident records and runs the same expert backward as `Back(MoeLocal)`. It makes only
  the intermediates of that backward and keeps nothing between requests. A backward never resends a forward exchange.
- **Land after both operands are ready.** If a segment makes the input or seed, the pass lands before the next segment reads them.
  Empty shares send nothing. A segment records its local expert work, then sends peer requests before submitting the batch.
  Its local work runs before the batch waits on the peer replies. The original part cuts still bound the queued work.
- **Keep the model's order.** Each reply gives the requested input and weight cotangents in the share's pick order.
  `Back(Dispatch)` gathers inputs in the route's combine order and restores weights to their original pick positions.
  The shared expert in a fused combine receives the original cotangent in the same fragment. The router then
  differentiates the captured scores with fixed picks.
- **Use the existing links.** A frozen-backward provider and serving mode opt into an expert request/reply frame on
  `Requests` and `Serves`. It reuses the forward's arithmetic and pick encoding and keeps forward frames unchanged.
  The unversioned backward frame and reply carry the chunk step, layer and original block occurrence. Each reply
  must match its link ticket and echoed identity. A contained refusal fails the attempted update without publishing local parameters or moments.
  A retry reads the new forward's captures and uses new request identities. A lost link follows the transport's failure
  contract. If a receiver worker has stopped, the sender claims its submitted ticket by the original deadline before
  reporting worker loss. Peers hold no optimizer state or unfinished gradient sums.
- **Leave expert parameters with their owners.** The fragment preserves parameter uses even when no activation or pick-weight
  gradient is needed. Those uses keep the local and remote backward stages live even without returned cotangents.
  The frozen policy refuses expert parameter uses. The
  [resident term policy](#trainable-terms-on-resident-expert-owners) handles them over versioned frames. A header-only reply
  can acknowledge owner-local work.

For a copied backward, let `P` be the number of picks at a peer, `U` its distinct input rows, `H` the row width, `S` the
activation scalar bytes, and `A` the number of record arithmetic choices. The request is
`24 + align16(12 + A + 10P) + UH(S + 4)` bytes. The reply is `16` bytes plus `4PH` for input cotangents and `4P` for
pick-weight cotangents when requested. These are application-frame bytes. Transport framing and link traffic add their own bytes.

The [distributed trainer fixture](../../crates/rheon-arch-llama/tests/train/resident_moe/distributed.rs) compares two and three
in-process ranks to one, with uneven placement, reversed replies, failure and retry. Same-backend cases assert bitwise agreement
at fixed chunk length. Mixed CPU–Metal, CPU–CUDA and CPU–Vulkan cases compare numerically. A
[loopback TCP test](../../crates/rheon/tests/tcp.rs) exercises framed expert requests with a native owner.
Physical peer-fabric training, cross-device bitwise agreement, paging and training the base expert and router weights remain open.

### Trainable terms on resident expert owners

Each trainable record belongs to the owner of its expert and names a projection on that expert. SwiGLU exposes gate, up
and down slots. They take the existing `Term` and `TermBack` contracts, with LowRank as the first term and `AddAt::Rounded`
as the shared arithmetic. Dense and quantized base records stay resident and are leased as before. Projection adapters use
the native record products, transpose and row operations. CPU commands decode leased matrices on first use and share them
for an expert's work. GPU commands read the record through native views. The term path is opt-in. Expert products without
terms use the existing frozen expert operations.

The pass declares its parameter uses before the architecture budgets the head backward. It marks each trained layer with
`ParamUse::Experts`, including when no model term trains, and uses the existing route, partition and gather for one rank or many. The forward and backward of every share use the same
term version and actual picks, with one slot for every repeated pick. The backward recomputes only the expert intermediates.
It applies pick weighting at the forward's activation or output boundary, and returns only the input and weight cotangents
needed upstream. A zero-weight pick can still give a weight cotangent. Parameter-only work returns a receipt with no
cotangents. The router and shared branch stay on the routing rank.

Owners allocate and sum term gradient partials on their devices in the original per-expert pick order, then fold chunks in
the trainer's backward order. The optimizer steps each owned record once after the attempt's gradients are complete.
Regular Adam gives an unpicked record a zero gradient, so its moments and parameter evolve as for an explicit zero. A
future touched-only optimizer can use the picked-record set. Neither parameter gradients nor optimizer state are reduced
over ranks.

The routing trainer coordinates one resident update attempt. It names the published base version, the next update count and
a fresh attempt in each versioned request. Forward and backward additionally name the same captured chunk and original
block. The owner retains request metadata until its backward consumes it, then keeps the identity until the attempt ends.
Mismatched backward operands for a live forward and failures recording or executing its work invalidate the attempt. Owners advertise their rank, endpoint identity and
projection layout as portable metadata. An empty owner accepts the original stateless expert frames.

- **Prepare.** Each owner, including the routing rank, computes replacements in private storage and acknowledges a
  candidate identified by the attempt. The base remains available. Work from an obsolete or duplicate attempt is refused.
- **Publish.** The routing trainer publishes its records, count and the new selected owner version after every candidate is
  ready. Subsequent requests explicitly select that version. Each owner can retire the prior version after observing that
  selection. A lost prepare reply cannot partially publish a version. On failure the routing rank keeps the old version and
  discards the attempt, and the next attempt can discard an unclaimed candidate before starting. Replaying a failed
  request cannot add gradients twice. A permanently lost owner needs restoration to a common saved version.
- **Checkpoint.** The `Run` manifest is the commit point for a save of the routing rank and all term owners. Owner
  records and optimizer state can be exported from a selected version as ordinary term and state files and staged by owner.
  Save receipts and prepared restores must match the live owner endpoints. Files check the saved rank and stable term layout,
  so a new endpoint can resume the same owner's state. The resident attempt protocol needs no working-file writes.
  Automatic checkpoint transfer, paging and recovery after process loss are separate capabilities.

[Shared fixtures](../../crates/rheon-arch-llama/tests/train/resident_moe/adapters.rs) compare one, two and three ranks,
including expert-only and mixed updates, retained and recomputed intermediates, interrupted prepare and resume on new links.
The [projection fixture](../../crates/rheon-arch-llama/tests/train/resident_moe/adapters_numerical.rs) uses independent numerical
derivatives for all three slots and both weighting points. The [loopback TCP fixture](../../crates/rheon/tests/tcp.rs) checks
version selection, rejected duplicates, owner-only receipts and Adam momentum when a rank receives no picks.

The versioned data header adds 35 bytes to each request and reply. Control frames carry a 21-byte header, with the expected
owner layout appended to begin. The three-rank expert-only fixture sent 20,920 request bytes and received 2,040 reply bytes
over 40 backward frames across a preview, interrupted update and two successful updates. All backward replies were 51 bytes.
These count application frames and exclude transport overhead.

## Backward plans

`ir::backward(&forward, &seeds)` derives the backward plan from the forward one, after every pass has rewritten it. A lowerer orders
nothing.

- **Each stage declares** (`Grads`) which of its inputs have a gradient, and which inputs and outputs its backward reads. A value's
  gradient has a kind of its own: an activation's is `f32` rows, a route's one number a pick, in its pick order; tokens and pick sets
  have none. Gradients don't pass through choices, and a rounding is passed through as if it weren't there.
- **It starts from seeds** (`Seeds`): values whose gradient is given (an objective's, of the statistics) and states whose gradient the
  next chunk gives. So a chunk whose targets are all masked still has a backward when a later chunk reads what it wrote.
- **It goes only as far as a parameter.** A stage has a backward if a gradient reaches it and it lies below a trainable parameter
  (`ParamUse`), also through what an earlier chunk's parameters gave a kept state. The forward values that those backwards read are
  listed for the caller to keep, also values from below the lowest parameter, but for those [made again](#a-step-in-segments). A stage names what it adds to as a set (`ParamUse`): a
  part's own (`Part`), a declaration's (`Declared`), a layer's routed experts', known only once a route lands (`Experts`), the rows of a
  table that the step's tokens name (`Rows`), and the head's (`Ends`).
- **Sums have one order.** A value that several stages read gets a gradient from each, summed by a `Block::GradSum` in the order
  backward visits its readers in the plan before passes: by each stage's place there (`Stage::origin`), latest first, a seed before
  all. A pass gives what it puts in a block's place that block's place, so the order doesn't depend on how experts are placed. Stages
  that add to one parameter or one state's gradient are ordered the same way. A plan whose places a pass broke is refused.
- **A pass declares its blocks' backward** as one `Fragment`: its stages and the edges between them, from the replaced block's output
  gradient to its input gradients. It covers stateless stages in one block's place, runs whole on the gradient of the one covered
  value that later places read, or not at all. Expert parallelism makes one only for a training plan (one that uses parameters, or
  says `StepPlan::for_training`). A block that uses an expert state still needs its own backward design.
- **States.** A backward stage reads a state as the forward's step left it, and never writes it. Its block says which states' gradients
  it adds to or reads (`GradientUse`): a stage that read what the step wrote adds to that gradient, and the stage that wrote it takes the
  sum. A state's gradient types are its `StateBack<B>` (`rheon-states`), which `Rows` and `Either` implement: `Written`, the `f32`
  gradient of what one sequence's step wrote, and `KeptGrad`, of what a sequence in chunks keeps, by the chunk that wrote it.
- **Between chunks,** a state's gradient passes only if it leads to a parameter: `ir::between_chunks` finds those states from all of a
  sequence's chunk plans, and `Seeds::chunk` seeds a chunk's backward with them. A model that trains only its head passes none.
- **What is inside a block stays there:** its backward makes a gate or attention's weights again from its operands.

**Lowering.** A model that makes statistics implements `Stats<B>`, and one whose stages' backwards run, `Trains<B>: Stats<B>`; a pass's
blocks need `TrainsPass<B>`. Each is a capability apart from the forward's, with a compile-fail test. `Decoder` implements `Stats` where the
backend makes the statistics and the terms are exact, and `Trains` where its parts and its terms have backwards too; GLM-5 neither. A backward stage that no lowerer owns is refused before anything is encoded.

## Terms

A **term** is what a logical product takes beside its matrix and its `WeightArithmetic`, with parameters of its own: `y = base + t(x,
base)`. It belongs to the product, not to a weight format, so the base matrix keeps its format, layout and leases.

- **`Term<B>`** (`rheon_layers::base`) says what its record must fit and encodes it. It runs through backend families that its impl
  bounds on, so a term from another crate brings its own. `LowRank` is LoRA: `((x · Aᵀ) · Bᵀ) · scale`, in `f32`, reading only `x`.
  `NoTerm` is none: its record can't be made.
- **Where it is added** (`AddAt`) is part of the product's arithmetic, kept with each record: after the base's rounding, `T(base +
  term)`, which every backend can compose, or inside it, which only a kernel that adds to a product's sums can do (the CPU's;
  Metal, CUDA and Vulkan refuse it).
- **At its identity a term changes no byte:** a term's zero is added as `−0.0`, which leaves every value but a NaN as it is. LoRA's is
  zero with `B` zero, while `x · Aᵀ` and the scale are finite. On Metal a nonzero term that meets a subnormal, or makes one, flushes it.
- **A biased product** adds its bias, then its term. It refuses a term added inside its rounding or one that reads its base output.
- **A layer with terms** runs its products one by one with them, or, in a backend's fused form, its base products grouped as that
  form groups them and the terms after (Metal's feed-forward layer). With no term it is the plain layer.

**In a model.** Each kind of part names a slot for each of its products (`type Terms<R>`), each an optional record, and its calls
take them lent (`Terms<&T::Record>`), so a record held elsewhere fits the same calls. `Decoder` has slots on
attention (its index's products too), feeds (also the one beside routed experts), n-grams, the head, and the layer that guesses with its
join; `Glm5` on its dense layers, shared experts, head and join. Whole kernels (`GatedDelta`, GLM-5's attention), routed experts and routers take none.

- `with_terms` checks every record against its product's shape and gives a model of its own: a sequence of the model without them is
  refused.
- **Terms on a declaration.** Where a model runs a declaration more than once (`Model::declared`), a term attaches to the declaration,
  `declared.D.<slot>`, and every part that runs it reads that one record; or to one part, `parts.N.<slot>`, as on any model. Either is
  chosen per product: one with both is refused. A model without repeated declarations has no `declared` slots. Such terms are installed
  by address (`with_term_records`), which checks each against every part that runs its declaration (a product one of them doesn't run
  is refused) and gives a decoder that reads each part's terms over its declaration's (`Overlaid`): matched by name once, when they're
  installed, and by place in a step's two walks, which allocate nothing for up to eight slots taken and paths of fewer than eight
  segments. A piece walks its slots in one order for a layer and its effects (`SlotVisit`), which a step relies on; one whose walk
  of its declaration's terms and of its own differ is refused when they're installed. `with_terms` gives one that reads a part's own alone (`Own`),
  which asks nothing of a part beyond running. A backward makes a part's forward again with its declaration's terms too, trained or
  frozen.
- **A declaration's term trains as one parameter** (`ParamUse::Declared`, which marks the stages of every part that runs it, beside
  `ParamUse::Part` where the part trains its own). What each part's forward keeps for its backward stays its own, at its stage; each
  part's backward adds to the one gradient in progress, which is lent to them in turn, in backward's order (the latest part first),
  as a matrix's gradient goes on over rows. Then one update, one optimizer's state, and one record in term files and saved runs.
- A model asks for `ExactTerm`: each row's bytes are its own whatever the call's width, as a decoder picks rows and scores in blocks on
  that. `LowRank` and `NoTerm` claim it.

**Term files.** One safetensors file holds a model's terms, each record's tensors under its product's address (`ProductKey`:
`parts.4.keys.queries`, `declared.0.keys.queries`, `ends.head`, `join`), with where it is added, the kind's own metadata, and the model it is for: the base's name
and revision, and the term set's (`Adapted`). Two term sets on one base are two models, and a file that is renamed is the same one. A
file of another kind or base, with a tensor that no slot takes, or a record that lacks a field, is refused.

**A term's backward** is `TermBack<B>`, a capability of its own: from the forward's rows, the base output if the term reads it, and the
gradient of the product's output, it gives each of these only if asked: its parameters' gradients, its share of the input's, and what it
gives the base output's. `product_back_with` makes a product's whole input gradient, the base's and then the term's share, and adds it
once.

**Terms on one input, together.** `Stacked<T>` is term kind `T` whose terms of products that read the same rows (queries, keys and
values; gate and up) run as one product of their `A`s through `LowRankStacked`. The shared tests compare stacked
and single terms on CPU, Metal, CUDA and Vulkan. Stacking takes terms added
after the rounding of unbiased products and gives the bytes they give one by one. A training forward can keep each `x · Aᵀ` for the
backward, which made an update 1.9% faster on the CPU; stacking alone made no difference there
([measured](../benchmarks/training/stacked-terms.md)).

## Backward families

Each forward family that trains has a backward trait beside it, whose rustdoc states its arithmetic and the order of its sums.

- **Gradients are `f32`,** whatever the activations are. Input gradients of `Y = X·Wᵀ` are `dX = dY·W` with the weights the forward used
  for its arithmetic (`LinearBack`: dense and MLX's affine matrices, plain or paletted). A matrix's own, `dW = Σ dYᵀ·X` (`LinearGrad`), is a fold that goes on in row
  order across calls; how it groups rows is a form, a type.
- **A contribution is written or added** (`Contribution`). One that is added is made whole first and added once, with no fused
  multiply-add, so it gives the bytes of a separate sum.
- **A part makes again what is inside it** (a gate, queries, the read) through its forward's own code and terms. It is asked for the
  gradient of its rows, and of the terms that train, each apart, and runs only what those need.
- **Grouped attention reads the saved keys and values.** On a writing step, backward rebuilds each projection only
  when its head norm needs the input or its term reads the base output. The norm declares which inputs it needs.
  The read uses the cache, so it needs no second normalization of keys or values. Their gradients still pass through
  the rotation, head norm and projection in the original order.
- **Attention's weights are never held.** A training read writes each row's and head's largest score and sum, as its backend keeps them;
  the backward makes each weight again from those. The read's output is the plain read's bytes.
  GPU backward computes the query–key and value–output-gradient dots once per visible query, head and key.
  A reusable block of query rows shares these dots across the ordered mean and gradient sums. Value-only
  gradients omit the second dot. Across blocks, key and value sums continue in the backend's accumulator
  precision, rounding and adding to the destination only after the last block. Scratch scales at most linearly
  with the cache length for fixed head dimensions.
  Before splitting a short sequence, the planner counts the partial key and value sums that a split
  would require. If the extra dots and means fit in that space, it keeps all rows together within the
  same scratch bound. When only some heads fit, the planner can instead partition the key heads,
  keeping every query head sharing a key with it. Each partition then owns its entire reduction and
  needs no partial sums. For longer sequences, one group finishes its row blocks before the next
  reuses its scratch. The planner balances the rows and heads within the original workspace.
  Grouping with partial sums targets at least 10% fewer passes to offset the narrower grids.
  Eliminating partial sums can pay even with the same pass count.
  Long reads with narrow heads and no score transforms can assign one query gradient channel
  per thread. The mean and query passes load groups of keys but add each contribution in source
  order. For these reads, the planner targets 512 independent (row, query head) pairs per
  block, within the 64-row limit. It raises the dot budget per plane to at least 512 times the
  smaller of row count and key span, up to the grid limit. This keeps the allowance linear and avoids sizing short
  chunks for a full sequence ([Metal measurements](../benchmarks/training/metal-long-attention.md)).
- **The head's statistics** (`HeadStats`: each row's `[log p, log Σ]` against its target) run over a chunk at once, or in blocks of rows
  that hold one block's scores at a time, where products and terms give each row alone. Both give the same bytes, gradients included.
  `Decoder::with_head` sets the block and a budget, and the path is chosen before the step.

| Backward tested on CPU, Metal, CUDA and Vulkan | No backward yet |
| ---- | ---- |
| Products plain and biased (the bias frozen), both RMS norms, elementwise functions, SwiGLU and the gated feed-forward layer | The scaled feed |
| Resident SwiGLU experts in dense and MLX affine records, with frozen routers | Expert and router parameters, on-demand expert training |
| Rotations; attention over rows (`All`, `Window`), by softmax, with a sink and score steps, plain or gated keys | Attention by an index or over several sources, latent attention, recurrent layers |
| The plain residual; a head (`Table`) and token statistics | Other residuals, n-gram parts, the join of the layer that guesses, embeddings |

Metal, CUDA and Vulkan share [operand checks and dispatch logic](../../crates/rheon-gpu-backward/README.md) for gradient kernels.
Each backend uses its own queue and matrix readers. Gradients and Adam state use `f32`, including for `bf16` activations. Metal and Vulkan save softmax
maxima and sums in `f32`, CUDA in `f64`. Query, key and value gradients each have one writer per tile.

The [shared tests](../../crates/rheon-testing/src/ops/backward.rs) compare with CPU results. A
[chunked Llama update](../../crates/rheon-arch-llama/tests/train/device.rs) checks gradients against the CPU, factors
against the PyTorch fixture and the next update after resume against an uninterrupted run on the same backend.
These backward tests have run on CPU, Metal, CUDA, Intel Arc and [Mesa lavapipe](../../crates/rheon-backend-vulkan/README.md#check-inference-and-training).
The software Vulkan diagnostic permits an unfused multiply and add. It checks subnormal arithmetic
when the driver supports FP32 denormal preservation.
Vulkan reuses the forward BF16 SiLU table and reduces the log of a softmax denominator to a power of two
and a mantissa in `[1, 2)`. The RMS gradient recomputes the inverse with the [forward function](backends.md#vulkan-forward-inference).
Other gradient divisions and square roots and Adam use native device arithmetic.

## The trainer

`rheon-train`'s `Trainer` holds a backend, a queue, a model, the keys that train (`ParamKey`), an `Objective` and an `Optimizer`.

- **Plan passes** supplied through `Trainer::with_passes` rewrite each chunk before the trainer derives its backward plan.
  Each pass supplies its own backward implementation and can require a segment to finish before the host reads its outputs.
  The trainer drops stages whose results are unused and preserves parameter and state updates.
- **An update** takes sequences, each with its targets and a mask. `CrossEntropy` seeds each row that counts with `(−1/N, 0)`, `N` the
  rows that count in the whole update; with none, the update is skipped and changes nothing.
- **Each sequence runs in data order,** by a training plan (`PlanCtx::training`), whose forward scores every row into statistics and
  leaves one layer and enters the next in two stages (not the fused `ResidualStep`, which has no backward), and its backward plan,
  each a step of its own, [in segments](#a-step-in-segments). It is one chunk, or [several](#a-sequence-in-chunks).
- **What the backward reads is kept, or made again.** The forward values that `Backward::saved` lists are kept, and, of terms that run
  together, their `x · Aᵀ` (`Captures`). A part's input is a norm of its streams, so a plain residual keeps the streams alone and makes
  the input again.
- **A record's partials are added in data order,** each to the first, in its own memory. `Adam` then steps each record into new memory, as
  `torch.optim.Adam` does on the CPU, without weight decay.
- **An update is all or nothing.** Records, moments and the count are published together once the step has succeeded, and the model gets
  a new identity; a failure before leaves all of them as they were, and the next update is the one a clean trainer makes.

### A step in segments

A batch holds all the memory it uses from when it is recorded until it has run. So a forward and a backward are each cut where one part's
work ends and the next one's begins (`ir::part_cuts`), and two segments are in memory at once: one that runs, and one that is recorded.
On the CPU, an update of a made-up Llama of 12 layers then peaks at 35 MiB in place of 204
([measured](../benchmarks/training/stacked-terms.md#a-step-in-segments)).

- **A plan may be cut without changing what it computes.** Tests find the same bytes. The forward says where parts begin: at their
  entry (`Block::ResidualEnter`), the model's end at
  its merge. In a backward, a sum or a stage run again goes with the next stage's backward, or with the last if none follows.
- **The segments are one step.** The host takes no part between them (`Cut::Submit`), so each writes only what nobody sees unless the
  step succeeds. The forward's states are frozen in its last segment.
- **A stage that runs again** is a forward stage in the backward plan, right before the first backward that reads what it writes
  (`Grads::again`); what it reads is kept. `ArchAgain` lowers it as the forward did, to the same bytes. Only a part's entry may, and
  only one that uses no state and no trained parameter.
- **A residual's kind says what its backward needs** (`ResidualKind::GRADS`): whether an exit's reads its streams and output, and whether
  an entry runs again. `Plain`'s exit reads neither, and its entry runs again; the other kinds keep everything.

### A sequence in chunks

`Trainer::chunks` sets how many rows a chunk has at most; by default a sequence is one chunk, run the same way. `Trains<B>` asks
`FreezeStep<B>` of the model's states.

- **Forwards run in order,** each a step of its own that publishes its states (`Step::encode_kept`, `Submitted::forwarded`). What its
  backward reads of them is frozen in the same step, before publication can move or trim it: the rows the chunk wrote are copied, and
  those it started from are pinned.
- **Backwards run last chunk first,** each a step over its own forward's frozen states (`Step::encode_back`). One over another
  forward's, or over its sequences in another order, is refused before anything is encoded. The running sequence is dropped before them.
- **The gradient of kept rows** goes from the chunks that read them to the chunk that wrote them. A reader adds only the rows it read. A
  chunk's `Written` begins with what later chunks gave, then its own readers add, then its writer its own read.
- **Each chunk's partial folds on its own:** a sequence's chunks last first, the sequences in data order. So the statistics and the loss
  are one chunk's bytes where a row's forward doesn't depend on its chunk, and the gradients are near.

### Training failures

`ObjectiveError` identifies invalid rows and seed counts. `GradientError` distinguishes an empty sum from
a partial with the wrong count or byte lengths. A partial is checked before adding its first tensor.
A failed optimizer completion keeps its execution cause and impact. The trainer publishes neither
parameters nor moments and leaves the update count unchanged. `LoanError` and `TrainerError` identify
incomplete gradient loans and training plans. `AdamError` describes invalid steps or moments.

## Saved runs

`RunError` identifies failed run operations and keeps file paths and I/O or decoding causes.
`Trainer::save`, `files` and `go_on` return `CheckpointError`. Its `Run` variant covers persistence,
`State` covers trainer metadata and tensor names, and `Component` preserves model, tensor and optimizer
errors, including incompatible saved moments or terms. Inspect the component error's `fault()` for impact.

A `Run` is a folder of one run of one base model, open to one writer. Its `manifest.json` names the current version: a number that each
save moves on, the count of updates, and each owner's folder with every file's length and sha256. A run has no version until its
first save.

- **A save** writes each owner's files into a staging folder, synced, and renames it into place; once every owner has, the manifest is
  replaced. Until that rename the version before is current. If a commit's outcome can't be read back, the run refuses everything
  until it is opened again.
- **What the manifest doesn't name** goes only if it is newer than the manifest's version and proves itself the run's and its owner's:
  when the run is opened, and before each save. Older versions stay; removing them is the caller's.
- **The trainer saves** its terms as a term file, which a serving model reads as any other, and its state: the optimizer's, its
  settings, the count, the keys, and a string of the caller's that says its place in the data.
- **Going on** (`Trainer::go_on`) checks the version whole first, and refuses another base, optimizer, settings, keys or terms, changing
  nothing. Tests compare a run that goes on byte for byte with one that never stopped.

## Model identity

State and caches depend on the model that made them. Today that is checked by `Arc::ptr_eq` on the model's states
(`States::belong_to`), so only within one process, and an `ExpertKey` is a layer and an expert number.

- Each version of a model needs an identity that lasts, covering its architecture, config and choices, weights, expert map,
  mask, adapters and hooks that change answers (in order).
- Saved state of another identity is refused, and expert stores keep identities apart. Copies such as repacked records name
  the identity they were made from, and are rebuilt when it doesn't match.
- Built of this: a model's terms carry a name and revision, its base's and their own (`Adapted`), and an update gives the model a new
  identity within the process. Which parts run which declaration is the base's: a model rewired from a spec is another base revision,
  as the addresses of its terms (`declared.0.…`) may be those of the first.
- A version never changes; a training update makes a new one. A forward pass, its recomputation and its backward pass hold one
  version. A trainer's working file isn't a version: what it changes in place is private to an update until the update publishes it.

## Writing base weights

Not built. Saved terms follow the same rule ([saved runs](#saved-runs)), and the staging folders it needs exist (`Staging` in
`rheon-weights-safetensors`, which contiguous copies use).

- Base weights are read-only unless the user asks for direct training. Direct training saves a new checkpoint, into a
  directory the save creates; it fails if the directory exists, so it can't land on the source.
- Replacing the original is a separate, explicit builder call (`.enable_base_weight_modification()`). No default, config file
  or environment variable turns it on, and only the types it returns have a method that replaces a checkpoint.
- **A checkpoint becomes current all at once.** One manifest names its weight files, config and expert map, by name, size and
  checksum. All files are written under new names and synced, then their directory; the new manifest is then renamed over the old
  one on the same filesystem, and the directory synced again. Until the rename the old version is current, after it the new one.
- **A reader takes one version,** when it opens the manifest. Old files stay until no reader can still be opening them; mapped
  files stay valid, as files are replaced and never edited.
- **An unfinished save is never loadable.** Today's reader (`rheon-weights-safetensors`'s `Checkpoint`) takes every
  `*.safetensors` in a directory without an index, so a new version's files go where that search doesn't look. A first save is
  written into a staging folder beside its destination, synced, and renamed into place, then the parent directory is synced, as
  contiguous copies already are; a reader never looks in a staging folder, so a crash leaves no checkpoint or a whole one.

## Checks

Shown, on the CPU: gradients against numerical ones and the references' autograd in `f32`, and the gated feed's and attention's in
`bf16` within 2e-2 of that autograd (of the larger of a value and one); LoRA with `B` zero leaving outputs unchanged and giving `B` a
nonzero gradient; a run that stops and goes on, also from a save whose manifest was renamed and whose folder then failed to sync; a made-up
Llama's sequences in two and three chunks against one, their statistics bitwise and every term's gradient within 2e-6 of its largest
magnitude, bitwise its chunks' partials folded by hand, and against numerical gradients, also after a first chunk with nothing to learn; a
failure in a later chunk's forward or backward changing nothing; and attention's gradient of kept rows against one chunk's, under
windows, of another layer's rows and after a cache moved. Not shown: one chunk's partial alone against a reference, which needs one that splits a parameter's use by rows. With what they check, these come too:

- Gradients that flow through on-demand experts and routers, against numerical ones.
- A pruned checkpoint, renumbered or not, equals the full one under the same mask, including a tie whose order renumbering
  would change.
- A layer run alone from saved inputs equals its part of the full run, also after its experts were evicted.
- A first save that stops early leaves no checkpoint or a whole one; a replacement that stops early leaves the old or the new
  one, also where the source had no index; a reader that opened the old manifest before a replacement gets the old one.
- Without `.enable_base_weight_modification()`, replacing a checkpoint doesn't compile, and saving to the source under another
  name fails and changes nothing.
