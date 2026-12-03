# Experts as parts

**Done,** on the CPU: steps 1 to 4 below. What is [later](#later-each-on-its-own) is open.

The first piece of [Composable models](15-composable-models.md): how experts are picked, what an expert is, and how each is stored become choices. CPU first. Metal keeps what it does, through the new contracts.

**Done when** GLM-5's bytes are unchanged, and a crate outside the workspace brings its own expert and its own way to pick, with mixed storage, split over emulated hosts.

## What is fixed today

| Today | Where | Who can't be expressed |
| ---- | ---- | ---- |
| Scores are sigmoids, picks the best few, weights the scores | `RouterParams`, `MoeRouter` | gpt-oss, Mixtral, Qwen3 |
| A router sees activations only | `Block::Router` | DeepSeek-V4's table |
| An expert is gate, up and down | `swiglu_record`, `MoeExperts` takes `SwigluParams` | gpt-oss (biases), others |
| A combine takes `SwigluParams`, for two numbers | `MoeCombine` | |
| A pass has its own copy of the experts' settings | `expert_parallel.rs` | A replaced expert could differ between hosts |
| A layer has one layout | `ExpertCatalog` | Mixed storage |

## An expert

```rust
// rheon-core: what an expert is. No kernels.
pub trait Expert: 'static {
    type Params: Clone + Debug + PartialEq + Send + Sync;
    /// Its matrices, in the order of its record. A vector has one column.
    fn shapes(params: &Self::Params) -> Vec<[usize; 2]>;
    /// Type and width of the rows it reads and makes.
    fn activations(params: &Self::Params) -> Activations;
}

/// Everything that goes with experts wherever they go.
pub trait Experts: 'static {
    type Kind: Expert;
    type Quant: QuantFormat;
    /// How they are run.
    type By;
}
```

- `Set<Kind, Quant, By>` is the ready-made `Experts`.
- **The catalog holds the kind's `Params` per layer.** A pass gets them with the catalog, so there is one copy, and the type can't be lost: `Pass::Lower<'a, X>`, and `Takes<X>`. `Lower<'a, X>` exists for every `X`. What it needs to *run* them is a bound on its `Lower` impl, so registering checks it.

**Who runs it.** `RunsExperts<B, X>` is implemented by the *way*:

| Way | Needs | Used by |
| ---- | ---- | ---- |
| `Own` | `B: MoeExperts<X::Kind, X::Quant>` | `Swiglu` on both backends, as today |
| `ByParts` | `X::Kind: Formula`, `B: ExpertSteps<X::Quant>` | Any other expert, on any backend with the steps |
| Somebody's own type | Whatever it needs | |

`Formula` writes an expert once, as steps: products with a matrix of the record, a vector added, elementwise functions, products and sums. Each is computed in `f32` and rounded once. A setting that scales or offsets isn't rounded first, as in the families' public code. A limit is. Steps are concrete commands, so the CPU's commands stay a closed enum, and nothing queued borrows a formula. They wait for loads and keep leases, so a formula can't read an expert too early. `Batch::atomically` takes back what a formula recorded, if it fails.
`MoeExperts<Kind, Quant>` has the kind first, so that `impl<Q> MoeExperts<MyKind, Q> for metal::Backend` is allowed in a third crate.

**Where its weights are.** A preset's binding gives the kind's `Params` and, for each expert, the names of its matrices. A checkpoint that packs them otherwise (interleaved, or vectors) is read through a `TensorSource` that unpacks: the binding names the *logical* matrices, which adapters will use as targets, too.

## Picking

`Routes<B>` is a way to route: what it records, and how its result is read on the host.

| Way | What |
| ---- | ---- |
| `Fused` | Today's kernel and its bytes. GLM-5's default, and the only one that reads no scores back |
| `Parted<S, P, W>` | Logits on the device; score, pick and weigh on the host, in plain Rust, when the route is read there. It uses today's wait. At 2,048 rows and 288 experts it reads 2.25 MiB, so it isn't for speed |

| Choice | Says | Built now |
| ---- | ---- | ---- |
| `Score` | The function of the logits, and where it rounds. A bias *on the logits* is added before they are rounded | `Sigmoid`, `SqrtSoftplus`, `Softmax`, `Raw` |
| `Pick` | Which experts, from scores plus a *ranking* bias, or the token | `Best`, `Table` |
| `Weigh` | Weights from the scores of the picks: normalized with an epsilon, scaled, or a softmax of them; the type they are rounded to | `OfScores`, `SoftmaxOfPicks` |
| `Eligible` | Which experts may be picked. Apart from scores, so weights don't change. A table's pick that isn't eligible is dropped | `All`, a mask |

- **Ties:** `Best` takes the higher score, then the lower *original* id. `Table` keeps the table's order.
- `Block::Router { layer, tokens }` has signature `[Activation]` or `[Activation, Tokens]`. Tokens are aligned with rows, and come from the stage, so a rewrite may give others. A way to route gets them on the device and on the host.

## Mixed storage

| | Change |
| ---- | ---- |
| **Catalog** | Each expert has a layout, kept once per distinct one. `add` no longer compares with expert 0. Shapes still have to be the kind's |
| **Requests** | An expert's layout is found by its lease's key, as two layouts can have the same size |
| **CPU** | Loads each expert by its own layout |
| **Metal** | Each expert's matrices are views by its own layout. Its products are separate launches already. Shapes are checked for every layout of the layer. What a product can't do is checked for the experts of the call |

Slots keep today's one size, the largest. `WeightArithmetic` is chosen once for the whole logical step, before anything regroups it.

## Combine

`MoeCombine` takes `Activations` instead of `SwigluParams`. Its rule stays today's: each product and each sum rounded to the rows' type. The branch has its own row description, so a rule that adds up in another type, as Nemotron-H's does, can come later.

## Passes

The test's pass takes the model's `Experts`: kind, formats, way and settings, for local and served experts alike. Its own copies are gone. Unweighted outputs keep their original `PickId`, for hooks.

## GLM-5

`Glm5<B, P, S>` with `P: Parts`: its `Experts` and its `Route`. `Preset<Q>` is today's. One `Architecture` impl, bounded by the parts' bindings, so built-in and foreign parts can't overlap. `ExactOn` is claimed where the experts' way (`ExactExperts`) and the route (`ExactRoutes`, or `ExactPart` for each of its parts) claim it. Replay's choices of weights are made for the model's own three products. `GlmExperts::arithmetic` says which matrices of the record they are for.

## Order and tests

| | What | Shown by |
| ---- | ---- | ---- |
| 1 | `Experts`, catalog with settings and layouts per expert, `Own`, GLM-5's parts | All of today's tests, with unchanged bytes. Two layouts in one layer, against each alone. The pass without its copies |
| 2 | `Formula`, `ExpertSteps`, `ByParts` on the CPU | `Swiglu` by parts equals `Own`, byte for byte |
| 3 | `Routes`, `Parted` | By parts equals `Fused` on the CPU, byte for byte. DeepSeek-V4's two routers and gpt-oss's against their public code |
| 4 | A crate outside the workspace (`examples/foreign-expert`), in CI | Its own expert, a table and two layouts, in a whole model, and split by hand over two stores, against a plain calculation of its own. An expert from a test runs through the plan rewrite, where each rank's store has only its own experts |

Planted mistakes, CPU only: another expert's layout, a swapped vector, a bias on the wrong side of the ranking, an eligible expert dropped, a tie broken the other way, the preset's kind on the other host.

## Later, each on its own

| What | What is known |
| ---- | ---- |
| **Versions of one expert** | `RecordKey { expert: ExpertKey, version }`. Routes, masks, ties and ownership use the expert's original id. A pick is decided once, with the owner's view of what is loaded, which is advisory. The decision goes through grouping, replies, retries and replay |
| **Slots by size** | Taking the smallest that fits can strand a request: a small expert may sit in the only large slot. Assign before pinning, or finish small ones in a wave of their own. Fit is checked per owner, for the records that its policy can need |
| Sums of formats, shapes that differ in a layer, projections around a branch, other accumulators, composed kernels, hooks | [Composable models](15-composable-models.md) |
