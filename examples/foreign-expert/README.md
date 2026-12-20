# foreign-expert

A crate outside rheon's workspace that brings an expert, a way to pick and a way to run experts that rheon doesn't have, and runs
them in models rheon does have, GLM-5 and Qwen4, with nothing of rheon changed. It shows that a part can come from a user's own crate: the contracts are public,
and a model's family takes parts by type.

## Where it fits

It depends on `rheon-arch-glm5`, `rheon-core` and `rheon-layers` by path, and its tests on `rheon` and `rheon-arch-qwen4`; it uses
only what they export.

| Type | Is | Plugs in through |
| ---- | ---- | ---- |
| `Squared` | An expert, `down · relu(up · x + offset)²`: no gate, and a vector of its own | `rheon_core::Expert` and `rheon_layers::moe::Formula`, run by the shared `ByParts` |
| `Mine` | Experts of that kind, unquantized | `rheon_core::Experts`, and GLM-5's `GlmExperts` (sizes, tensor names, where weights are rounded) |
| `ByWord` | Picks by the token: a token's experts are those after its number; how much each counts still comes from the scores | `rheon_layers::moe::Routes` over `Parted` pieces, and GLM-5's `GlmRoute` |
| `MyParts` | The model with both | GLM-5's `Parts` |
| `Counted` | Runs experts as another way does (`Listed` by default), counting the blocks it runs | `rheon_layers::moe::MakeRouted` and `RunsRouted`, taken by Qwen4's model as one of its choices (`Qwen4Moe<Qwen4Choices<Route, Counted>>`) |

[Model families](../../docs/design/families.md) and [Composition](../../docs/design/composition.md) own how parts and families
compose.

## How it is used

As `tests/runs.rs` makes a GLM-5 of these parts, its experts read on demand:

```rust,ignore
use foreign_expert::{Mine, MyParts};
use rheon_arch_glm5::{Checkpoint, Coverage, Glm5};

type Store = OnDemand<Backend, SourceReader<Mine, Weights>>;
type Model = Glm5<Backend, MyParts, Store>;

let catalog: Arc<ExpertCatalog<Mine>> =
    Arc::new(rheon_arch_glm5::catalog(&config, &Dense, &weights)?);
let reader = SourceReader::new(Arc::clone(&catalog), weights.clone());
let store = OnDemand::new(Arc::new(Backend::new()), SLOTS, reader)?;
let backend = Arc::new(Backend::new());
let checkpoint = Checkpoint { format: &Dense, tensors: &weights, coverage: &Coverage::default() };
let model: Model = rheon_arch_glm5::load(backend, config, checkpoint, (catalog, store))?;
```

```text
cd examples/foreign-expert && cargo nextest run
```

## State

Tested on the CPU, in CI (the `outside` job, on macOS: format, clippy and tests), on made-up weights:

- A layer of these experts, every second one stored in `bf16` and the others in `f32`, gives what its definition gives within
  10⁻⁵; split between two emulated hosts, each with its own store running half the picks, it gives the whole layer's bytes.
- A whole made-up GLM-5 of these parts runs: its picks are the token's, the same read whole and word by word with the same scores,
  and two sequences in one step pick by the tokens their routers are told.
- A made-up Qwen4 through the builder, its experts run by `Counted` (`tests/choices.rs`), gives the tokens and log probabilities of
  the same choices made by hand of its spec, of the preset's runner and of `OnHost`, and `Counted` runs its blocks.

Its logits aren't held against a reference: nothing defines this model but its parts. Nothing is measured, and it has run on no
GPU.

## To know

- It isn't a workspace member and has its own `Cargo.lock`: the workspace's build and tests don't compile it.
- `ByWord` needs the step's tokens (`Routes::TOKENS`), so the plan gives its router the token ids.
