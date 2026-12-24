# foreign-expert

A crate outside rheon's workspace that brings an expert, a way to pick, a way to run experts and a provider of them that rheon doesn't
have, and runs them in models rheon does have, GLM-5, Qwen4 and its made-up one, with nothing of rheon changed. It shows that a part
can come from a user's own crate: the contracts are public, a model's spec takes an expert and a route of one's own, a family's model
takes a runner alike its own, and a builder takes a provider of experts.

## Where it fits

It depends on `rheon`, `rheon-arch-glm5`, `rheon-core`, `rheon-decoder` and `rheon-layers` by path, and its tests on
`rheon-arch-qwen4`; it uses only what they export.

| Type | Is | Plugs in through |
| ---- | ---- | ---- |
| `Squared` | An expert, `down · relu(up · x + offset)²`: no gate, and a vector of its own | `rheon_core::Expert` and `rheon_layers::moe::Formula`, run by the shared `ByParts` |
| `SquaredSpec` | Its description: its width inside, its matrices' names, and the weights up and down use | `rheon_decoder::spec::{Describe, Named, DescribesExpert}` |
| `ByWord` | Picks by the token: a token's experts are those after its number; how much each counts still comes from the scores | The decoder's route by a table of tokens, `Parted<Sigmoid, Table, OfScores>`, described with the table (`route`) |
| `Words` | GLM-5 with both, run by parts: `Glm5Choices<ByWord, OnHost, Squared, ByParts>` | GLM-5's spec with pieces of its own (`spec`, of `rheon_arch_glm5::spec::spec_of`) |
| `Counted` | Runs experts as another way does (`Listed` by default), counting the blocks it runs | `rheon_layers::moe::MakeRouted` and `RunsRouted`, taken by a family's model as one of its choices: GLM-5's (`Glm5<Glm5Choices<Fused, Counted>>`) and Qwen4's (`Qwen4Moe<Qwen4Choices<Route, Counted>>`) |
| `Halves` | Provides a model's SwiGLU experts, each shared by the model's own device and another: half its inner width on each, and the two results added | `rheon::builder::ExpertProvider`, and `rheon_parallel_expert::Provides` at work, chosen with `provided_by` |

[Model families](../../docs/design/families.md) and [Composition](../../docs/design/composition.md) own how parts and families
compose.

## How it is used

As `tests/common/mod.rs` builds GLM-5 of these pieces, its experts read on demand:

```rust,ignore
use foreign_expert::{Squared, Words, spec};
use rheon_decoder::spec::{Built, build_with};

type Mine = Set<Squared, Dense, ByParts>;
type Model = Built<Words, Backend, Dense, OnDemand<Backend, SourceReader<Mine, TensorFile>>>;

let resolved = spec(&config)?.resolve()?;
let experts = resolved.experts()?;
let layers = experts.iter().map(|(names, params)| (names, *params));
let catalog = Arc::new(ExpertCatalog::held(&Dense, &weights, layers)?);
let reader = SourceReader::new(Arc::clone(&catalog), weights.clone());
let store = OnDemand::new(Arc::new(Backend::new()), SLOTS, reader)?;
let model: Model = build_with(resolved, Arc::new(Backend::new()), &Dense, &weights, (catalog, store))?;
```

Or through the builder, `Engine::composed(spec(&config)?)` over its tensors; and GLM-5's own model with `Counted` as its runner,
`Engine::for_model::<Glm5<Glm5Choices<Fused, Counted>>>()`.

```text
cd examples/foreign-expert && cargo nextest run
```

## State

Tested on the CPU, in CI (the `examples` job, on Linux: format, clippy and tests), on made-up weights:

- A layer of these experts, every second one stored in `bf16` and the others in `f32`, gives what its definition gives within
  10⁻⁵; split between two emulated hosts, each with its own store running half the picks, it gives the whole layer's bytes.
- A whole made-up GLM-5 of these pieces runs: its picks are the token's, the same read whole and word by word with the same scores,
  and two sequences in one step pick by the tokens their routers are told. Through the builder (`Engine::composed`) it gives the bytes
  of the one built in code, and it gives those of the same model of the pieces that GLM-5's hand loader took (`tests/hand.rs`).
- Made-up Qwen4 and GLM-5 through the builder, their experts run by `Counted` (`tests/choices.rs` and `tests/counted_glm5.rs`, apart
  as both read the process's count of blocks): Qwen4 gives the tokens and log probabilities of the same choices made by hand of its
  spec, of the preset's runner and of `OnHost`; GLM-5 those of its own choices; and `Counted` runs their blocks.
- The made-up routed model through the builder, its experts shared by `Halves` between two CPU backends (`tests/halves.rs`), all of them,
  every second one or one layer's, gives one backend's tokens, logits and log probabilities. Its weights are such that the two halves' sum rounds
  nothing: with others, sharing an expert's products changes how its sums round.

Its logits aren't held against a reference: nothing defines this model but its parts. Nothing is measured, and it has run on no
GPU.

## To know

- It isn't a workspace member and has its own `Cargo.lock`: the workspace's build and tests don't compile it.
- `ByWord` needs the step's tokens (`Table` picks by them), so the plan gives its router the token ids.
