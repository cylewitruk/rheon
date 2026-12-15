# Families depend up

The builder is how an engine is put together, and it knows no model family. A family is a crate that depends on the engine and
implements the builder's contracts; a user adds that crate beside `rheon` and builds with it. This plan turns that dependency, and
with it gives the engine tests of its own. It builds no capability and changes no output byte. Built: the made-up family and the
builder's tests over it; GLM-5's, Llama's and Qwen4's wiring in their crates; the engine's suites, the families' device tests and
core's stand-in backend ([crates](../design/crates.md#tests)). Left: DeepSeek-V4.1, and backends listed once.

## Decided

By the maintainer, on 2026-12-13:

- **Implementations depend up.** A model family depends on the engine, never the engine on a family, tests included. A family could
  live in a repository of its own.
- **The builder is not behind a feature,** and depends on nothing of any family. It exposes the types and traits that a family's
  own types plug into; it stays a typestate builder.
- **No feature turns a family on.** A user adds the family's crate, and its types are what the builder takes.
- **A feature of `rheon` is named for the crate it brings:** `backend-cpu`, `backend-metal`, `backend-cuda`.
- **Text is not behind a feature,** in `rheon` or in a family's crate.
- **A family is one crate,** its wiring a module beside its model, and the crates keep their names. A backend's own wiring stays in
  `rheon` in this plan.
- **Every backend is designed for as one that works,** CUDA's too, though its kernels have run on no device: the builder, an
  adapter and the program are written once for any backend, and offering a family on another backend changes none of them.
- **The matrix stays.** Every family is still run against the engine, from the family's side; and the engine builds and tests with
  every family crate removed, and with them the workspace's members that choose among families (the program, an example).

## What is left

DeepSeek-V4.1's wiring moves into `rheon-arch-deepseek4` as the other families' did: its loader generic over the backend, its preset
with it, `rheon`'s tests of it (`crates/rheon/tests/deepseek4.rs`, `deepseek4_cut.rs`) into the family, the family into the
program's list, and `rheon` without its `deepseek4` feature and dependency. The design documents ([composition](../design/composition.md),
[crates](../design/crates.md), [ready-made parts](../design/ready-made.md)) and the port-model skill change with it, where they say
the facade still holds it. It waits for [plan 37](37-deepseek-v41.md)'s chat format and serving, which edit the file this moves and add
the family to the program before it migrates.

**Backends listed once,** each with the models offered on it, is not built: the program has one list of models for every backend it
offers, CPU and Metal, which both have every listed model's ops. When a backend that lacks some (CUDA, for Qwen4) is offered in
`rheon run`, the program names each backend once, with how it is opened, the link its ranks connect by, and the models offered there;
a model listed on a backend whose ops don't meet its bounds doesn't compile, naming the op.

## What was weighed

| Question | Decided | The other way, and its cost |
| ---- | ---- | ---- |
| One crate a family, or two (model, and wiring) | One. `examples/foreign-expert` and `bench`'s candidates then build the engine with a family. The crate's rule becomes "no backend", where it was "no backend and no concrete format" | Two keeps the model's crate free of stores, settings and formats, for a user who composes without the builder, at four more crates |
| `chat` | No feature anywhere | Keeping them keeps `regex` and the templates out of a build that only takes ids. The tokenizers are needed regardless: DeepSeek-V4.1 reads one to take ids |
| A backend's wiring (`Prepare` for each backend, the Thunderbolt link) | Stays in `rheon`, behind the backend's feature and the link's. It is the last place `rheon` names an implementation | Moving it means `Prepare` and a host's settings living where a backend can depend on them |
| The family crates' names | Unchanged: `arch` says what a crate is | `rheon-glm5` and so on |

## Not in this plan

- **New capabilities,** and anything that could change an answer.
- **GLM-5 on the decoder,** `Topology` and a host's settings apart from a family's, and where training lives: each is still its own
  design ([#135](https://github.com/cylewitruk/rheon/issues/135)).
- **Moving a family out of this repository.** This plan makes it a move of a crate; it moves none.
