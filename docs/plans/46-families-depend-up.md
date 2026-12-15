# Families depend up

The builder is how an engine is put together, and it knows no model family. A family is a crate that depends on the engine and
implements the builder's contracts; a user adds that crate beside `rheon` and builds with it. Today it is the other way round:
`rheon` depends on each family and holds its wiring behind a feature. This plan turns that dependency, and with it gives the engine
tests of its own. It builds no capability and changes no output byte.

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

## What is so today

At `e378c72`, with the layer crates merged.

| What | Where |
| ---- | ---- |
| The builder, a typestate builder already: `Engine::builder().with_backend(…).with_model::<F, _>(…).with_settings(…).build()`, its steps checked by seven compile-fail examples | `crates/rheon/src/ready/builder.rs`, behind `builder`, on Unix |
| The contracts a family implements. None names a family. `Family`, `Migrate`, `HasTokenizer` and `HasText` know no backend; `LoadDense<B>` and `LoadRouted<B>` are generic over one | `ready/family.rs` and `ready/text.rs` |
| Each family's implementation of them: GLM-5 (466 lines), Qwen4 and its dense form (944), Llama (103), DeepSeek-V4.1 (325). Qwen3.5 has none | `ready/glm5.rs`, `qwen4.rs`, `llama.rs`, `deepseek4.rs`, each behind `builder`, Unix and its family's feature; GLM-5's and Qwen4's also behind `quant-mlx` |
| How a family loads on a backend | Macros that write `LoadDense` or `LoadRouted` out for the CPU's backend and for Metal's, by name, behind each backend's feature |
| A family's preset | Compiled in: three files in `crates/rheon/ready/`, and Llama's and dense Qwen4's inline |
| Which family a folder is | `ready/detect.rs`: an enum of three families' four adapters, each variant behind features. `Family::tagged` and `Family::fits` already say it for one family, and `Ask::of<F>` there already visits one statically |
| How the program builds each family on each backend | `crates/rheon-cli/src/lib.rs`: eight lines, a family a backend, with four arms that dispatch and four sets of bounds. DeepSeek-V4.1 isn't reachable from `rheon run` |
| A backend's own wiring: `Prepare` for the CPU's backend and for Metal's, and the link between hosts | `ready/builder.rs` and `ready/metal.rs`; the link behind `ready-metal` |
| The facade's tests | `crates/rheon/tests/`: 4,586 lines, all but two small files over a family's made-up or real model |
| The engine's tests of a whole model (the scheduler, the expert-parallel pass, links, guesses) | Mostly in `rheon-arch-glm5`'s and `rheon-arch-qwen4`'s tests, some in `rheon-arch-llama`'s, over those families' made-up models. The engine's crates have tests of their own parts |
| Features on `rheon` | 22. Four name a family; two are aliases of a family on Metal |

So a family outside this repository could implement `Family` in its own crate today, and the four inside it can't: `rheon` depends
on them, and they can't depend back.

## The shape

| Crate | Is | Depends on |
| ---- | ---- | ---- |
| `rheon-core`, `rheon-layers` | The contracts: backends, plans and passes, op families | Nothing of rheon above them |
| The engine's pieces | Composed models, stores, the scheduler, the pass, links, settings, sampling, text | The contracts |
| `rheon` | The engine and its builder: the pieces re-exported, the builder, and the contracts a family implements | The pieces. No family |
| A backend, a transport, a format | An implementation of a contract | The crate that owns the contract |
| A family | Its model, and its implementations of the builder's contracts, with its preset | `rheon`, and the formats its checkpoints are in |
| The program, `bench/`, the examples | What chooses among families and backends | `rheon`, and the families and backends they offer |

- **A family's wiring moves into the family's crate,** as a module beside its model, on the targets the builder is on. The builder
  is generic over `F: Family`, as now.
- **A family loads on any backend that has what its model needs.** A family's crate can't name a backend, so the macros that write a
  loader out for the CPU's and Metal's backends become one implementation each, `impl<B> LoadRouted<B> for …`, bounded by the op
  families the model is bounded by already. This is the part that is more than a move.
- **`rheon` loses its dependencies on `rheon-arch-*`,** dev-dependencies too, and the features `glm5`, `llama`, `qwen4`,
  `deepseek4`, `ready-glm5` and `ready-qwen4`. The builder's module is `rheon::builder`, with the contracts in it; `ready` and
  `builder` stop being features, and what they and the family features brought in (`safetensors`, `migrate`, `settings`,
  `experts`, `layers`, `decoder`, `mixers`, `states`) is always there. The builder stays for Unix targets only, by target. What a
  family's wiring uses of the engine's pieces (`rheon-predict`'s `Gate`, the pass's `described`) it reaches through `rheon`.
- **What remains a feature of `rheon`** is what a user picks about a build, each named for its crate: the backends `backend-cpu`,
  `backend-metal` and `backend-cuda`; the formats `quant-mlx` and `quant-fp`, which a family's crate turns on and `rheon` forwards
  to the backends that are there; and the link between Apple hosts over Thunderbolt (`ready-metal` today), `transport-apple-rdma`,
  whose crate takes that name when the work on it lands. `backend-cuda` is new: with it the builder takes CUDA's backend, prepared
  by keeping the freed memory a host's settings name, which that backend already can, and its formats are forwarded like the
  others'. An adapter loads on it as on any backend, when the backend has the ops its model is bounded by; today Qwen4's needs
  some CUDA's lacks, and DeepSeek-V4.1's asks for an arithmetic it refuses, which is the state of its kernels and not of anything
  here. No kernel is written in this plan. `chat` goes: the tokenizers, the templates and `regex` are always
  built, and the families' own `chat` features, Qwen3.5's too, go with it.

## What a family's crate covers

A crate is an architecture, not a version number: the blocks, their order, the names of the weights, the state and the arithmetic.
Three things are told apart.

| | Is | Today |
| ---- | ---- | ---- |
| An architecture | A crate. Sizes are values of its config: layers, widths, how many experts | `rheon-arch-glm5`, built against one checkpoint |
| An adapter | A type that implements `Family`: the tags it claims, its settings, its preset. A crate has as many as it has shapes to load | In the facade until this plan. GLM-5's claims `glm5_next` and `glm5_next_text`, whatever checkpoint carries them. Qwen4 has two, routed and dense, each with its own tags, and told apart by `fits` when asked for by the name they share |
| A checkpoint | A folder: a config's values and its weights. A preset is tuning for one, on a class of host | `glm5-flash.toml`; DeepSeek-V4.1's for a 48 GB host |

So a version of a model is the same adapter if only its sizes differ; another adapter in the same crate if it loads differently;
and a crate of its own, which depends on the one it grew from, if its blocks or arithmetic do, as `rheon-arch-qwen4` does on
`rheon-arch-qwen35`. Which of these a release is, is found when it is ported, against its public code. Nothing here says that
`rheon-arch-glm5` runs every GLM-5; it says where each would go.

The [builder](../design/composition.md#builder) has taken this further since: a model's type apart from its family's, and an adapter no longer a type
for each form.

## Families listed once

`detect` is generic over a list of adapters, a tuple, as passes are. It keeps what it does today: a name given by the caller skips
the tags, and still parses the config and asks `fits`, which is what tells Qwen4 from its dense form; a folder that two adapters
claim is reported before anything is built; so is a parser's own error, when no adapter fits, and an adapter that fits wins over
another's error.

`F: Family` alone says nothing of how an adapter loads, whether it has text, or whether it migrates, and adapters differ:

| Adapter | Loads | Text | Migrates |
| ---- | ---- | ---- | ---- |
| GLM-5, Qwen4 | Routed | Chat | Yes |
| Dense Qwen4 | Dense | Chat | No |
| Llama | Dense | Tokenizer only | No |
| DeepSeek-V4.1, today | Routed | Neither | No |

So the visitor is a trait with the adapter as its parameter, `Visit<F>`; the tuple's implementation asks that the visitor
implement it for every entry, and the program implements it for the adapters its commands can run. The program names its adapters
once, in a list that says for each which of the table's columns it has; from that list come the tuple and each adapter's commands,
on every backend the program has, in place of the binary's own match of dense adapters as well; off macOS the binary still offers
only those, and the library the rest. What serving needs stays the program's: an engine's constructor crosses threads and the
engine doesn't, so an engine needn't be `Send`. No `dyn`.

**Backends are listed once as well.** The program names each backend it offers once, with how it is opened and the link its ranks
connect by, and beside it the adapters offered there. An adapter listed on a backend whose ops don't meet its bounds doesn't
compile, and says which op is missing. So offering CUDA's backend in `rheon run` is one entry, with the adapters its kernels can
load beside it, and nothing else in the program, the builder or an adapter changes for it.

## Tests

- **A made-up family that belongs to none,** in `rheon`, behind its `testing` feature, which brings the CPU backend: a dense adapter
  with a tokenizer only and a routed one with chat, made of `rheon-layers`' families and `rheon-decoder`, with made-up weights. The
  builder's own tests run over it: settings and their layers, refusals, text, ranks over links in one process, and the seven
  compile-fail examples.
- **The engine's suites are generic over what their own crate knows.** A crate below `rheon` can't name `Family`. What the
  scheduler, the pass, links and guesses must do for any model is written once, in the crate that owns it, behind `testing`, over
  that crate's contracts and a constructor for the model to run; `rheon` runs it over the made-up family, and each family's crate
  over its own made-up model. Backends do this already with the contract suite, and `rheon-decoder`'s tests have made-up parts to
  start from.
- **A family's tests live with the family:** the facade's tests over GLM-5, Qwen4, Llama and DeepSeek-V4.1 move to those crates,
  split where one file mixes families, with the recorded bytes they read; so do Metal's and CUDA's tests that run a family's model
  or its pieces, DeepSeek-V4.1's candidates among them, each generic over the backend it is given, so that no backend dev-depends on
  a family. Qwen3.5 has no adapter: its part of the matrix is its model's tests on each backend.
- **Each adapter is checked to load on each backend it is offered on,** by the compiler: the made-up family's two on all three
  backends, and each family's as the program lists them. For CUDA that is all that can be checked here: its tests compile, stay
  ignored for wanting a device, and have passed nowhere.
- **A stand-in backend that holds and runs nothing,** in core's tests, so that the 32 tests of plans and passes that use a backend
  only as a type come home from `rheon-backend-cpu`.
- No test of behavior that stays is lost: a test moves, or becomes one generic test that each family runs under its name. What
  tests no family stays where it is: the facade's re-exports, the prompts' fixtures, migrations and the builder's parts.

## Order

Each step is a change that leaves every gate passing, the clippy of each feature alone among them.

| | What | Waits for |
| ---- | ---- | ---- |
| 1 | The made-up family, and the builder's tests over it. The builder ungated, as `rheon::builder`, and `rheon`'s other features as they will be (the backends' and the link's names, `backend-cuda`, no `chat`), with every user of the old paths and features. Llama's and DeepSeek-V4.1's loaders generic over the backend here already, where they are: with the builder ungated, their macros are unused when a family's feature is on and no backend's | Nothing |
| 2 | Llama's, GLM-5's and Qwen4's wiring into their crates, their loaders generic over the backend, their presets with them; the facade's tests of each, and Metal's test of Qwen4 in `ready/metal.rs`; `detect` over a list, and the program's lists of adapters and of backends, CUDA's among them; `rheon` without those dependencies and features; `bench/` and `examples/qwen4` on the families' crates | 1 |
| 3 | DeepSeek-V4.1's wiring and tests, the same way, and into the program's list | 2, and [plan 37](37-deepseek-v41.md)'s remaining steps, which edit the file this moves and add it to the program before it migrates |
| 4 | The engine's suites generic; the engine's tests leave the family crates' own text; the backends' family tests move to the families; the stand-in backend | 2 |
| 5 | The agent guide, [plan 45](45-reduce.md)'s rule of what the engine is, the design documents ([composition](../design/composition.md), [crates](../design/crates.md), [ready-made parts](../design/ready-made.md)) and the port-model skill, with each step that makes them wrong | |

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
  design ([plan 45](45-reduce.md#after-this-plan)).
- **Moving a family out of this repository.** This plan makes it a move of a crate; it moves none.
