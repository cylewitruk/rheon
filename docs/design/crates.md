# Crates

## Crate layout

All crates are named `rheon-*` and live in `crates/`. The `rheon` facade re-exports the engine's pieces and holds the builder, on
Unix. A cargo feature of it is named for the crate it brings: a backend (`backend-cpu`, `backend-metal`, `backend-cuda`) or a
weight format (`quant-mlx`, `quant-fp`). No feature turns a family or a transport on: such a crate depends on `rheon`, and a user
adds it beside `rheon` (`rheon-arch-glm5`, `rheon-arch-llama`, `rheon-arch-qwen4`, `rheon-arch-deepseek4`; `rheon-transport-jaccl`). The builder is behind no feature either, and text is behind none in `rheon` or in a family's crate. Nor does a family turn on a format, as it is read in any: what offers a model does. Its `testing` feature brings a made-up family that belongs to none (`rheon::testing`),
generic over the backend, which the builder's own tests run over on the CPU. It has no feature for `train`, which is depended on
directly.

What needs Unix says so with `cfg`; CI checks that the rest of the workspace builds on Windows. Unix-only: the facade's builder,
`migrate` and `testing`, each family's `family` module, `rheon-experts-ssd`, `rheon-transport-jaccl` and the program
(`rheon-cli`). `rheon-backend-metal` is macOS-only.

| Layer | Crates | Notes |
| ---- | ---- | ---- |
| Core | `core` (dtypes, tensors, errors, the step IR and its values, plan passes, backend, store, sequence, architecture and capability traits) | No op families and no heavy dependencies. The IR lives in core because `Architecture::plan` returns it, and plan passes beside it, as its `pass` module |
| Backends | `backend-cpu` (reference and tests), `backend-metal` (objc2-metal, vendored MLX kernels plus rheon's own; see [Backends](backends.md)), `backend-cuda` (cudarc; not yet run on a GPU), `queue` (what GPU queues share apart from encoding; the CPU takes its access to memory) | No `backend-mlx`: MLX's runtime stays out of rheon |
| Formats | `quant-mlx` (MLX affine quantization), `quant-fp` (FP8 and FP4 with E8M0 block scales, and tables of rows with their scales), `weights-safetensors` (read, or memory-mapped with memmap2) | |
| Layers | `layers` (a module a family: `base`, `embed`, `attn`, `ssm`, `ffn`, `moe`, `residual`) | Op-family traits and their default compositions, without cargo features. See [Layer families](#layer-families) |
| Composed models | `states` (what a layer keeps of a sequence), `mixers` (what reads the past), `decoder` (a model made of parts), `elsewhere` (parts on another device of the host, and what crosses to it) | Parts over the op families. See [Ready-made parts](ready-made.md) |
| Architectures | `arch-deepseek4`, `arch-glm5`, `arch-llama`, `arch-qwen35`, `arch-qwen4` | One per model family: its model, and in its `family` module, on Unix, its family and models for the builder, releases of them, and their presets |
| Experts | `experts` (stores, readers, keep rules, stacked records; the store trait, `Slot` and `Lease` are in core), `experts-ssd` (reads records from a checkpoint's files, past the system cache on macOS and as whole blocks on Apple silicon, from one or more copies; writes contiguous copies), `predict` (guesses of later layers' experts) | See [Experts](experts.md) |
| Cluster | `cluster` (hosts that describe themselves and what their ports lead to, in code or a file; the networks that makes; what it costs; and the ways between them; and its `join` module, hosts that join a leader over TCP and meet each other; on every target), `devices` (the devices that an engine runs on, each opened once by its driver), `transport` (link traits; its `inproc` module is a link with both ends in one process, which the builder can put ranks on and tests use), `transport-jaccl` (over `jaccl-rs`), `parallel-expert` | Parallelism crates are plan passes. See [Cluster](cluster.md) |
| Scheduling | `sched-single` (one conversation on one host: the plain engine) | |
| Support | `settings` (layered settings, read strictly, whole or a section by each part), `tuning` (what a program's settings say of an engine's parts, and presets), `bench` (times, checks and compares parts of models), `testing` (what tests share that no family owns: values, buffers of any backend, folders, recorded bytes, step and read runners, a device backend's contract, each op family's device tests against the CPU, and `tests_on!`, which declares a generic test on each subject) | `testing` isn't published and depends on no backend or family. A family's or a crate's own fixtures are its `testing` feature |
| Text and the program | `tokens` (tokenizers), `sample` (choosing a reply's tokens: greedy or sampled, penalties, a pick's limits; and the interface a conversation runner drives an engine by), `chat` (chat formats and the conversation runner), `serve` (`OpenAI`'s HTTP APIs over one engine thread), `cli` (the `rheon` program: `run`, `serve`, `migrate`, `verify`) | See [Text and serving](text-and-serving.md). The program names its models once, in a list that says what each has (how it loads, its text, whether it migrates, its preset), detects which of them a folder is and builds it with the facade's builder. The list is one for every backend it offers, the CPU and Metal, which both have every listed model's ops. Offering one that has only some (CUDA, which lacks some of Qwen4's) needs backends listed once: each named once, with how it is opened, the link its ranks connect by and the models offered on it, and a model listed on a backend whose ops don't meet its bounds failing to compile, naming the op. DeepSeek-V4.1's isn't in the list yet |
| Training | `train` (what an update learns from, how it steps, and the trainer that runs a model's forwards and backwards for it) | See [Training](training.md) |
| Facade | `rheon` | The engine's pieces, re-exported. `rheon::builder` holds the builder (`rheon::Engine::for_model`) over the contracts of a family and its models (`rheon::family`), which a family's crate implements; detection over a list of models (`rheon::builder::detect`); what makes an engine's parts (`rheon::builder::{store, guesser, link, placement}`), which a crate of one's own implements; and the routing and serving ranks they are put together from (`rheon::ranks`, on every target). It depends on no family. Cargo features for backends and formats |

`rheon` (`cli`) replaces the programs written for each family. `examples/qwen4`, a workspace member, quantizes a Qwen4 checkpoint's experts (`qwen4-quantize`) until a migration writes them.
`examples/foreign-expert`, outside the workspace, is a crate that brings its own expert, its own way to pick and its own way to
run experts; `examples/composed`,
outside it too, composes models in code, one with a mixer of its own.

Planned, not built: more formats (GGUF, NVFP4), a TCP transport, data,
pipeline and tensor parallelism, paged and quantized KV caches, batching, durable checkpoints, memory budgets, an
observer crate, conformance fixtures, Python bindings and a `dyn` adapter.

### Each crate's readme

What it is, how it is used and its state, a readme a crate; a crate's other docs are in its `docs/`, which the readme indexes:

| Crate | What it is |
| ---- | ---- |
| [`rheon`](../../crates/rheon/README.md) | The engine's facade: rheon's pieces, re-exported, and the builder that puts an engine together for a model from its family's crate, a backend, its tensors in a format and settings. |
| [`rheon-arch-deepseek4`](../../crates/rheon-arch-deepseek4/README.md) | DeepSeek-V4.1 for rheon: its text model on the decoder, whose attention reads a window of recent rows beside compressed entries that an index picks, then routed experts and a shared one; n-gram embeddings before some layers, and several streams joining sublayers. |
| [`rheon-arch-glm5`](../../crates/rheon-arch-glm5/README.md) | GLM-5 for rheon: hyper-connected layers of delta attention or sparse latent attention, then a dense feed-forward layer or routed experts, and an extra layer that guesses the next token. |
| [`rheon-arch-llama`](../../crates/rheon-arch-llama/README.md) | Llama for rheon, as in its authors' public code: a dense decoder of attention over all earlier rows and a gated feed-forward layer. |
| [`rheon-arch-qwen35`](../../crates/rheon-arch-qwen35/README.md) | Qwen3.5 with experts for rheon: layers of gated delta attention, and every fourth of attention over all rows, each followed by routed experts and a shared one. |
| [`rheon-arch-qwen4`](../../crates/rheon-arch-qwen4/README.md) | Qwen4 for rheon: layers of gated delta attention, every fourth of attention over the rows an index picks, between four streams mixed by weights of their own; n-gram embeddings before some layers; routed experts with a shared one, or a dense feed-forward layer; and a layer that guesses the next token. |
| [`rheon-backend-cpu`](../../crates/rheon-backend-cpu/README.md) | rheon's reference backend: every op family on the host's cores, in `bf16` or `f32`. |
| [`rheon-backend-cuda`](../../crates/rheon-backend-cuda/README.md) | A placeholder: none of its kernels has ever run on a GPU. |
| [`rheon-backend-metal`](../../crates/rheon-backend-metal/README.md) | rheon's fast path on Apple silicon: the op families as Metal kernels, MLX's vendored and rheon's own, run from shared memory. |
| [`rheon-bench`](../../crates/rheon-bench/README.md) | The benchmark harness: a driver that times one part of a model on several engines, checks their results and compares them in paired blocks with an interval, and the protocol an engine answers. |
| [`rheon-chat`](../../crates/rheon-chat/README.md) | Chat formats and the conversation runner: a conversation to a model's ids, and its reply back to content, reasoning and tool calls, streamed. |
| [`rheon-cli`](../../crates/rheon-cli/README.md) | `rheon`, the program: give it a model's folder and it runs it from text to text (`run`), serves it over OpenAI's HTTP APIs (`serve`), or migrates its experts to contiguous copies and reads them back (`migrate`, `verify`). |
| [`rheon-cluster`](../../crates/rheon-cluster/README.md) | Hosts that say what is in them and what their ports lead to, as values or in a file; the networks they come to; what that costs; the ways that requests can take; and joining a leader over TCP. |
| [`rheon-core`](../../crates/rheon-core/README.md) | The contracts every rheon engine is built from: element types, tensors and their sources, errors, the step plan and its values, the backend, expert stores and leases, sequence state, models and capabilities. |
| [`rheon-decoder`](../../crates/rheon-decoder/README.md) | A decoder made of choices: what reads the past, what else a layer does, how a part joins the stream, parts that read tokens, the ends and a layer that guesses, with the order of parts as data. |
| [`rheon-experts-ssd`](../../crates/rheon-experts-ssd/README.md) | Reads experts' records straight from a checkpoint's files on disk, past the system's file cache, from one copy or several; writes and verifies contiguous copies of them; and reads rows of tables stored in shards. |
| [`rheon-devices`](../../crates/rheon-devices/README.md) | The devices that an engine runs on, each opened once, whatever runs there. |
| [`rheon-elsewhere`](../../crates/rheon-elsewhere/README.md) | Parts of a model on another device of its host, and what crosses to it and back. |
| [`rheon-experts`](../../crates/rheon-experts/README.md) | Stores of a model's experts and what they are made of: where records come from (a `Reader`), which experts stay (a `Keep` rule), and the stores that put them in slots. |
| [`rheon-layers`](../../crates/rheon-layers/README.md) | The op families' contracts: the traits a backend implements for each kind of operation, their default compositions, and the weight, state and shape descriptions they take, a module a family. |
| [`rheon-mixers`](../../crates/rheon-mixers/README.md) | What reads the past: ready-made layers that attend to, or keep a memory of, a sequence's earlier rows, and the contract one's own has to meet. |
| [`rheon-parallel-expert`](../../crates/rheon-parallel-expert/README.md) | Expert parallelism: a model's experts split over ranks, each run by the rank that a `Placement` names, the routing rank asking the others for theirs over links and combining the replies in the route's order. |
| [`rheon-predict`](../../crates/rheon-predict/README.md) | Guesses of the experts that later layers will ask for, so a store can start reading them early: `Lookahead` runs later layers' routers on the rows an earlier layer's router saw, on a thread of its own, and asks the store for their experts as guesses. |
| [`rheon-quant-fp`](../../crates/rheon-quant-fp/README.md) | Weights in small floats with block scales as a rheon format: FP8 (E4M3) matrices with an E8M0 scale per block, FP4 (E2M1) experts with an E8M0 scale per run of a row, the rounding of a product's input in blocks, and tables of rows stored that way. |
| [`rheon-quant-mlx`](../../crates/rheon-quant-mlx/README.md) | MLX's affine weight quantization as a rheon format: a matrix's packed values with a scale and a bias per group, read from a checkpoint's files, held against its tensors, and computed on the host as the reference that devices are checked against. |
| [`rheon-queue`](../../crates/rheon-queue/README.md) | What a GPU backend's queues do apart from encoding commands for their device: the worker that runs a batch in parts, batches resolved in commit order, who uses which bytes of a memory, freed memory kept for reuse, and panics kept out of drivers. |
| [`rheon-sample`](../../crates/rheon-sample/README.md) | Choosing a reply's tokens from a model's scores, greedy or sampled, with penalties, limits and log probabilities, by one fixed arithmetic so that a seed gives the same ids on every host. |
| [`rheon-sched-single`](../../crates/rheon-sched-single/README.md) | The plain engine: one conversation on one host (its experts may be split over others), over any model, plan passes and queue. |
| [`rheon-serve`](../../crates/rheon-serve/README.md) | An OpenAI-compatible HTTP server over one engine: Chat Completions, Responses and text completions, whole and streamed, with the model list and health. |
| [`rheon-settings`](../../crates/rheon-settings/README.md) | Settings in layers, read strictly: files, the environment, `path=value` changes and settings built into a program, merged into one document of which each part reads its own section. |
| [`rheon-states`](../../crates/rheon-states/README.md) | What layers keep of a sequence: a key-value cache's rows, a recurrence's state, pooled rows, and the states of a layer that guesses. |
| [`rheon-testing`](../../crates/rheon-testing/README.md) | What rheon's tests share that no family or model owns: made-up values and how close two sets of them are, buffers of any backend, fixture files and temporary folders, recorded bytes, the prompt sets, and the contract a device backend's memory and completions keep. |
| [`rheon-tokens`](../../crates/rheon-tokens/README.md) | A checkpoint's tokenizer: text to ids and back, and ids decoded as they come, releasing text only once a character is whole. |
| [`rheon-train`](../../crates/rheon-train/README.md) | Training updates: what an update learns from (`Objective`), how it steps each trained record (`Optimizer`), and the `Trainer` that runs a model's forwards and backwards for them, with runs saved to a folder and gone on from. |
| [`rheon-transport-jaccl`](../../crates/rheon-transport-jaccl/README.md) | Links between hosts over Thunderbolt RDMA through `jaccl-rs`: between two, copied or placed directly on the small channel, and over routed sets; and both as kinds of network that the builder connects. |
| [`rheon-transport`](../../crates/rheon-transport/README.md) | The portable contracts of a link between ranks: one end sends tagged requests and waits for their replies, the other serves them; and ranks that all take part in one operation, as a group. |
| [`rheon-tuning`](../../crates/rheon-tuning/README.md) | What a program's settings say of an engine's parts, and the parts tuned so; and the presets measured for models. |
| [`rheon-weights-safetensors`](../../crates/rheon-weights-safetensors/README.md) | Safetensors files and checkpoints for rheon: read into memory, memory-mapped, or only their headers; and written, whole or not at all. |
| [`bench`](../../bench/README.md) | Parts of models as benchmarks for `rheon-bench`'s driver: the kinds of cases (what makes their inputs and checks their outputs), rheon's engines and MLX's, the settings files that compare them, two programs that replay what a real store or copy did, and the prompt sets that whole-model measurements read. |
| [`composed`](../../examples/composed/README.md) | A crate outside rheon's workspace that composes models in code, over weights in memory: one of rheon's own pieces, and one with a mixer rheon doesn't have, with nothing of rheon changed. |
| [`foreign-expert`](../../examples/foreign-expert/README.md) | A crate outside rheon's workspace that brings an expert, a way to pick and a way to run experts that rheon doesn't have, and runs them in models rheon does have, GLM-5 and Qwen4, with nothing of rheon changed. |
| [`qwen4`](../../examples/qwen4/README.md) | `qwen4-quantize`, the one program that quantizes: it writes a Qwen4 checkpoint's routed experts, the layer that guesses' too, in MLX's affine format, as a folder of their own. |

### Tests

Tests point the way dependencies do: a family's tests are in its crate, and nothing below `rheon` depends on a family, tests included.

- **The engine's suites.** What the scheduler (`sched-single`), the pass over ranks and its links (`parallel-expert`) and the
  guesser (`predict`) must do for any model is written once, in that crate's `testing` module, as functions over a subject: a
  trait that builds the model to run, and what a test needs of it (a model that guesses, a store, the links between ranks). A
  macro of the crate declares a test for each function over a subject. `rheon` declares them over its made-up family; each
  family's crate over its own made-up models, keeping in its own tests the numbers only its model has.
- **A family on a device.** A family's tests of its model on Metal and CUDA are in its `tests/devices.rs`, each written once,
  generic over the backend, and declared on each with `rheon_testing::tests_on!`: on Metal on macOS, on CUDA ignored until a
  device runs them. The recorded bytes they read are the family's. No backend dev-depends on a family.
- **What uses a backend only as a type.** Core's tests of plans and passes run over a stand-in backend that holds and runs nothing.
- **A backend's contract.** A device backend's buffers, queues and completions are checked by `rheon_testing::contract`'s suites,
  declared in the backend's tests, the CPU's among them.
- **An op family on a device.** A family of `rheon-layers` on a device against the CPU is written once in `rheon_testing::ops`,
  generic over both backends, and declared by each device backend's tests. A backend's tests keep what is its own: its forms, what
  it refuses, its fixtures, and claims against the CPU that the other device doesn't make.
- **Without any family.** The engine builds and tests with every family's crate removed, and with them the workspace's members that
  choose among families (the program, an example).

## Layer and model crates

A new model is a new `arch-*` crate, or a composition of ready-made parts, plus any layer that doesn't exist yet. Core
doesn't change for it unless the model needs a new block in the plan ([Execution](execution.md)).

A crate is an architecture, not a version: its blocks, their order, the names of its weights, its state and its arithmetic; sizes
are its config's values. A release whose sizes alone differ is the same model, held to its sizes (a `Release`); one that loads
differently is another model in the same crate; one whose blocks or arithmetic differ is a crate of its own, which depends on the
one it grew from, as `arch-qwen4` does on `arch-qwen35`. Which a release is, is found when it is ported, against its public code.

| Crate | Holds | Depends on |
| ---- | ---- | ---- |
| `core` | What every engine needs: backends, buffers and completions, the plan, its values (`Routing`, `Picks`, `CombineOrder`) and its passes, leases and stores, sequence state, `Architecture` | nothing in rheon |
| `layers` | Op-family traits (with `Backend` as supertrait), their default compositions, and the weight, state and shape descriptions they take, a module a family. No kernels, no model names | `core`, `sample` (its `base` module, for choosing tokens) |
| `states`, `mixers`, `decoder` | Parts a model is composed of, generic over backend and format, built from op families | `core`, `layers`, each other |
| `backend-*` | Kernels: an implementation of each family it supports, for each format it supports; and its driver, with what tunes it and opens its device | `core`, `queue`, `layers`, `sample`, `cluster`, `devices`; `quant-mlx` and `quant-fp`, each behind a cargo feature |
| `arch-*` | One model family: config, weight names, layer order, sequence state, lowering of its own blocks, and its arithmetic contract | `core`, `layers`, the composed-model crates, `experts` for stacked records, another `arch-*` it extends, `tokens` and `chat` for its text; and `rheon`, for its adapters, with the formats its checkpoints are in. Never a backend: an adapter loads on any that has the ops its model is bounded by, and the crate's tests check by compiling which do. Its `testing` feature adds its made-up models, with `experts`' stores and `testing` |
| Passes (`parallel-*`) | A rewrite of the plan and the lowering of the blocks it inserts | `core`, `layers` for the families it calls, `transport` |

- **A backend opts in per format.** Its families are always compiled; `backend-metal` implements `rheon_layers::moe`'s traits
  for `Affine` when its `quant-mlx` feature is on. A model's impl names the families it needs as bounds, so a missing one is a
  compile error.
- **A backend never names a model.** A fused kernel that one model needs is an override of a family's default method.
  If it spans families, the composite trait lives in one of their modules of `layers`, with a default built from the
  parts.
- **The model carries its experts.** `Architecture::Experts` says what an expert is, how its matrices are stored and
  how it is run (`Experts::By`, which must implement `RunsExperts<B, X>`). A pass has no experts of its own:
  registering it with a model builds its lowerer for `A::Experts`, and the lowerer must say that it takes them
  (`Takes<X>`), so the two can't disagree, even on a backend that supports several formats. Settings come with the
  expert catalog, so there is one copy.
- **Exactness is claimed by the pieces.** Each family of `layers` has an exact form (`ExactLinear`, `ExactMoe`,
  `ExactResidual`, …): a marker that the implementation is deterministic and independent of batch width. A piece claims
  `ExactPiece<B, Q>` (`decoder`) where `B` has the forms it runs, in the crate that owns the piece; a model composed in
  code is exact where each piece it chose claims it, and a model made by hand claims `ExactModel` itself (`arch-glm5`
  does). Neither the backend nor the layer crate names the model, and Rust's orphan rules allow it. Fixtures still
  prove it.
- **Model-specific arithmetic is a value.** Where orders or roundings differ between models, the family takes them as
  a value (as `CombineOrder` and each family's arithmetic settings do), and the model supplies it.
- **Values stay in core.** `Routing`, `Picks` and `CombineOrder` are what plan stages pass to each other; the families
  that use them (`MoeExperts`, `MoeCombine`, `MoeBlock`) are in `layers`' `moe` module.
- **The MoE family handles many rows.** A route is a list of rows, each with its own picks, and `Picks` names them by
  row and position. `MoeExperts` takes, per expert, its lease and the picks it serves (an expert may serve several
  rows). Every `MoeBlock`, fused or not, starts with `check_block`: one input and output row per route row, and each
  pick served once by the expert the route names. `Picks` carries the route's row count, so a pass that splits the
  block checks its input rows too.

## Layer families

**Element types.** `T` is the activation type: `bf16` or `f32`. `T(…)` marks a rounding to it, part of the family's
contract; everything else is `f32`. A matrix product accumulates in `f32` and rounds each output once. The CPU backend
implements both types with the same rounding points (its `Attend` accumulates softmax and weighted values in `f64`; latent attention accumulates in `f32`), but doesn't
copy a GPU kernel's reduction order or its `exp`,
which aren't portable, so it matches a GPU within per-op tolerances ([Numbers](numbers.md)). Bit equality is proven
between a backend and its reference on the same device.

**Contracts live with the code.** Each family's rustdoc states its arithmetic: where it rounds, the order of its sums,
and where the *Native* and *Replay* profiles differ ([Numbers](numbers.md)). This document lists the families.

| Module or crate | Families | Notes |
| ---- | ---- | ---- |
| `layers::base` | `Linear<Q>`, `BiasedLinear<Q>`, `Embedding<Q>`, `RmsNorm`, `RmsNormOnce`, `LayerNorm`, `Add`, `Elementwise`, `RoundBlocks`, `RowBlockMax`, `CopyRows`, `BestTokens`, `ChooseTokens`, `GroupedLinear<Q>`, `GroupedLinearTransposed<Q>`, `Reads<L>` | `Linear<Q>::matrix` prepares a backend `Matrix` from a format's tensors; products take each row on its own ([Backends](backends.md)). A backend declares which layouts each product reads as stored (`Reads<L>`); `checked` binds `reading`'s decision to its matrix and the backend that made it (`Operand`), and `read` and `read_all` decode the others to their plain layout first. `matmul_wide` gives `f32` outputs of rows of the activation type; `matmul_by_inputs` adds each output's terms as for a matrix stored by inputs, where a backend has that order. `CopyRows` copies rows of any whole-element width bit for bit. A grouped product's transposed form is a capability of its own (`GroupedLinearTransposed<Q>`) |
| `layers::embed` | `NGramIds`, `StreamGate`, `KeyedGate` | Embeddings beside a token's own: hashed n-gram ids of a row's last tokens (mapped first, if a map is given; padded with `fill`, stopped at `stop`), a gate per stream, streams gated by how well each matches a key of its own |
| `layers::attn` | `Attend<S>` over key sources (`All`, `Window`, `Chunk`) with a combine (`Softmax`, `Sink`), `AttendPicked` over several sources, `Rotate` and `Unrotate`, `PoolKeys`, `RectifiedScores` and `ExpandBlocks` (Qwen4's pooled index), `PoolGated` (`SumFrom`), `IndexScores`, `PickBest`, `MaskBlocks` | Keys are read as row ranges of a cache (`CacheRows`), oldest first |
| `layers::ssm` | `DeltaAttention<Q>` (KDA), `GatedDelta<Q>`, `ShortConv` | Recurrent state per sequence, starting at zero |
| `layers::ffn` | `FeedForward<Q>`, `SwigluActivation` | SwiGLU with an optional limit; dense layers and shared experts |
| `layers::moe` | `MoeRouter`, `MoeExperts<K, Q>`, `MoeCombine`, `MoeBlock<K, Q>`, `MoeRouted`, `MoeEarly`, `RouteSteps`, `ExpertSteps<Q>` | How a model routes is a type of its own (`Routes<B>`): a fused router kernel (`Fused`), or exchangeable parts (`Parted<Score, Pick, Weigh>`, `Packed`). What runs a model's experts is `RunsExperts<B, X>` |
| `layers::residual` | `Residual<K>` for `K` = `Plain`, `HyperConnections` or `GatedStreams` | `start`, `enter`, `exit`, `step` (fused `exit` then `enter`, same bits) and `merge`. The streams are one activation value, whatever their count |
| `mixers` | `TokenMixer<B, Q>`: `Attention<K, A, C, N, R>` from choices of keys, sources, combine, head norms and rotation; `Indexed`; `GatedDelta` | Parts, not backend families: built from the families above. A layer is handed one held state per state use, and the values of the step it reads and writes. `Either` and `Same` put two kinds in one model; `Either` is also a feed's and a token part's (`decoder`) |

Each family that a model can run exactly has an `Exact*` marker beside it.

**Quantized weights.** `Linear<Affine>` uses the same `Matrix` type as `Dense`, so a family built from matrices has one
implementation, generic over `Q`, and a checkpoint may mix the two. Quantized values stay packed in memory. Whether a matrix
is quantized, its tensors say (`QuantFormat::held`). `Affine` reads a config's quantization block for the numbers: a default of
bits and group size, per-matrix entries, and `false` for a matrix said to be left unquantized; without one they follow from a
matrix's shapes and columns, but for a paletted one's. Modes and widths the format doesn't read are errors that name the entry.
Resolving a matrix checks its tensors' descriptors and reads no values. A format that the builder makes from a checkpoint's files
implements `FromFiles`, which also holds a matrix against what they say.
