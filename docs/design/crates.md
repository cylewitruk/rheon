# Crates

## Crate layout

All crates are named `rheon-*` and live in `crates/`. The `rheon` facade re-exports the engine's pieces and holds the builder, on
Unix. A cargo feature of it is named for the crate it brings: a backend (`backend-cpu`, `backend-metal`, `backend-cuda`), a
weight format (`quant-mlx`, `quant-fp`), or the link between Apple hosts over Thunderbolt (`transport-apple-rdma`). No feature
turns a family on: a family's crate depends on `rheon`, and a user adds it beside `rheon` (`rheon-arch-glm5`, `rheon-arch-llama`,
`rheon-arch-qwen4`). Nor does a family turn on a format, as it is read in any: what offers a model does. DeepSeek-V4.1's wiring is the one still in the facade, behind
`deepseek4`, until it moves the same way. Its `testing` feature brings a made-up family that belongs to none (`rheon::testing`),
generic over the backend, which the builder's own tests run over on the CPU. It has no feature for `train`, which is depended on
directly.

| Layer | Crates | Notes |
| ---- | ---- | ---- |
| Core | `core` (dtypes, tensors, errors, the step IR and its values, plan passes, backend, store, sequence, architecture and capability traits) | No op families and no heavy dependencies. The IR lives in core because `Architecture::plan` returns it, and plan passes beside it, as its `pass` module |
| Backends | `backend-cpu` (reference and tests), `backend-metal` (objc2-metal, vendored MLX kernels plus rheon's own; see [Backends](backends.md)), `backend-cuda` (cudarc; not yet run on a GPU), `queue` (what GPU queues share apart from encoding; the CPU takes its access to memory) | No `backend-mlx`: MLX's runtime stays out of rheon |
| Formats | `quant-mlx` (MLX affine quantization), `quant-fp` (FP8 and FP4 with E8M0 block scales, and tables of rows with their scales), `weights-safetensors` (read, or memory-mapped with memmap2) | |
| Layers | `layers` (a module a family: `base`, `embed`, `attn`, `ssm`, `ffn`, `moe`, `residual`) | Op-family traits and their default compositions, without cargo features. See [Layer families](#layer-families) |
| Composed models | `states` (what a layer keeps of a sequence), `mixers` (what reads the past), `decoder` (a model made of parts) | Parts over the op families. See [Ready-made parts](ready-made.md) |
| Architectures | `arch-deepseek4`, `arch-glm5`, `arch-llama`, `arch-qwen35`, `arch-qwen4` | One per model family: its model, and in its `family` module, on Unix, its family and models for the builder (GLM-5's, Llama's and Qwen4's), releases of them, and their presets |
| Experts | `experts` (stores, readers, keep rules, stacked records; the store trait, `Slot` and `Lease` are in core), `experts-ssd` (reads records from a checkpoint's files, past the system cache on macOS and as whole blocks on Apple silicon, from one or more copies; writes contiguous copies), `predict` (guesses of later layers' experts) | See [Experts](experts.md) |
| Cluster | `transport` (link traits; its `inproc` module is a link with both ends in one process, which the builder can put ranks on and tests use), `transport-jaccl` (over `jaccl-rs`), `parallel-expert` | Parallelism crates are plan passes. See [Cluster](cluster.md) |
| Scheduling | `sched-single` (one conversation on one host: the plain engine) | |
| Support | `settings` (layered settings, read strictly, whole or a section by each part), `bench` (times, checks and compares parts of models), `testing` (what tests share that no family owns: values, buffers of any backend, folders, recorded bytes, a device backend's contract) | `testing` isn't published and depends on no backend or family. A family's or a crate's own fixtures are its `testing` feature |
| Text and the program | `tokens` (tokenizers), `sample` (choosing a reply's tokens: greedy or sampled, penalties, a pick's limits; and the interface a conversation runner drives an engine by), `chat` (chat formats and the conversation runner), `serve` (`OpenAI`'s HTTP APIs over one engine thread), `cli` (the `rheon` program: `run`, `serve`, `migrate`, `verify`) | See [Text and serving](text-and-serving.md). The program names its models once, in a list that says what each has (how it loads, its text, whether it migrates, its preset), detects which of them a folder is and builds it with the facade's builder. The list is one for every backend, so the program runs on a backend that has every listed model's ops; offering one that has only some needs a list a backend. DeepSeek-V4.1's isn't in the list yet |
| Training | `train` (what an update learns from, how it steps, and the trainer that runs a model's forwards and backwards for it) | See [Training](training.md) |
| Facade | `rheon` | The engine's pieces, re-exported. `rheon::builder` holds the builder (`rheon::Engine::for_model`) over the contracts of a family and its models (`rheon::family`), which a family's crate implements; detection over a list of models (`rheon::builder::detect`); what makes an engine's parts (`rheon::builder::{store, guesser, link, placement}`), which a crate of one's own implements; and the routing and serving ranks they are put together from (`rheon::ranks`, on every target). It depends on no family but DeepSeek-V4.1, whose wiring it still holds. Cargo features for backends, formats and the link between Apple hosts |

`rheon` (`cli`) replaces the programs written for each family. `examples/qwen4`, a workspace member, quantizes a Qwen4 checkpoint's experts (`qwen4-quantize`) until a migration writes them.
`examples/foreign-expert`, outside the workspace, is a crate that brings its own expert and its own way to pick.

Planned, not built: more formats (GGUF, NVFP4), a `Topology`, a TCP transport, data,
pipeline and tensor parallelism, paged and quantized KV caches, batching, durable checkpoints, memory budgets, an
observer crate, conformance fixtures, Python bindings and a `dyn` adapter.

## Layer and model crates

A new model is a new `arch-*` crate, or a composition of ready-made parts, plus any layer that doesn't exist yet. Core
doesn't change for it unless the model needs a new block in the plan ([Execution](execution.md)).

| Crate | Holds | Depends on |
| ---- | ---- | ---- |
| `core` | What every engine needs: backends, buffers and completions, the plan, its values (`Routing`, `Picks`, `CombineOrder`) and its passes, leases and stores, sequence state, `Architecture` | nothing in rheon |
| `layers` | Op-family traits (with `Backend` as supertrait), their default compositions, and the weight, state and shape descriptions they take, a module a family. No kernels, no model names | `core`, `sample` (its `base` module, for choosing tokens) |
| `states`, `mixers`, `decoder` | Parts a model is composed of, generic over backend and format, built from op families | `core`, `layers`, each other |
| `backend-*` | Kernels: an implementation of each family it supports, for each format it supports | `core`, `queue`, `layers`, `sample`; `quant-mlx` and `quant-fp`, each behind a cargo feature |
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
- **Exactness is claimed by the model.** Each family of `layers` has an exact form (`ExactLinear`, `ExactMoe`,
  `ExactResidual`, …): a marker that the implementation is deterministic and independent of batch width. A model's
  crate implements `ExactOn<B>` where `B` and its parts have those (`arch-glm5` does). Neither the backend nor the
  layer crate names the model, and Rust's orphan rules allow it. Fixtures still prove it.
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
| `layers::base` | `Linear<Q>`, `BiasedLinear<Q>`, `Embedding<Q>`, `RmsNorm`, `RmsNormOnce`, `Add`, `Elementwise`, `RoundBlocks`, `RowBlockMax`, `CopyRows`, `BestTokens`, `DecideTokens`, `ChooseTokens`, `GroupedLinear<Q>`, `Reads<L>` | `Linear<Q>::matrix` prepares a backend `Matrix` from a format's tensors; products take each row on its own ([Backends](backends.md)). A backend declares which layouts each product reads as stored (`Reads<L>`); `checked` binds `reading`'s decision to its matrix and the backend that made it (`Operand`), and `read` and `read_all` decode the others to their plain layout first. `matmul_wide` gives `f32` outputs of rows of the activation type |
| `layers::embed` | `NGramIds`, `StreamGate`, `KeyedGate` | Embeddings beside a token's own: hashed n-gram ids of a row's last tokens (mapped first, if a map is given; padded with `fill`, stopped at `stop`), a gate per stream, streams gated by how well each matches a key of its own |
| `layers::attn` | `Attend<S>` over key sources (`All`, `Window`, `Chunk`) with a combine (`Softmax`, `Sink`), `AttendPicked` over several sources, `Rotate` and `Unrotate`, `LatentAttention<Q>` (MLA, dense or sparse), `PoolKeys`, `RectifiedScores` and `ExpandBlocks` (Qwen4's pooled index), `PoolGated` (`SumFrom`), `IndexScores`, `PickBest`, `MaskBlocks` | Keys are read as row ranges of a cache (`CacheRows`), oldest first |
| `layers::ssm` | `DeltaAttention<Q>` (KDA), `GatedDelta<Q>`, `ShortConv` | Recurrent state per sequence, starting at zero |
| `layers::ffn` | `FeedForward<Q>`, `SwigluActivation` | SwiGLU with an optional limit; dense layers and shared experts |
| `layers::moe` | `MoeRouter`, `MoeExperts<K, Q>`, `MoeCombine`, `MoeBlock<K, Q>`, `MoeRouted`, `MoeEarly`, `RouteSteps`, `ExpertSteps<Q>` | How a model routes is a type of its own (`Routes<B>`): a fused router kernel (`Fused`), or exchangeable parts (`Parted<Score, Pick, Weigh>`, `Packed`). What runs a model's experts is `RunsExperts<B, X>` |
| `layers::residual` | `Residual<K>` for `K` = `Plain`, `HyperConnections` or `GatedStreams` | `start`, `enter`, `exit`, `step` (fused `exit` then `enter`, same bits) and `merge`. The streams are one activation value, whatever their count |
| `mixers` | `Mixer<B, Q>`: `Attention<K, A, C, N, R>` from choices of keys, sources, combine, head norms and rotation; `Indexed`; `GatedDelta` | Parts, not backend families: built from the families above. A layer is handed one held state per state use, and the values of the step it reads and writes. `Either` and `Same` put two kinds in one model |

Each family that a model can run exactly has an `Exact*` marker beside it.

**Quantized weights.** `Linear<Affine>` uses the same `Matrix` type as `Dense`, so a family built from matrices has one
implementation, generic over `Q`, and a checkpoint may mix the two. Quantized values stay packed in memory. Whether a matrix
is quantized, its tensors say (`QuantFormat::held`). `Affine` reads a config's quantization block for the numbers: a default of
bits and group size, per-matrix entries, and `false` for a matrix said to be left unquantized; without one they follow from a
matrix's shapes and columns, but for a paletted one's. Modes and widths the format doesn't read are errors that name the entry.
Resolving a matrix checks its tensors' descriptors and reads no values. A format that the builder makes from a checkpoint's files
implements `FromFiles`, which also holds a matrix against what they say.
