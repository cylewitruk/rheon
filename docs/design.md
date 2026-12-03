# rheon: design and plan

Status: draft, revised 2026-12-02: rheon is a hardware- and model-agnostic engine of composable capabilities,
verified against a reference prototype by comparing outputs for the same inputs. Phase 0 (workspace scaffold) is
implemented. Phase 2 is under way: the core contracts, the layer families, `arch-glm5`, on-demand experts and the CPU
backend are in place, tested on small made-up models. A real checkpoint hasn't been run yet. The Metal
backend has its memory, queues, and the `base`, `ffn`, `moe`, `ssm` and `attn` families (pieces 1 to 5 of its [build order](#build-order)).

## Goals

- Fastest possible decode for large MoE models, on one host and across a cluster, by keeping storage, CPU,
  accelerator and network busy at the same time rather than taking turns. Apple silicon first.
- **Composable capabilities.** Every feature, strategy and optimization (expert streaming, a cache policy,
  expert parallelism, batching, speculative decoding, …) is its own crate, assembled through a typestate builder
  (the libp2p model). A build compiles only what it uses, and the compiler rejects combinations that can't work
  ([Capabilities and composition](#capabilities-and-composition)).
- **Agnostic.** No assumption about the number of hosts, their memory, storage or links, or the model. Hardware is
  described as data; architectures are crates.
- **Full static dispatch.** The engine is monomorphized from the builder down to the kernel launch. Dynamic
  dispatch is an opt-in adapter crate, added later (see [Dispatch boundaries](#dispatch-boundaries)).
- Bit-exact mode: deterministic, batch-invariant execution as a config switch, enforced by a shared
  conformance suite across backends. In exact mode every valid composition produces the same outputs.
- Memory safety: `unsafe` lives only in FFI and backend crates, each block with its invariant written down. The
  one exception is mapping a weights file, an `unsafe fn` whose caller promises the file won't change; reading
  the file instead is safe.
  `rheon-core`, `rheon-plan` and the facade currently `#![forbid(unsafe_code)]`; that is a default, to be lifted
  if a measured optimization needs it.

## Non-goals (for now)

- Automatic differentiation. Training comes later ([Pruning and training](#pruning-and-training)).
- A general graph compiler. The plan IR stays coarse (blocks, not ops).
- Backends other than CPU and Metal before Phase 6.
- Compatibility with the reference prototype's wire protocols, file formats, checkpoints or code structure.
  rheon has its own; the two meet only at inputs and outputs.

## Reference prototype

A Python + MLX prototype is where features, strategies and optimizations were tried first. It is experimental
and no longer developed, but stays available, so rheon runs comparisons against it whenever it needs them. rheon
takes from it:

- **which capabilities are worth building**, from measured effects;
- **reference outputs**: for the same model, weights, inputs and settings, rheon's outputs must equal the
  prototype's ([Exactness](#exactness));
- **performance baselines**: the same capability set on the same hardware and workload.

rheon reimplements each capability from its idea and its reference outputs, not by porting the prototype's
structure, and adopts one only once the prototype has shown it exact and its effect measured. Training is the exception,
as the prototype has none: it is checked against numerical gradients instead.

### Capabilities proven there

Numbers are the prototype's, measured on the first target hardware (below). They rank work and set baselines;
they don't shape rheon's interfaces.

| Capability | Evidence from the prototype | rheon crate |
| ---- | ---- | ---- |
| SSD expert streaming: slot pool, pinned leases, demand and prefetch reads | Runs a model whose routed experts (≈159.5 GiB) exceed both hosts' memory; ~6 GB/s of reads per host | `experts`, `experts-ssd` |
| Several storage devices per host, reads routed to the least-loaded | A mirror on a second SSD with least-in-flight routing | `experts-ssd` |
| Cache policies | Phase LFU (used in the measured runs) and Least-Stale (implemented) | `cache-policy` |
| Prefetch from router lookahead, including hints from another rank | Hints sent by the routing rank, together with two other serving-side cuts: +5% (one sequence) and +16% (four) decode. On one long-context trace with a pruning mask and timely reads, perfect next-layer prediction could save at most ~17% of decode, so prediction is pluggable, not foundational | `predict` |
| Expert subsets (pruning masks applied at load and routing) | A mask keeping 144 of 288 experts per layer: 9.79 tok/s decode against 6.04 unmasked (eight sequences) | `experts` |
| Expert parallelism with weighted ownership | Ownership as data; a synthetic resident-model test shows outputs equal single-rank. Its full-model runs always use two ranks | `parallel-expert` |
| Lockstep batched decode | Eight sequences: 6.04 tok/s decode unmasked, against a profiled 312 ms/token for one; every sequence equal to its solo run | `sched-batch` |
| Two-batch pipelining | Opt-in; slower so far (3.77 against 4.46 tok/s batched with four sequences) | `sched-batch` (later) |
| Attention data-parallel by sequence, one merged expert call per layer | −5.4%, −6%, −8.4% and −18% span at 8, 10, 12 and 16 sequences (masked; the larger runs also change ownership); unmerged calls were slower. At 16 sequences, data parallelism kept a larger expert pool on the routing host, which otherwise had to shrink to fit | `parallel-data` |
| MTP speculative decoding, verification with rollback | Within one sequence, a two-token verify step costs ~1.65× a serial step for ~1.8 accepted tokens; MTP inside batches is not built yet | `spec-mtp` |
| Durable checkpoints, resume and forks | Restore then continue matches uninterrupted decode bitwise; children forked from a compatible shared-prefix checkpoint reuse its prefill | `checkpoint` |
| Chunk-overlapped prefill: the next chunk's attention runs while experts for the current chunk are computed elsewhere | −12.7% prefill on a long-context benchmark prompt, exact. The prototype's prefill computes every routed expert on every host and discards what it doesn't own (ownership only splits the SSD loads), so its prefill numbers don't reflect expert-parallel prefill | `sched-*` (prefill) |
| Fewer host syncs per layer (deferred attention syncs) | Opt-in and exact; its effect is unmeasured (the only test exercised an attention path the runs didn't use) | `backend-metal`, lanes |
| Replies received straight into the destination buffer | ~3% decode and prefill, measured together with vectorized reply handling | `transport-jaccl` |
| Native, in-place expert-pool bookkeeping | Updating the slot list in place instead of copying it per call: −2.5% decode, exact (one host only) | `experts` |
| Memory admission and pressure guards | Refuses configurations that don't fit; stops on swap growth | `resources` |
| Critical-path decode profiler | Per-rank attribution of compute, reads and waits | `observe` |

Where time goes there, for ranking. A single-sequence decode token in a long-context benchmark takes ~210 ms,
~4.95 ms per MoE layer. The parts below are averages over layers and don't add up to that total (they leave ~0.9
ms per layer unattributed): attention, dense work and routing on the routing rank (serial; ~1.9 ms on average, but
varying several-fold by layer type, from ~1.3 ms for most layers to ~4.9 ms for one); then two branches in
parallel, ~2.0 ms each on average; then ~0.15 ms of restore and combine. The local branch is the routing rank's
own expert call (~1.05 ms of host pool work, of which ~0.4 ms remains even when every expert hits, then ~0.9 ms
elapsed from the host's answer to the outputs). The peer branch is a 0.21 ms submit, the peer's expert call (~1.54
ms, the same pattern) and ~0.18 ms to receive and post. What is left unexplained after subtracting those is small;
it is a residual, not a measured network round trip. A ~1 ms stall on the routing rank and a ~0.5 ms start delay
on the peer are real, with causes unresolved. So the expert call is the cost: ~2 ms per layer on each host for
~0.15 ms of weight traffic, in host bookkeeping, the host–GPU handshake and small kernels. Token time tracks the
routing rank's expert-cache misses closely (correlation 0.86), although 84% of its expert calls miss nothing. The
slower branch changes from layer to layer, so shortening either branch alone gives about half the gain of
shortening both: an estimated 20% faster expert call saves ~8–9.5 ms per token on one host alone and ~20 ms on
both. Moving the local pool's bookkeeping to in-place updates, on the routing rank only, was 2.5% faster. Staging
the peer request inside the GPU graph shortened the local branch but sent the request ~0.7 ms per layer later: 15%
slower overall. Both GPUs sit near their lowest clock in decode. On one host, small kernels or gaps of about 2 ms
kept the clock at its minimum even at 99% busy, while sustained large matmuls reached ~1–1.55 GHz; the isolated
cost of the lower clock is unmeasured, and the peer's start delay doesn't depend on how long its GPU idled. The
cost of attention-internal host syncs is unmeasured. How cost grows with rows per forward isn't settled: one
profile went from 329 ms at one row to 722 ms at about three, with more expert misses. Width sweeps on each target
decide how much multi-row forwards (speculative verification, batching, data parallelism) pay.

### First targets

These are the first configuration rheon is tested on, not assumptions in its design:

| Target | Value |
| ---- | ---- |
| Model | GLM-5.3-Flash. 45 layers: 34 KDA linear attention, 11 DSA sparse MLA. mHC hyper-connections, first 3 layers dense, 42 MoE layers, 288 experts, top-8, sigmoid + bias routing (n_group 1), MTP head |
| Weights | MLX 4-bit affine, group 64. One expert is 14,155,776 B, stored as 9 tensor ranges; routed experts total ≈159.5 GiB |
| Hardware | Two Apple silicon hosts with unequal unified memory over Thunderbolt 5 RDMA, each with an internal SSD, one with a second SSD |
| Priorities | Single-sequence decode latency at long context, long prefill and prefix reuse first; small concurrent batches second |

## Design principles

1. **Architectures describe a plan; backends compile and run it.** A model crate never launches kernels. It
   emits a step plan of coarse blocks (attention, MoE, residual boundary), which are lowered to the backend's
   fused executables.
2. **Op families are opt-in traits, checked at compile time.** If a backend lacks an op a model needs, the
   build fails. Composite families have defaults built from primitive ones (`MoeBlock` = `MoeExperts` then
   `MoeCombine`), so a new backend works on day one and gets fast by overriding blocks with fused kernels.
   Primitive methods are required, so a backend can't claim a family it doesn't implement. Families live in
   `layers-*` crates, not in core ([Layer and model crates](#layer-and-model-crates)).
3. **Parallelism and offloading are plan passes, not model code.** Expert parallelism rewrites a MoE stage into
   dispatch → local experts ∥ remote exchange → combine. The combine restores per-pick outputs to pick order
   (see [Exactness](#exactness)). Pipeline parallelism splits the plan into ranges. Model crates know nothing
   about clusters.
4. **Storage tiers compose.** Expert and KV stores chain tiers (resident → SSD → remote peer) as combinator
   types, the way libp2p chains transports.
5. **Control plane and data plane are separate.** Builder, config and serving may allocate and use async. The
   per-token path is monomorphized code on dedicated threads, lock-free queues and GPU events.
6. **Exactness is a mode, not an afterthought.** Deterministic kernels behind a switch, with golden fixtures
   replayed on every backend.
7. **Capabilities, not configurations.** A feature is a type that states what it needs from the rest of the
   engine. The compiler checks a composition; runtime configuration only sizes it.
8. **Hardware is data.** Hosts, memory budgets, storage devices and links are described at runtime
   (`Topology`), and placement is computed or given from it. No code knows how many hosts there are or which one
   it runs on.

## Capabilities and composition

A capability is a crate exporting one or more types that plug into a slot of `Engine<…>` (backend, model,
expert store and its tiers, policy, predictor, transport, parallelism, KV, scheduler, speculation, exactness
mode, observer). Each states its structural requirements as trait bounds on the other slots, so a combination
that can't work doesn't compile. What depends on the actual model, hardware or configuration is checked when
the engine is built, and numerical promises are proven by fixtures, not by types:

| Capability | Compile time (trait bounds) | Build time (`build()`) |
| ---- | ---- | ---- |
| `ExpertParallel`: experts execute on the rank that owns them; activations travel | a transport (`T: Transport`) | placement covers every expert; each owner holds or streams its experts |
| `DataParallel`: sequences are assigned to ranks | a transport | placement of sequences. Standalone with replicated weights; with `ExpertParallel` also present, a rank merges its own rows and a peer's request into one expert call per layer when the rows are compatible and the request is ready |
| Remote expert tier: weights fetched from a peer's store | a transport, and a store with a remote tier | the peer holds the experts |
| `RouterLookahead` | an architecture that exposes a router proxy, and a store that accepts hints (`S: Hinted`) | |
| `spec::Mtp` | an architecture with an MTP head (`A: MtpHead`) whose state can roll back (`A::State: Checkpoint`) | the checkpoint has MTP head weights; draft length supported by the plan shapes |
| `checkpoint::Durable` | sequence state with a versioned codec (`A::State: Persist`); an in-memory `Checkpoint` isn't enough | the storage location is writable and its format version matches |
| `Exact` mode | the architecture is exact on this backend (`A: ExactOn<B>`), which its crate implements where `B` has the exact form of every family it uses: deterministic, and independent of batch width and composition | the plan's shapes are ones those kernels cover |
| `sched::Batch` with `spec::Mtp` | batched verification (`Verify` with row-to-sequence mapping and per-sequence draft lengths, Phase 5), or the serial verification fallback | |
| Any plan pass | the pass names its lowerer (`Pass<B>::Lower`), which joins the lowerer tuple, so a pass's lowerer is always registered | each generated plan is checked for coverage (every stage claimed by a lowerer) before its first submission; an unclaimed stage stays an error |

Rules:

- **Structure is checked by bounds.** Marker and capability traits carry the compile-time column;
  `#[diagnostic::on_unimplemented]` turns a failed bound into a message that names the missing capability. A
  bound only records that a crate claims a property; fixtures prove it.
- **Each documented invalid combination has a compile-fail test** (doctests with `compile_fail`, as Phase 0
  already does), and CI builds the supported combinations as a matrix.
- **Sizes and counts are runtime data.** The number of ranks, ownership weights, pool and cache sizes, storage
  devices, batch width and draft length come from configuration and the `Topology`, validated when the engine is
  built (for example, admission refuses a configuration that doesn't fit a host's memory budget).
- **Composition invariance.** Under a fixed model, expert mask and arithmetic contract, in exact mode, a
  capability that doesn't change the model's arithmetic (streaming, policies, prediction, transport, expert or
  data parallelism, batching, checkpointing) leaves every committed output unchanged: each sequence's emitted ids
  and target logits equal its solo run on the plain engine (one host, one sequence, resident or on-demand
  experts). Speculative decoding with greedy acceptance is held to the same rule, including the correction token
  and the state it continues from after a rejection, after EOS and after full acceptance. A masked engine is
  compared with the plain engine under the same mask.

## Dispatch boundaries

Everything is static by default:

| Piece | Mechanism |
| ---- | ---- |
| `Backend` | Generic parameter with associated types. No `dyn Backend` |
| Op families | Trait bounds on the backend, so fused overrides inline |
| `Architecture<B>` | Generic parameter that carries its quantization, set with `.with_model::<Glm5Next<Affine>>()` |
| Expert and KV tiers | Combinator types, e.g. `Then<Resident, Ssd<PhaseLfu, RouterLookahead>>` |
| Transport, parallelism, scheduler, speculation | Type parameters of `Engine<…>`. No boxing |
| Observer | Generic. `()` is the no-op implementation, so a disabled profiler compiles to nothing |
| Builder | Typestate. A missing required component is a compile error |

Rules:

- **The plan IR is an `enum`, interpreted by `match`.** That's a runtime branch but not trait-object dispatch,
  and plan passes need the IR to rewrite. Stages name the values they read and write, so dependencies and
  possible overlap follow from def-use. `StepPlan::validate` checks every rewrite, including each stage's
  operand kinds against its block's signature.
- **Lowering is statically bounded.** A generic lowerer can't recover `B: MoeBlock<Q>` from `Block::Moe`, so
  each architecture lowers its own blocks (`Architecture::lower`), with the op-family bounds on its impl.
  Blocks inserted by a pass (dispatch, exchange, combine) are lowered by that pass's crate: each `Pass<B>`
  names its lowerer (`Pass::Lower`), so composing passes composes their lowerers, and registering passes
  (`rheon_plan::lowerer`) checks at compile time that the lowerer fits the engine. Lowerers implement
  `Lower<B, S>` (the architecture through `lower::Arch`) and compose as tuples, sharing one `Bindings` table.
  Ownership decides everything: `lower::check` confirms that some lowerer owns every stage before anything is
  encoded, and each stage is lowered by the first lowerer that owns it.
- **The CPU reference backend has no trait objects either.** Its queued commands are a closed `enum`.
- **Replay is unproven.** A `MTLCommandBuffer` commits once, so replay means indirect command buffers or cheap
  re-encoding. Slots, KV positions and completion values still change every token. Phase 2 measures this
  before later phases rely on it.
- **The outward API stays object-safe.** The public `EngineApi` trait has no generic methods, so a later
  `rheon-dyn` crate can be a blanket `impl<E: EngineApi> DynEngine for E` plus `Box<dyn DynEngine>`, without
  changing any core crate. A `const _: Option<&dyn EngineApi> = None;` in core fails the build if that breaks.
- **No `dyn` in core, backend or tier traits.** Control-plane code (`rheon-serve`, config, error reporting) may
  use it.
- **Keep generic code thin.** Cold paths such as loading, validation and config parsing go in non-generic inner
  functions, so they compile once rather than per instantiation. Binaries name concrete engines with type
  aliases (`type Glm5Metal = Engine<Glm5Next<Affine>, metal::Backend, …>`).

## Crate layout

All crates are named `rheon-*`. The `rheon` facade re-exports them behind cargo features (`metal`, `glm5`,
`jaccl`, …).

| Layer | Crates | Notes |
| ---- | ---- | ---- |
| Core | `core` (dtypes, tensor descriptors, errors, block-level step IR and its value types, backend, store, sequence, architecture and capability traits), `plan` (plan passes only) | No heavy dependencies and no op families. The IR lives in core because `Architecture::plan` returns it |
| Backends | `backend-cpu` (reference and tests), `backend-metal` (objc2-metal, vendored MLX kernels plus our own fused kernels, `MTLSharedEvent`; see [Metal backend](#metal-backend)), `backend-cuda` (cudarc; Phase 6) | No `backend-mlx`: MLX's runtime stays out of rheon |
| Quantization | `quant-mlx` (affine, mxfp), `quant-gguf`, `quant-nvfp4` | |
| Weights | `weights-safetensors` (read or memory-mapped with memmap2), `weights-gguf`, `repack` (aligned expert records) | |
| Layers | `layers-base` (matrices, embedding, norms), `layers-attn` (GQA, MLA, DSA), `layers-ssm` (KDA, GDN, Mamba), `layers-ffn` (dense feed-forward), `layers-moe` (router variants, experts, combine), `layers-residual` (plain residuals, hyper-connections), `layers-mtp` | Op-family traits and their default compositions. See [Layer and model crates](#layer-and-model-crates) |
| Architectures | `arch-glm5`, `arch-qwen3`, `arch-nemotron-h`, … | One per model family. Depend only on `core`, `plan` and `layers-*` |
| Experts | `experts` (readers, the synchronous on-demand store, tier combinators, expert subsets; the store trait, `Slot` and `Lease` are in core), `experts-ssd` (pread pool over one or more devices, chunking, slots, pins), `cache-policy` (LRU, phase LFU, Least-Stale), `predict` (router lookahead, local or from another rank; previous token) | |
| Cluster | `topology` (hosts, memory budgets, storage devices, links; placement), `transport` (trait), `transport-jaccl` (adapter over `jaccl-rs`), `transport-tcp`, `transport-inproc` (emulated ranks for CPU tests, on `jaccl-rs`'s `fake` links where possible), `parallel-expert`, `parallel-data` (attention data-parallel by sequence), `parallel-pipeline`, `parallel-tensor` | Parallelism crates are plan passes |
| KV | `kv-contiguous`, `kv-paged`, `kv-quant`, `kv-spill` | Composable as tiers. Each implements `core`'s `RowCache`, which an architecture's state is generic over |
| Scheduling | `sched-single` (latency), `sched-batch` (lockstep and continuous batching, pipelining), `spec-mtp`, `spec-ngram` | |
| Cross-cutting | `checkpoint`, `resources` (memory admission, pressure guards), `observe` (tracing hooks, profiler), `conformance` (golden fixtures, reference runs), `py` (PyO3; later), `serve` | |
| Optional | `dyn` (runtime selection adapter) | Later, on demand |
| Facade | `rheon` | Cargo features only |

### Layer and model crates

A new model is a new `arch-*` crate plus any layer that doesn't exist yet. Core doesn't change for it unless the
model needs a new role in the plan (see [Step IR](#step-ir)).

| Crate | Holds | Depends on |
| ---- | ---- | ---- |
| `core` | What every engine needs: backends, buffers and completions, the plan and its values (`Routing`, `Picks`, `CombineOrder`), leases and stores, sequence state, `Architecture` | nothing in rheon |
| `layers-*` | Op-family traits (with `Backend` as supertrait), their default compositions, and the weight, state and shape descriptions they take. No kernels, no model names | `core`, and other `layers-*` for a family that spans them, without cycles |
| `backend-*` | Kernels: an implementation of each family it supports, for each quantization it supports | `core`; each `layers-*` and `quant-*` behind a cargo feature |
| `arch-*` | One model family: config, weight names, layer order, sequence state, lowering of its own blocks, and its arithmetic contract | `core`, `plan`, `layers-*`. Never a backend or a concrete quantization |
| Passes (`parallel-*`) | A rewrite of the plan and the lowering of the blocks it inserts | `core`, `plan`, and the `layers-*` whose families it calls |

- **A backend opts in per family and format.** `backend-metal` implements `layers-moe`'s traits for `Affine` when
  both its `moe` and `quant-mlx` features are on. An architecture's impl names the families it needs as bounds, so
  a missing one is a compile error.
- **The model carries its quantization.** `Glm5<Q>` implements `Architecture<B>` with `type Quant = Q`, where
  `B: MoeBlock<Q>` and so on. A pass has no format of its own: registering it with an architecture builds its
  lowerer for `A::Quant`, and the lowerer must say that it takes that format (`Takes<Q>`), so the two can't
  disagree, even on a backend that supports several formats. A compile-fail test covers a pass that always lowers
  another format.
- **Exactness is claimed by the model.** Each `layers-*` crate has an exact form of its family (a marker that the
  implementation is deterministic and independent of batch width). `arch-glm5` implements `ExactOn<B>` for
  `Glm5<Q>` where `B` has those. Neither the backend nor the layer crate names the model, and Rust's orphan rules
  allow it. Fixtures still prove it.
- **A backend never names a model.** A fused kernel that one model needs is an override of a family's default
  method. If it spans families, the composite trait lives in one of their `layers-*` crates, with a default built
  from the parts.
- **Values stay in core.** `Routing`, `Picks` and `CombineOrder` are what plan stages pass to each other, so they
  stay; `MoeExperts`, `MoeCombine`, `MoeBlock` and `PickRows` are in `layers-moe`.
- **The MoE family handles many rows.** A route is a list of rows, each with its own picks, and `Picks` names them
  by row and position. `MoeExperts` takes, per expert, its lease and the picks it serves (an expert may serve
  several rows), plus the layer's `ExpertParams` (element type, sizes, activation and its clamp), which expert
  parallelism carries through its rewrite. `PickRows` identifies each result by row and pick position. Every
  `MoeBlock`, fused or not, starts with `check_block`: one input and output row per route row, and each pick served
  once by the expert the route names. `Picks` carries the route's row count, so a pass that splits the block checks
  its input rows too.
- **Exactness stays with the model.** Where orders or roundings differ between models, the family takes them as
  a value (as `CombineOrder` does), and the architecture supplies it.

**Residuals (`layers-residual`).** The streams between layers are one activation value, whatever its shape: one
stream for a plain residual, several for hyper-connections. Each sublayer of a model has its own residual, and the
architecture numbers its sublayers. (GLM-5 has two per layer: attention, then feed-forward or MoE.) The family has
four operations:

- `enter(sublayer)`: reads the streams; returns that sublayer's normalized input and its mix;
- `exit`: writes a sublayer's output back into the streams, using that sublayer's mix;
- `step(next)`: an `exit` with the previous sublayer's mix, then `enter(next)` with the next sublayer's weights. A
  backend overrides it with a fused kernel; the default runs the two;
- `merge`: the streams' ordered sum or mean, then a norm whose weights the architecture selects: the row that an
  output head reads.

A mix is a unit value for a plain residual, or device buffers for hyper-connections (the write-back weights and the
matrix that mixes the streams). A fused `step` gives the same bits as `exit` then `enter`, including every
intermediate rounding. A fifth operation, `start`, fans an embedding out into the streams.

The kind of residual is a type parameter: `Residual<K>: Backend`, where `K` is `Plain` or `HyperConnections` and names
its sublayer weights and its settings (number of streams, epsilons, balancing rounds). An architecture names the one
it needs as a bound.

For `HyperConnections`, with `S` streams, width `D`, `norm_eps` and a separate `hc_eps`:

- *Split.* RMS-normalize a row's `S·D` values without weights (`norm_eps`) and project them to `(2 + S)·S` mixes, each
  part scaled and offset. `pre = sigmoid + hc_eps`; `post = 2·sigmoid`; `comb = row softmax + hc_eps`. Then divide
  `comb` by `column sum + hc_eps` once, followed by `max(rounds - 1, 0)` pairs of a row and a column division, each by
  `sum + hc_eps`.
- *Input.* `T(Σ pre[s] · stream[s])`, then the sublayer's RMSNorm. The order of the sum is the exact form's contract.
- *Write-back.* From the old streams: `T(T(T(post[s]) · output) + T(Σ_t T(comb[t][s]) · stream[t]))`.
- *Merge.* `T(Σ stream[s] · (1/S))`, the sum in stream order, then the selected RMSNorm.

### Layer families

What the first architecture needs beyond MoE and residuals. Formats and kernels for the Metal backend, other
checkpoint layouts, paged caches and stage fusion come later.

**Element types.** `T` is the activation type: `bf16` or `f32`. `T(…)` marks a rounding to it, part of the family's
contract; everything else is `f32`. A matrix product accumulates in `f32` and rounds each output once. A weighted
RMSNorm is `T(weight · T(x · inverse RMS))`; a family that keeps one in `f32` says so. The CPU backend
implements both types, the existing MoE kernels included, with the same rounding points. It doesn't copy a GPU kernel's
reduction order or its `exp`, which aren't portable, so it matches a GPU within per-op tolerances
([Exactness](#exactness)). Bit equality is proven between a backend and its reference on the same device.

**Weights (`layers-base`, `core`).**

- `core::TensorSource` finds a host `TensorView` by name; a checkpoint implements it. `Backend::upload(&TensorView)`
  returns an owned buffer that is ready, so the source may drop.
- `QuantFormat` gains `Tensors<'a>`: one host matrix `[out, in]` in that format, which can be narrowed to a range of
  rows. `QuantFormat` is a value: it resolves a name to `Tensors`, including a checkpoint's
  per-tensor exceptions (another bit width, or unquantized). The architecture selects and slices; `Linear<Q>::matrix`
  prepares a `Matrix` from the result. `Dense` is built first.
- `Linear<Q>` computes `x · Wᵀ` (`matmul`) and `x · W` (`matmul_transposed`), each row of `x` on its own. See
  [Product arithmetic](#product-arithmetic) for what decides a row's bits.
  `Embedding<Q>` looks rows up in a `Matrix`. `Add` and `RmsNorm` are families of their own.
- Which projections a backend stacks into one kernel call is its business: a family passes all its matrices.

**SwiGLU (`layers-ffn`).** `SwigluParams` is today's `ExpertParams`, moved here and reused by `layers-moe`.
`FeedForward<Q>: Linear<Q>` is the dense layers and the shared experts. With a limit, rounded to `T`: the gate is capped
at it and `up` kept between its negative and itself. Then `T(silu(gate))`, computed in `f32`, times `up` in `T`, then
`down`. A configured limit of zero means none.

**Router (`layers-moe`).** `MoeRouter: Backend` writes a route buffer. In `f32`: scores are `sigmoid(W · x)`; the top `k`
by `score + bias` are picked, ties to the lower id; weights are the unbiased scores of the picks, divided by
`sum + 1e-20` if the architecture normalizes them and `k > 1`, times its scale. `read` returns the host `Routing`, and
needs the batch that wrote the buffer to have completed.

**Router boundary.** The router's lowering binds its value to the route buffer. `encode_segmented` ends a segment after
each router. Its callback waits for the segment, and only if that succeeds has the architecture read the buffer and
bind the host route in its place, so the `Moe` lowering that follows requests experts from a real route. A failed
wait, read or bind is the callback's error and poisons the step, as today. The expert store is given to the model,
so a pass can share its slots and budget.

**Sequence state in lowering (`core`).** A sublayer reads committed state and writes the staged step's buffers, and ops
take outputs as `&mut`. `LowerCx::sequences` becomes `StepSequences`, whose order lowering can't change, and
`StepSequences::layers(i)` returns `SequenceState::Layer<'_>` for each sequence: that layer's committed buffers as `&`
and its staged ones as `&mut`. The state defines that view; lowering never gets `&mut Pending`, so two sequences' staged
steps can't be swapped. Buffers are never written once their step publishes (`finish` refuses a step whose buffers
someone can still write), so checkpoints and forks share them. A checkpoint is accepted only by states of its own model.
`LowerCx::shape()` says what the step does, and lowering can't change it; arithmetic may depend on it, but never on how
many sequences share the step.
A step that completes a block begun earlier reads the old rows and writes a new pooled one.

**Cache rows (`layers-attn`).** Attention reads its keys as a list of row ranges, `CacheRows { buffer, start, rows }`,
oldest first, and writes the step's rows into one buffer of the staged step. Truncation shortens the list. How rows are kept, and
moved, is the cache's business: [Piece 6](#piece-6-kv-contiguous).

**Latent attention (`layers-attn`).** `LatentAttention<Q>: Linear<Q>`: MLA without positions, whose keys and values are
one latent of width `R`. A row's query goes down (`q_a`), through an RMSNorm and up (`q_b`) to `H` heads of `N`, then by
the per-head key matrix into latent space. Its latent is the RMSNorm of `kv_a · x`. The step's latents join the cache
first; the row at zero-based position `i` then reads the first `n = i + 1` keys, or the sparse choice. The scale is
`N^-1/2`, and the result goes through the per-head value matrix and the output projection. A step holds the rows of
several sequences, each with its own cache.

Rounding differs by path, so the architecture passes it per dispatched chunk, for all of the chunk's rows: `Once`
(softmax and sum in `f32`, one `T` at the end) or `Staged` (`T(T(T(scale) · q) · key)` scores, `T(softmax)` weights,
`T(weights · keys)`). A prompt chunk that crosses `topk` takes one mode even for its dense rows. Which path takes which
mode is the architecture's contract, and fixtures cover a crossing chunk and the dense path.

`Option<PooledIndex>` makes it sparse (DSA) for rows with `n > topk`, over blocks of `p` positions:

- Each position stores an index key, `T(LayerNorm)` with `eps` `1e-6`, and a gate. A completed block's pooled key, in
  `T`, is the softmax over the block (gate plus a learned offset per position) of its index keys, computed in `f32`.
- The row's index query is `T(iq · RmsNorm(q_a · x))`; its head weights are
  `T(T(iw · x) · T((index heads · index dim)^-1/2))`.
  A block's score is `Σ_h T(w_h · relu(T(q_h · pooled)))`, in an order that is part of the
  contract. Heads are added in lanes, 8 (or all, if fewer) under 32 heads and 32 from there: lane `l` adds heads `l`, `l + 8` (or 32)
  and so on, and every partial sum is rounded to `T`. Then 8 lanes are added one after another, rounded each time, and 32 as one sum in `f32`,
  neighbours first, rounded once. `relu` keeps NaN.
- The row reads the best `topk / p` of its `⌊n / p⌋` complete blocks, plus the unfinished tail of `n mod p` positions
  when configured.
- A better block has a higher score, and the lower block wins a tie. Both zeros are equal, and NaN is worse than every number. The
  chosen keys are read best block first, each block's positions ascending, then the tail. MLX's `argpartition` gives this order on the GPU
  tested: it sorts negated scores, and equal ones keep their order.

**Delta attention (`layers-ssm`).** `DeltaAttention<Q>: Linear<Q>`: KDA. Per sequence, starting at zero: a window of the
last `taps - 1` projected rows, in `T`, and an `[H, value, key]` state in `f32`. For each row, in sequence order:

- Project to `q`, `k`, `v`, two low-rank inputs (`f_a`, `g_a`) and `b`. A causal depthwise convolution over the window
  sums in `f32` in tap order, then `T(silu)`.
- `q` and `k` are divided by their length: `k = T(k · r)` and `q = T((q · r) · D^-1/2)`, for `r = (Σ x² + 1e-6)^-1/2`. A reference
  may compute the same with an RMS norm, in prompt chunks for example. That isn't declared yet.
- `g = exp(bound · sigmoid(A · (T(f_b · f_a) + bias)))` stays in `f32`, one value per head and key position.
  `beta = T(sigmoid(b))`, one value per head.
- `state ·= g` along the key axis; `error = (v - state · k) · beta`; `state += error ⊗ k`; `y = T(state · q)`.
- The output is `T(RmsNorm(y) · sigmoid(T(g_b · g_a)))`, then the output projection. Here the weighted norm is `f32`
  throughout: `weight · (y · inverse RMS)`.

A rejected draft replays from the checkpoint (`Commit::Replay`).

**Quantized weights on the CPU (`quant-mlx`, `backend-cpu`).** `Linear<Affine>` uses the same `Matrix` type as `Dense`,
so a family built from matrices has one implementation, generic over `Q` where the backend's matrix is that type. A
checkpoint may mix the two. Quantized values stay packed in memory.

- *Product.* `T(Σ_groups (scale · Σ q·x + bias · Σ x))`, everything in `f32`, rounded once.
- *Transposed product.* `T(Σ_rows x · (scale · q + bias))`, in `f32`.
- *Embedding.* An element is `E(fma(scale, q, bias))`, then rounded to `T`: an `f32` fused multiply-add, then a rounding
  to `E`, the scales' type, or `f32` if that is `f16`.
- The CPU reference is matched within tolerance, so it doesn't fix the order of the sums. Exact mode has to: the order
  decides the final bits of a value next to a tie.
- A GPU may round the dequantized weights to the product's promoted type before it accumulates many rows at once, and
  that changes the results. [Product arithmetic](#product-arithmetic) says how that is declared.
- *Evidence.* MLX 0.32.4 on the one GPU tested. Embeddings: equal on every element, halfway points included. Products,
  4-bit in groups of 64, four shapes up to 64 × 512: of one `bf16` row, in both directions, equal once rounded; of 32
  rows, forward only, equal with the weights rounded to `bf16` first and sums in `f64` (one of 3,328 values differs with
  sums in `f32`), and about 60% equal with the weights unrounded. [Measured switches](#product-arithmetic) covers more rows, sizes and
  kinds of product.

`Affine` reads a config's quantization block: a default of bits and group size, per-matrix entries, and `false` for a
matrix left unquantized. Modes other than `affine`, and bits or groups the format doesn't read, are errors that name the
entry. Resolving a matrix checks the descriptors of its tensors and reads no values.

#### Product arithmetic

Two separate things decide the bits of a product's row:

- *Weight arithmetic*: whether each weight is rounded before it is used, and to which type. The type is the product's own,
  after its operands are promoted: with `bf16` scales and `f32` activations it is `f32`. An embedding is a lookup with a
  contract of its own, so the two rules agree only when the types do.
- *Reduction*: how the terms are grouped and added, which includes whether scale and bias are factored out of a group,
  and whether partial sums are rounded, as where a product is split.

The CPU reference fixes the first and matches the second within tolerance. Exact replay needs both, and a row is
independent of the others in its call only once both are fixed. Dense products, such as the router's and the
hyper-connections', have no weight arithmetic but need their reduction fixed too.

**Declared per logical product and chunk.** A logical chunk is consecutive rows of one sequence that the architecture
treats as one: a prompt chunk, or a single decoded or verified row. The architecture resolves the arithmetic of each
distinct logical product of a chunk on its own: a stacked gate and up, its down, each MLA projection as that path
applies it, each per-head map in its direction, the head for the rows it projects. Products share a choice only where
their equivalence is established. Batching sequences, or moving work to another rank, keeps each chunk's choices. A
backend may use any kernel that gives the declared bits, and one it lacks is an unsupported operation, never a
substitute.

**Experts.** A reference may choose an expert product's arithmetic from the whole gather: whether the pairs are sorted,
how many there are per expert, and the eligibility of gate, up and down separately. The choices are resolved against the
intact logical chunk, before anything is partitioned, and each expert's rows keep a reference to them through every
split. Running a chunk in several physical steps is valid only where that context is already known.

**Recorded, not derived.** The rules are data: a versioned profile of the reference that produced a capture, independent
of the device that runs. A run in exact mode uses the recorded profile; a product it doesn't cover is unsupported there.
A baseline run may use the unrounded weights for it. Runs with different profiles are different settings.

**On the CPU.** `quant-mlx` has the rounded products in both directions, for matrices with `bf16` scales and `bf16` rows. They
take every layout the crate reads. GPU fixtures cover groups of 64, within the CPU's tolerance: forward and gathered at 4
bits, transposed at 4 and 8.

**Measured switches.** MLX 0.32.4 on one M4 Max: random tables, groups of 64, `bf16`. At least 99.7% of `bf16` values
equal exact sums with the weights that this table names. With the other weights, 50–67% do.

| Product | Weights are rounded from | Measured on |
| ---- | ---- | ---- |
| Forward, both widths ≤ 2048 | 13 rows | two per-head shapes, 4-bit |
| Forward, both ≤ 4096, one > 2048 | 15 rows | eight shapes at 4 bits, three at 8 |
| Forward, a width > 4096 | 13 rows | seven shapes, 4-bit |
| Transposed | 4 rows | six shapes and two per-head at 4 bits, one at 8 |
| Gathered, one row a pick, sorted | 4 picks per stacked expert | stacks of 4 and 8, 4-bit |
| Gathered, one row a pick, unsorted | never, up to 64 picks | the same |
| Gathered, several rows an expert | the forward limits | the same |

- Forward products were compared on their first 512 outputs. "Unsorted" means that the call said so; the picks were the
  same, in order.
- MLX's code also asks for 16 sorted picks in all. The stacks measured can't tell that limit from the other.
- MLX splits some forward products of many rows along their inputs, where its formula says. Forward calls of 2 to 12 rows
  also add in another order than one row. Each changes under 0.1% of `bf16` values, and the weights stay the same.
- One exception to the table: transposed calls under 4 rows, with at least 1024 inputs. They match neither kind of weight
  as a single sum. MLX adds them in 8 parts up to 8192 inputs, and in 32 above, and rounds each part to `bf16`. How it adds
  the parts depends on the shape. GLM-5 has no such product.

Not measured: other chips, other group sizes, real weights.

**Carrying the choice.** This covers weight arithmetic only. Reductions stay within the CPU's tolerance.

- `core` gets `WeightArithmetic { Stored, Rounded }`. `Rounded` rounds each weight to the product's type before using it.
  An unquantized matrix gives the same product either way.
- `Linear::matmul` and `matmul_transposed` take one, for all rows of the call.
- A family with several products takes one for each: `SwigluWeights<WeightArithmetic>`, since that struct is generic, and
  new `LatentArithmetic` and `DeltaArithmetic`.
- `core` gets `RecordArithmetic`: a choice for each matrix of a record, in the record's order. Core still doesn't know
  what the matrices mean. The blocks that run routed experts (`Moe`, `MoeLocal`, `Exchange`) hold one, and `moe_experts`
  and `moe_block` take it for all picks of the call. `FeedForward` holds one too, for gate, up and down. `MoeShared` holds
  both, the routed and the shared: they can differ, as in a 17-row chunk under the gather limit.
- A backend that can't do what is asked fails when the product is encoded. On the CPU that is `Rounded` with a quantized
  matrix, where the scales or the rows aren't `bf16`.

**Choices are made before work is split or fused.** GLM-5's `plan` knows the step's shape, so it puts the choices for the
intact chunk in those blocks. A pass that splits or fuses a block copies them, and each rank uses them as they are. No pick
carries anything, and a pass's lowerer needs nothing new.

**A plan and its model agree.** Attention takes its choices from the model, and other blocks from the plan. `Lower::accepts`
and `Architecture::accepts` check a plan before anything is encoded. GLM-5 compares every choice in the plan, also in blocks
that passes put there, with its own. A plan whose choices differ is an error, whether it was made with other limits or
lost a choice. Other limits that choose the same for its shape pass.

**The limits.** `ProductLimits`, in `arch-glm5`, holds the table as data: the row limits by width, the transposed
limit, and for gathers the picks from which the reference sorts and the pick limits. It answers `forward(rows, [out, in])`,
`transposed(rows)` and `experts(picks, experts)`; the stack's size is the model's number of experts
(for pruned checkpoints, see [Pruned models](#pruned-models)). `Config` has an
`Option` of it, outside what a checkpoint's config says. `None` is the baseline: `Stored` everywhere, which is today's
behaviour.

Limits apply only to what was measured, and `Glm5::load` checks that:

- It takes a `Coverage`: the layouts measured for each kind of product, forward, transposed and gathered. With limits, every quantized
  matrix must have a layout covered for each kind it is used in, and the activations must be `bf16`. So 8-bit matrices
  pass as forward ones, and are refused as routed experts until a gather of them is measured. Unquantized matrices always
  pass.
- Products that the reference stacks (delta attention's inputs; gate and up) must share a layout. Then one choice, made
  for the stack's size, serves them all.
- A reference that stacks its slots instead of a layer's experts can give two ranks different choices for the same chunk.
  No limits describe that, so it isn't covered.

**How GLM-5 chooses.**

- Decode, verify, and prompt chunks of up to 16 rows use `Stored`: the reference gives each row its one-row bits.
- In a longer chunk, each product asks the limits with the chunk's rows. Key maps are transposed and value maps forward.
  The shared expert asks as a dense feed-forward layer does. Routed experts ask with how many picks there are, which is
  all that matters.
- `Choices::new(config, shape)` gives a named choice for each logical product of a step. `plan` and `lower` read them from
  there. Attention layers pass the ranks of their weights, which the config doesn't say.
- A chunk of over 16 rows has to be accepted whole. Running part of it again after a checkpoint is another chunk, so it may
  give other bits. The reference only ever keeps part of a step of up to 16 rows. This isn't checked.
- The head asks with the rows that the reference projects. After a prompt that is the last row, so `Stored`.

One choice per product is enough for a step, which holds one prompt chunk or rows that are chunks of their own. A step
that runs several prompt chunks at once has to choose for each, and run products that differ in separate calls.

**Tests.**

- *Choices.* Checked by name for every logical product at 16 and 17 rows, at and next to each limit, and with limits that
  round only up to one width, so that each product must ask with its own sizes. `plan`'s blocks are checked against them.
- *Products.* Checked against the GPU fixtures within the CPU's tolerance. At least one output of each fixture is further
  from the other choice than that tolerance, so the wrong choice fails.
- *Families.* Both rounded products add in the order that the CPU uses for an unquantized matrix. So rounding one matrix of a
  layer has to equal replacing it by an unquantized copy of its rounded weights, and has to change the output.
- *Model.* The same for each stack, and for one projection of every expert, at 17 rows; at 16 the copies change the logits.
  The index's matrices only choose keys, so the family tests check those instead.
- *Expert parallelism.* A step of 4-bit experts over the limit, whose two parts are under it, gives the same bits split and
  unsplit, and with copies of the rounded weights. If either part loses the choice, the result changes.
- *Plans.* A plan whose choices differ, from other limits or because one was lost, is refused before anything is encoded.
- *Load.* A layout that isn't covered for its kind of product, `f32` activations, and stacked products with two layouts are
  errors. All of them load without limits.

No pass fuses shared experts yet. One that does needs a test of fused against unfused with the two choices different.

**Deferred.** Declared reductions, which exact replay also needs, and reading limits from a capture.

**Expert catalog and records (`core`).** A `Lease` is one buffer, so an expert is one record.

- `QuantFormat::Layout` describes how a matrix is stored, without data: an element type for `Dense`; bits, group size and
  the scales' type for `Affine`, or `Dense`. `Layout::parts(rows, cols)` lists its tensors' descriptors, in order.
- `RecordLayout<L>` is a list of matrices, each with its rows, columns and layout. A record is all their tensors, in
  order, with the checkpoint's bytes unchanged, each starting at a multiple of 16 bytes. It gives each tensor's range
  and the record's size, from checked arithmetic. The alignment of records in a repacked file and of a backend's
  allocations are separate. Core doesn't know what the matrices mean: `layers-moe` reads a SwiGLU's record as gate, up
  and down.
- `ExpertCatalog<Q>` holds one `RecordLayout` per layer and, for each expert, its tensors' names. It is built from
  descriptors alone, before any store or model exists, and checks the dtype and shape of every tensor of every expert: a
  layer whose experts differ, or a matrix on its side, is refused.
- The store's reader, the model and expert parallelism share one catalog. `Architecture::experts()` returns it, `None` by
  default. `rheon_plan::lowerer(&passes, &model)` borrows both, and `Pass::lowerer::<Q>(experts)` gets that view: passes
  that need none ignore it and tuples forward it. `MoeExperts` and `MoeBlock` take the layer's `RecordLayout` beside
  `SwigluParams`. `request` and `MoeCombine` don't depend on the format.

**On-demand experts (`experts`).** `Reader: Send + Sync` gives an expert's tensors and where they go in its record; it
doesn't depend on the format once a catalog is built. `SourceReader` takes them from a `TensorSource` (a mapped
checkpoint), by the catalog's names. `OnDemand<B, R>` is an `ExpertStore` over a fixed number
of slots, each as large as the largest record.

- Under one lock, a request pins every match that is resident **or loading**, reserves a slot for each distinct miss
  (free, or the least recently used that isn't busy), and makes leases in the order of the ids, repeated ids included.
  If a miss gets no slot it fails with `Error::Pinned` and gives up what it reserved.
- Reads happen after the lock is released, by the request that reserved the slot. Others get leases that wait on that
  load's completion, so nothing needs a wakeup protocol.
- A fill must write every part of the record exactly; a short or failed read fails the load's completion. The request
  still succeeds, and its readers see the failure. A failed slot serves no one, stays pinned while a lease or command
  holds it, and can be loaded again once none does. A retry meanwhile uses another slot or fails with `Error::Pinned`.
- A slot may be larger than its record, so families check each tensor's range, not the buffer's length.

`DeviceBuffer::Writer` gets `write(offset, bytes)`, bounds-checked. It serves copying readers; a direct read from storage
needs a destination that the backend owns until the read completes, which comes later.

**Loading GLM-5.** `rheon_arch_glm5::catalog(config, format, source)` builds the catalog. One source, behind an `Arc`,
serves the model and the reader. `Glm5::load` takes it, and the store, and
doesn't read experts. Stacked experts, other checkpoint layouts, repacked records and asynchronous reads come later. The
first comparison is a short text-only run, from token ids to logits, with enough slots for the experts of one routed
request and few enough that experts are evicted and reloaded.

**GLM-5 (`arch-glm5`).** Two sublayers per layer (attention, then feed-forward or MoE), each with its own
`HyperConnections`; attention is delta or latent by layer. `Glm5<B, Q, S, C>` holds the weights, an expert store `S` and the settings of its caches.
`State<B, C>` holds each layer's window and state, or its caches, of kind `C: RowCache<B>`. Weight names are the first checkpoint layout's.
Routes carry `CombineOrder::ExpertId`. The draft blocks come with Phase 5.

## Core traits (sketch)

In `rheon-core`, except the MoE op families, which are in `layers-moe` (signatures abridged):

```rust
pub trait Backend: Send + Sync + Sized + 'static {
    type Buffer: DeviceBuffer; // handle; contents touched when batches run
    type Queue: Queue<Self>;
    type Batch: Batch<Self>;
    type Completion: Completion; // one-shot, resolves Ok or Err
    type Signal: Signal; // single producer of a host completion
    fn alloc(&self, desc: &TensorDesc) -> Result<Self::Buffer>;
    fn new_queue(&self) -> Result<Self::Queue>;
    fn host_completion(&self) -> Result<(Self::Signal, Self::Completion)>;
}

pub trait Queue<B: Backend> {
    fn batch(&self) -> B::Batch;
    fn commit(&self, batch: B::Batch) -> B::Completion; // never blocks
}

pub trait DeviceBuffer {
    type Writer; // write access, created only from `&mut`
    fn byte_len(&self) -> usize;
    fn writer(&mut self) -> Self::Writer;
    fn in_use(&self) -> bool; // a writer or an unfinished encoded command still references the memory
}

pub trait Batch<B: Backend> {
    fn id(&self) -> BatchId; // backend-assigned; a `Step` checks it at submission
    fn wait(&mut self, c: &B::Completion); // later commands wait; failure propagates
    fn retain(&mut self, lease: Lease<B>); // pinned until this batch completes
}

/// Op families (in `layers-moe`); outputs are `&mut`, so a leased (shared) expert buffer is never an output.
pub struct ExpertRows<B: Backend> { lease: Lease<B>, picks: Vec<PickId> } // the (row, position) picks it serves

pub trait MoeExperts<Q: QuantFormat>: Backend { // out row i = the i-th pick, counting through `experts` in order
    fn moe_experts(&self, batch: &mut Self::Batch, params: &SwigluParams, record: &RecordLayout<Q::Layout>,
                   x: &Self::Buffer, experts: Vec<ExpertRows<Self>>, out: &mut Self::Buffer) -> Result<()>;
}
pub trait MoeCombine: Backend { // per row, restore to pick order, then combine in the order `route` carries
    fn moe_combine(&self, batch: &mut Self::Batch, params: &SwigluParams, route: &Routing,
                   parts: &[PickRows<'_, Self>], out: &mut Self::Buffer) -> Result<()>;
}
/// Composite family; the default is experts into scratch, then combine. Backends override with fused kernels.
pub trait MoeBlock<Q: QuantFormat>: MoeExperts<Q> + MoeCombine {
    fn moe_block(&self, batch: &mut Self::Batch, params: &SwigluParams, record: &RecordLayout<Q::Layout>,
                 x: &Self::Buffer, route: &Routing, experts: Vec<ExpertRows<Self>>,
                 out: &mut Self::Buffer) -> Result<()> { /* default */ }
}

pub trait Architecture<B: Backend>: Sized {
    type Config: DeserializeOwned;
    type State: SequenceState;
    type Quant: QuantFormat;
    fn experts(&self) -> Option<&ExpertCatalog<Self::Quant>> { None }
    fn plan(cfg: &Self::Config, shape: StepShape, ctx: &mut PlanCtx<'_, B>) -> Result<StepPlan<B>>;
    fn owns(&self, block: &Block) -> bool;
    fn lower(&self, stage: &Stage, cx: &mut LowerCx<'_, B, Self::State>) -> Result<()>; // owned blocks only
}

pub trait ExpertStore<B: Backend>: Send + Sync {
    fn request(&self, layer: u16, ids: &[u16], prio: Priority) -> Result<Vec<Lease<B>>>; // pinned
}
/// Capability traits (`rheon_core::capability`): `Hinted` (a store that takes prefetch hints), `MtpHead`,
/// `Persist` (durable checkpoints) and, on an architecture, `ExactOn<B>`.
pub trait Hinted<B: Backend>: ExpertStore<B> {
    fn hint(&self, layer: u16, ids: &[u16]); // predictions, low priority
}

/// Outward API: object-safe, no generic methods. One sequence.
pub trait EngineApi: Send {
    fn prefill(&mut self, tokens: &[TokenId]) -> Result<()>;
    fn decode(&mut self) -> Result<TokenId>;
    fn reset(&mut self);
}
```

**Combine order is the architecture's.** `MoeCombine` rounds each weighted output to `T` and adds in `T`, in the order
the route carries:
`Routing::order` is a `CombineOrder` (expert-id order, the default and GLM-5's, or pick order) that the
architecture sets when it produces the route, so another architecture's exact contract can use the same op
family.

### Completion points

Lanes are joined by `Completion`s. Each one has exactly one producer: a committed batch or a host `Signal`
(I/O, network). Completions are only created together with their producer, so every completion resolves. It
resolves once. Failure propagates to every batch that waits on it: the batch skips its remaining commands,
leaves their outputs untouched, and fails with the same cause. A `Signal` dropped without resolving fails its
completion with `Error::Abandoned`. Independent producers never share a completion, so a read that finishes
early can't satisfy the wait for one still in flight. Committing never blocks, so a batch may wait on work
submitted later.

Mappings:

- **Metal:** an event value can only say "go", not "skip", so failure needs its own path:
  - Each in-flight completion gets its own `MTLSharedEvent` from a pool, not a value on a shared counter, so a
    ready demand read is never held behind an older unfinished prefetch.
  - Each completion has a failure word in shared memory, written before the event is signalled. Producers
    signal on failure too, so no waiter is left blocked.
  - Dependent work is predicated: commands of a batch that waits on completions first check those failure
    words and write nothing if any is set, then propagate the failure into their own completion's word.
  - Edges from host producers (I/O, network) may instead gate submission: the host sequencer commits the
    dependent command buffer only once the host completion has resolved successfully, and fails it otherwise.

  Phase 3 tests that a failed read leaves the layer output untouched and resolves every waiter.
- **CUDA:** `cudaEventRecord` captures a stream position, so host-signalled completions need their own
  mapping (for example stream memory operations on a host-written flag), with the same failure word.
- **CPU:** each queue runs its batches on a worker thread, and completions are condvar latches. A panicking
  command fails its batch and the worker keeps running. Queued batches hold their completion's `Signal`, so a
  stopped queue fails them instead of leaving them unresolved.

### Expert slots and leases

- **Slot.** Holds one expert's buffer, which it allocates itself, so no writer to it exists outside the slot.
  A store keeps exactly one `Arc<Slot>` per slot. Every fill and every lease holds another. `Slot::assign`
  needs the store's `Arc` to be the only one, and the buffer not to be in use (`DeviceBuffer::in_use`) by a
  writer or any encoded command that hasn't finished. So a slot is never reassigned while a load still
  writes it or any reader still uses it, including a command that read the buffer through a lease that has
  since been dropped. A late write can't land in a newer expert.
- **Fill.** `Slot::assign` returns the in-flight load: the only write access to the slot (a
  `DeviceBuffer::Writer`, which can only be created from `&mut`). `assign` creates the load's completion
  itself, so readers always wait on the load that writes the slot. Finishing the fill resolves that
  completion. Dropping it unfinished fails the load with `Error::Abandoned`. Either way it unpins first.
- **In flight is not resident.** A lookup that finds a slot still loading gets a lease that waits on the load's
  completion; it isn't a hit. A slot counts as resident (to lookups, policies and health reports) only once its
  load has succeeded. A failed load removes the key, so the next request for that expert starts a new load,
  while leases already taken keep observing the failure. The slot's memory is reused only once no lease or
  queued command references it. `Slot::status` reports free, loading, resident or failed, and stores find a
  slot with `Slot::serving`, which skips failed loads.
- **Lease.** `ExpertStore::request` returns leases, pinned from the moment of the request, so picks in one
  request each get their own slot and nothing goes stale between request and use. The buffer is exposed
  read-only and borrowed from the lease. Backends must not offer a public way to clone buffer handles (the
  CPU `Buffer` isn't `Clone`; a compile-fail doctest checks it). Ops take outputs as `&mut`, so a leased
  buffer can never be an output.
- **Memory reuse.** The `in_use` rule applies to every owner that recycles memory: expert slots now, KV page
  pools later. A Metal backend tracks in-flight uses per buffer and clears them from command-buffer
  completion handlers.
- **Retention.** Dropping an unsubmitted lease unpins the slot. Submitted work moves its leases into the batch
  (into an op, or `Batch::retain`). The batch drops them after its last command, before its completion
  resolves, so a slot stays pinned until its last reader finishes.
- **Failed reads.** Each lease carries its load's completion. A failed read fails every batch that waits on
  it, and those batches still release their leases.

This is the prototype's slot-lifetime rule, enforced by ownership. Handles that a backend aliases
internally while encoding are retained until the batch completes.

### Step IR

The step IR (`rheon_core::ir`) lives in core because `Architecture::plan` returns it. A `StepPlan<B>` is built
for one `StepShape` (prefill chunk, decode batch or speculative verify). It holds stages (block + lane), and
each stage lists the `ValueId`s it reads and writes. The block types are embed, residual enter, step, exit and
merge, attention, feed-forward, router, MoE, dispatch, local experts, exchange, combine, add, MoE with shared
experts, draft input and head. `rheon-plan` holds only the passes: a `Pass<B>` trait, composed statically as
tuples (`(A, B)` runs `A` then `B`; `()` is the identity).

- **Blocks are roles, not algorithms.** KDA and MLA are both `Attention`; a plain residual and hyper-connections
  are both `ResidualStep`. The architecture that lowers the block knows which one it is, so a new algorithm
  doesn't extend the enum. A genuinely new role does, and that is a change to core. Blocks that belong to a
  sublayer name it by the architecture's sublayer index.
- **Residual blocks** carry the coefficients a hyper-connection computes before a sublayer and uses after it.
  `ResidualEnter` reads `[streams]` and writes `[input, mix]`;
  `ResidualStep` names the sublayer it enters, reads `[streams, output, mix]` and writes `[streams, input, mix]`;
  `ResidualExit` reads `[streams, output, mix]` and writes `[streams]`. Mix is a value kind of its own.
- **The final row is a value.** `ResidualMerge` reads `[streams]` and writes the normalized row; `Head` reads it and
  writes logits. An MTP draft reads the same row: its plan (Phase 5, its own `StepShape`) joins that row with the
  next token's embedding in a `DraftInput` block, runs the draft layer against its own cache, merges with the
  draft's own norm in a `ResidualMerge` and ends in the shared `Head`, without running the backbone again.
- **Shared experts** are a `FeedForward` stage beside the routed experts, joined by `Add` (`[routed, shared]` to
  one activation) after the combine, so the shared output is added once, after the ordered and rounded routed sum.
  Expert parallelism rewrites only `Moe`, so it needn't know about them.
- **Fusing sibling stages is a pass.** An override of `MoeBlock` can't reach the shared expert beside it. After
  placement, a fusion pass may rewrite `Moe`, `FeedForward` and `Add` into one `MoeShared` block where no peer is
  involved. `layers-moe` gives it a default built from the parts, and a backend overrides that. The rounding
  between the routed sum and the shared output stays.

- **Signatures.** Each block has a fixed operand signature: value kinds read and written, in order (e.g. `Moe`
  reads `[Activation, Route]`). `validate` rejects a stage whose operands don't match, such as swapped inputs.
  Values are tokens, activations, residual mixes, routes, pick sets (positions and expert ids) and per-pick
  outputs.
- **Lowering.** `lower::check` validates the plan and confirms that a lowerer owns every stage; then
  `lower::encode` hands each stage to the first owner in a tuple of `Lower<B, S>` implementations, the
  architecture first and then each pass's lowerer. They share a `Bindings` table mapping `ValueId`s to buffers,
  routes and pick sets.

A prototype two-rank expert-parallel pass (`rheon-plan/tests/expert_parallel.rs`) rewrites `Moe` into dispatch
→ local experts ∥ exchange → combine, and lowers those blocks on the CPU backend with an in-process peer. The
tests check that local experts and the exchange don't depend on each other, that the combine depends on both,
and that the rewritten plan's output is bitwise equal to the single-rank plan's.

**Known gap: routes are host values at encode time.** `Bound::Route` and `Bound::Picks` hold host vectors,
the prototype injects the route before encoding, and both ranks run in one batch. In a real decode, the
router produces the route on the GPU during the step, so it can't drive expert requests while that step is
being encoded. Phase 2 needs this already, since even a synchronous on-demand reader needs the actual expert
ids before it loads weights. The synchronous path is in place: `Step::encode_segmented` encodes up to the
router and commits that segment; at the boundary the host waits on it, reads the route and loads the experts,
then the rest is encoded in a continuation batch of the same step that waits on the segment before it. The
plan, lowerers and bindings stay the same across segments, and publication waits for every segment.
What remains, with Phase 3 replacing the host wait with independent lanes:

- a device-produced route binding;
- a submission boundary at router completion: the host reads the route, then issues demand reads, any peer
  request and the MoE batch;
- the join tested on independently progressing lanes (separate queues; a `transport-inproc` peer from Phase 4)
  with a changing route each step.

### Sequence state

- **Facade.** `EngineApi` stays a single-sequence, object-safe facade.
- **`SequenceState`.** Beneath the facade, each sequence owns its state: KV pages, recurrent state and its
  committed position. It provides `checkpoint`, `restore`, `stage(tokens)` and `publish(step, accepted)`.
- **Submission boundary** (`rheon_core::sequence`). A `Step<S, B>` owns its batches and every sequence it
  advances, so staged state can't be separated from the batches that encode it. A step may commit several
  segments in order (up to the router, then a continuation; [Step IR](#step-ir)):
  1. `Step::stage(&mut seq, tokens)` reserves a step: its `Pending` value holds positions and the pages it
     writes, while the committed state doesn't change. A sequence has at most one step outstanding, so its
     steps publish in order.
  2. `Step::encode` lowers a plan into the step's own batch. Lowering sees each sequence's committed state
     read-only plus its staged step (`LowerCx::sequences`).
  3. `Step::submit` commits that batch.
  4. `Submitted::finish(sequences, accepted)` waits for it. Only success publishes, for every participating
     sequence at once; failure discards them all.

  With segments, publication waits for the last one. If a continuation fails to encode, a segment fails, or the
  step is cancelled after its first commit, nothing publishes, and the staged pages stay with the sequence
  (which stays busy) until every segment already submitted has resolved.

  Guards on the step:
  - Membership is frozen once a plan is encoded, and a plan is encoded at most once.
  - Staged token counts must fit the plan's `StepShape`: one token per sequence for decode, or one sequence
    with the declared prefill length, or for verify the draft's length plus one, for the held token.
  - A plan rejected before anything is encoded (shape, coverage, segment boundaries) leaves the step
    retryable but unsubmittable; a failure once encoding has started poisons it, so it can't be submitted.
  - Every batch carries a backend-assigned `BatchId`. Encoding and committing refuse a batch that was swapped
    out through `batch_mut` or `LowerCx::batch`, checked before and after each lowering.

  Cancellation never blocks. Dropping a `Submitted` whose batch hasn't resolved hands each step's pages to
  its sequence's retirement list; the sequence stays busy, so `stage` and `restore` are refused, until the
  batch resolves. Dropping a `Step` before submission discards its steps; its batch was never committed. A
  step dropped between segments behaves like a dropped `Submitted` for the segments it already committed.
  A refused `restore` hands the checkpoint back.
- **Dropping a sequence mid-flight.** If both the `Submitted` and its `Sequence` are dropped before the
  batch resolves, the retired pages return to their pool early. This is deliberately not prevented by the
  queue owning retired state, which would need type erasure on the data plane. Memory safety comes from the
  memory-reuse rule instead: a pool must not reuse a page while its buffer is `in_use`, and queued commands
  keep it in use until they have run.
- **Commit.** Sparse attention can truncate in place (`Commit::Truncated`). Recurrent KDA state can't, so it
  answers `Commit::Replay`. The engine then restores the pre-verify checkpoint and re-runs the accepted
  tokens (the prototype's KDA rollback is the reference for the arithmetic).
- **Shapes.** Plans are built per `StepShape`: `Prefill { tokens }`, `Decode { sequences }` and
  `Verify { draft }`. Decode and verify are sized by the sum of the participating sequences' rows, up to a
  configured decode window; prefill has its own chunk size. A staged prefill can hold several ordered chunks, so
  chunk j+1 sees chunk j's KV and recurrent writes. Where an architecture's exact contract fixes kernel shapes
  (GLM-5's does), the shapes kernels see stay fixed as occupancy changes.

## Builder

```rust
let topology = Topology::from_file(&cluster_toml)?; // hosts, memory budgets, storage devices, links
let engine = rheon::Engine::builder()
    .with_backend(metal::Backend::new()?)
    .with_model::<glm5::Glm5Next<quant_mlx::Affine>>(&model_dir)?
    .with_experts(|s| s
        .subset(ExpertMask::load(&mask_path)?) // optional, e.g. a pruning mask
        .resident(gib(16))
        .then(ssd::Streamer::new().devices(topology.local().storage()).readers(16))
        .policy(LeastStale::default())
        .predictor(RouterLookahead::layers(2)))
    .with_cluster(jaccl::Transport::from_env()?, ExpertParallel::placed(&topology))
    .with_parallel(DataParallel::by_sequence()) // with ExpertParallel: one merged expert call per layer
    .with_kv(kv::Paged::default())
    .with_scheduler(sched::Batch::lockstep(8))
    .with_speculation(spec::Mtp::adaptive()) // compile error for a model without an MTP head; batched verify: Phase 5
    .with_mode::<Exact>() // compile error without exact kernels for this model and quantization
    .with_observer(observe::Profiler::sampled())
    .build()?; // runtime checks: placement and memory admission against the topology
```

The same code runs on one host (a one-host `Topology` and `transport-inproc` or no cluster at all) or many.

## Metal backend

`backend-metal` binds Metal through `objc2-metal` and runs MLX's kernels, vendored, plus the reference's custom
kernels, ported. A binding brings no numerical advantage; bitwise parity comes from reproducing the reference's
actual dispatch and arithmetic:

- **Pin the dispatch recipe with the shaders.** For each kernel: the upstream MLX commit (starting from the
  version the reference pins), headers, generated entry point, template arguments, typed function constants,
  grid and threadgroup sizes, dtypes, strides and offsets. MLX's choice between kernel variants (for example
  quantized matrix-vector versus matrix-matrix, and an extra reduction dispatch on some paths) depends on GPU
  architecture and dimensions; where the reference deliberately keeps single-row arithmetic across several rows,
  rheon follows the reference, not MLX's selector for the physical batch width.
- **Port custom kernels with their launch contract.** A custom kernel's source is only its body: the helpers MLX
  prepends, the shape and stride arguments it supplies, contiguous copies, output initialization and a grid
  measured in threads are part of it. Fusion boundaries, BF16 rounding points, precise intrinsics and
  fused-multiply-add behavior are preserved.
- **Match the compilation path.** MLX compiles its kernels offline without fast math; runtime compilation picks
  math mode and language version by OS. Each qualification records the Metal compiler, SDK, deployment target,
  OS build and GPU family, and checks offline (`.metallib`) and runtime-compiled kernels separately against raw
  output bytes. A `.metallib` is still compiled again for the device.
- **Oracles.** The reference prototype, run out of process at its pinned versions, is the test oracle; no
  `backend-mlx` is built. A first A/B can load the reference build's own `.metallib` where it exports the needed
  function, which separates Rust dispatch errors from compiler differences.
- **Tracking upstream.** Vendored MLX sources are updated by explicit commit-to-commit diffs, each followed by a
  fixture rerun.
- **Other crates.** `mlx-native` (Metal compute in Rust, with shaders derived from MLX, candle and llama.cpp) is a
  reference for ideas and possibly for individual kernels, not a dependency: its routing, fusion and precision
  choices would each need qualifying.
- **Notices.** MLX's MIT notice ships in source and binary distributions. Ported kernels keep their own notices,
  checked per file (including generated headers); a modified Apache-2.0 file is marked as modified.

### Build order

Each piece ends with fixtures that its outputs must match, then review. Later pieces are designed when they are reached.

| Piece | Scope | Gate |
| ---- | ---- | ---- |
| 1 | Device, buffers, queues, batches, completions | The CPU backend's completion and lease tests, with a GPU copy as the command |
| 2 | `Linear<Affine>` for quantized matrices, both directions, stored and rounded weights | Raw output bytes equal MLX's on the same GPU |
| 3 | Unquantized matrices, embedding, addition, RMS norm (the rest of `base`) | The same |
| 4 | `ffn` and `moe` | The same; split and fused routes agree bitwise |
| 5 | `ssm` and `attn` | Outputs and states of decoded and verified rows equal the reference's; prompt chunks within the CPU's tolerance |
| 6 | `kv-contiguous` | Bytes don't change; the work that moves cached rows doesn't grow with a conversation, on average |
| 7 | `residual`, then a small made-up GLM-5 | Runs to logits, within tolerance of the CPU backend |
| 8 | Prompt chunks | Outputs and states of whole prompt chunks equal the reference's; launches don't grow with a chunk's rows, except by batches of them |

### Piece 1: device and queues

- **Dependencies.** `objc2-metal`, with the `objc2`, `objc2-foundation` and `block2` crates it builds on. The crate compiles
  to nothing outside macOS. It is the one place in the workspace with Objective-C calls; each `unsafe` block states why it
  holds.
- **Backend.** `Backend::new()` takes the system's default device and fails if there is none.
- **Buffers.** Shared memory that both sides address, zeroed when allocated. The handle isn't `Clone`. Recorded commands and
  writers hold an internal alias, which a command drops once the GPU has finished with it, so `in_use` means what it does
  on the CPU. Metal has no empty buffers and copies whole words, so it gets padded ones; `byte_len` is the tensor's.
- **Host access.** Each allocation counts who is using it: host readers, a host writer, and each queue's submitted reads and
  writes. A host write waits until no one else uses the buffer, and a host read until no one writes it. Both check their range
  against the buffer's logical length first. Without this, a kept `Writer` could change memory under a running kernel from
  safe code. Raw pointers never leave the module.
- **GPU access.** A queue's worker takes its access just before it submits a part, after the part's waits, so a queued reader
  can't block the fill it waits for. Uses by the same queue never conflict, as Metal orders them. A conflicting use by another
  queue or the host is waited for. Workers can't deadlock on each other: a part asks once per buffer, for the strongest use it
  makes of it, in order of the buffers' ids. Each part's own GPU completion ends its access and wakes the waiters, without the
  worker's help.
- **Threads.** The bindings make devices, queues and pipelines `Send + Sync`, but not buffers, command buffers or encoders.
  Encoders stay on the worker. The one wrapper that crosses threads holds a buffer's handle, and says why that is sound.
- **Batches.** A batch is a list of recorded commands: a pipeline, its buffers with offsets, its constants, its grid, and
  which buffers it writes. Nothing is encoded for Metal until the batch runs, so recording is cheap and a list could later
  be replayed.
- **Queues.** Each queue has a Metal command queue and a worker thread. The worker splits a batch at its waits. For each part
  it waits on the host for the awaited completion, encodes one command buffer, and commits it. It doesn't wait for the GPU
  after a batch's last part, so batches without waits run back to back.
- **Order.** One serial compute encoder per part, over tracked resources: Metal runs commands in order where they share
  buffers. Concurrent encoding with explicit barriers is a later, measured change.
- **Failure.** A failed wait skips the rest of the batch. Before a wait the worker waits for the part it just
  submitted, so a GPU error fails the batch at once, whatever the wait is for. Metal reports an error for a whole command
  buffer, and what it already wrote stays written.
- **Completions.** Each batch has one shared owner. The worker and every submitted part hold a reference to it, and the batch
  is finished when the last one lets go. So an empty batch, a failed wait, an encoding error, a panic or a dead worker all
  finish it, once, and never before its submitted work has. Completions and signals themselves need no GPU: `core` gets them
  from the CPU backend (`rheon_core::host`), and both backends use them.
- **Leases and aliases.** A batch's leases stay in its queue's list until just before the batch resolves, so a lease isn't freed
  while an earlier batch holds its own completion back. A command's aliases pass to its part's GPU access when it is encoded.
- **In order.** Finished batches resolve in the order they were committed, with their own first error. Metal may finish
  independent work early, and an empty batch has no GPU work at all; neither resolves before an earlier batch does. An
  earlier batch's error isn't inherited. Leases and errors are dropped outside the queue's locks, and a panic there stays
  with its own batch. Nothing unwinds into Metal.
- **Dropping a queue** lets its committed batches run and resolve. A worker waiting on a signal that is held forever waits too;
  an explicit stop isn't offered.
- **Why host waits.** This is the gate by submission that [Completion points](#completion-points) allows. GPU-side events
  come in Phase 3, with the rest of the work that keeps the GPU fed.
- **Checks.** A command that can reject values, such as an embedding of an unknown token, can't fail on a GPU as it does on
  the CPU. A batch can hold a check that the worker runs on the host before it submits what follows. The check copies the
  values, with read access, and the commands after it use the copy, so nothing can change a value once it has passed. A check
  ends the part before it. When the values come from the host, as prompts do, that costs no GPU round trip. Checks are built
  with embeddings, in piece 3.

### Piece 2: quantized products

- **Sources.** The MLX 0.32.4 headers that these kernels need, unmodified, in a directory of their own with MLX's license and
  a file that records the version and each file's checksum. A test checks the checksums. The headers are joined in the order
  MLX includes them, with small patches where their code isn't defined, which change no answer. The kernel's own template
  is instantiated by name.
- **Compiling.** At run time, for each kernel when first used, then cached for the backend's lifetime. The settings are fixed:
  Metal 3.2, safe math mode, precise math functions, and invariance as Metal defaults it. No kernel here uses a math
  function. MLX compiles the same sources ahead of time without fast math, so equal bytes are the evidence that the
  difference doesn't matter. Each qualification records the generated source, template arguments, function constants, GPU
  family and OS build. Kernels need macOS 15 and SIMD groups of 32 threads; without them they are unsupported. Compiling
  ahead of time is still an open question.
- **Bounds.** `qmv_quad` loads the scale and bias of outputs past the end, up to a multiple of 64, and doesn't use them. The
  matrix's scales and biases get that much padding. `qmm_n` writes whole 32-column tiles; group sizes of 32 and up make
  outputs whole tiles. `qmm_t_splitk` needs each part to be a multiple of 32 and of the group size, as MLX's formula makes
  it. Sizes whose offsets don't fit the kernels' 32 bits
  are unsupported. A matrix's shape is taken from its tensors. Metal's shader validation didn't report the `qmv_quad` loads
  without the padding, so tests check the padding itself.
- **Which kernel.** The call's `WeightArithmetic` decides, never the number of rows or the GPU:

| Direction | Weights | Kernel |
| ---- | ---- | ---- |
| Forward | Stored | As MLX picks for one row: `qmv_quad` for 128 inputs, or 64 unless 1-bit; else `qmv_fast` where the inputs are whole blocks for the bits, for partial outputs too; else `qmv` |
| Forward | Rounded | `qmm_t_splitk` with the parts from MLX's formula, then the sum; `qmm_t` where it gives one part |
| Transposed | Stored | `qvm` |
| Transposed | Rounded | `qmm_n` |

- **Rows.** The stored kernels take any number of rows and compute each as they would alone. From 2 rows, MLX uses another
  kernel on newer GPUs (`qmv_wide`), except at `qmv_quad`'s widths; rheon doesn't, because GLM-5's contract gives decoded rows
  their one-row bits.
- **Split sums.** The rounded forward kernel follows MLX's formula for a single product of the call's size: `f32` parts, summed
  by MLX's own kernel, then rounded. Such a call matches MLX when its product stands alone. Batched products (a matrix per
  head) and stacked ones (gate and up in one) choose their parts for the whole, so they belong to the families of pieces 4
  and 5, which record their own recipe. Splitting a chunk across calls changes bits until reductions are declared (see
  [Product arithmetic](#product-arithmetic)).
- **Long transposed rows.** From 1024 inputs, MLX sums stored weights in rounded parts. `Stored` means one sum, so rheon uses
  `qvm` there too and doesn't match MLX. GLM-5 has no such product.
- **Types.** Scales and activations both `bf16`, or both `f32`. Other mixes are unsupported for now, though the CPU takes them.
  `Rounded` needs `bf16`, as on the CPU.
- **No claim yet.** `ExactLinear` waits until a test shows rows independent for every kernel above, at widths on both sides of
  each selection rule. The marker covers all of a format's products, so `Affine` doesn't get it while a rounded product's
  parts depend on the number of rows. Other GPUs, and the newer ones' extra kernels, aren't covered.

**Tests.**

- *Bytes.* Every product in the existing GPU fixtures that these kernels cover, plus new fixtures: inputs that each kernel
  selection rule sends somewhere else, outputs that aren't a multiple of a block, 1, 2, 4 and 8 bits, and chunks whose sum
  splits and doesn't. They are raw bytes, not tolerances. Stored calls of several rows are compared with MLX's one-row
  answers, put together.
- *Rows.* Each row of a stored call equals the same row alone.
- *Against the CPU.* The same products within the CPU's tolerance, so that a mistake shared with the fixtures still shows.
- *Planted mistakes.* Swapping the weights, the direction, an offset or the selection must fail a test.
- *Memory.* A writer kept past a submission waits for the GPU; a reader on one queue and a writer on another never overlap;
  two queues that both read and write one buffer don't deadlock; an empty batch resolves after the work before it, not with
  its error, and keeps its leases pinned until then; each way out of a batch resolves it once, after its leases are free. In
  piece 3: a value changed after its check isn't used.
- *Where they run.* Kernel selection, checksums, argument checks and completions from the host need no GPU. The rest do, and
  fail rather than skip without one. Byte fixtures were made on one GPU generation, so a host of another may need its own;
  CI's runner hasn't been tried.

### Piece 3: the rest of `base`

The `base` feature holds these families; `quant-mlx` turns it on.

- **Unquantized matrices.** `Matrix` holds either kind, and `Linear<Dense>` uses the same type. Weights are `bf16` or `f32`,
  and activations have the same type; other mixes are unsupported for now. `WeightArithmetic` makes no difference.
- **Dense products** run MLX's vector kernels (`gemv.h`, vendored like the others), chosen as MLX chooses for one row:

| Direction | Kernel | Blocks |
| ---- | ---- | ---- |
| Forward, `x · Wᵀ` | `gemv` | Up to 64 inputs; at least 16 inputs per output; other, with twice the blocks from 4096 outputs |
| Transposed, `x · W` | `gemv_t` | By outputs (512, 2048), and for 8192 inputs with 2048 outputs |

  Fewer than 4 outputs take the kernels' narrow form. Several rows are the kernel's batch, with the matrix shared, so each
  row gets its one-row bits. `ExactLinear<Dense>` is claimed once a test shows that for each kernel form. With one output MLX
  uses another kernel (`dot`). rheon keeps `gemv`: its rows are independent, but its bytes aren't MLX's.
- **Patches to `gemv.h`**, as in piece 2, checked on the assembled source itself and not by the patch list:
  - Both kernels move a partial tile of outputs back and store all of it. Each output gets one writer, its original one.
  - Where the forward kernel adds across SIMD groups, its barrier sits in a branch that only some threads take, and doesn't
    cover the memory they share. It becomes one that all threads reach, over threadgroup memory.
  - The transposed kernel has a barrier in its loop, only for speed, in a branch that a partial group skips. It goes.
- **Layout.** This matches MLX for a matrix stored as `[out, in]`. A reference that stores one the other way round runs the
  other kernel on it, which adds in another order. The family that has such a matrix (GLM-5's pooled gate, in attention) fixes
  that in its own piece.
- **Our own kernels.** Embedding, addition and the norm are small kernels of rheon's, in `kernels/`, compiled with the same
  settings.
  - *Embedding.* Row `token` of the matrix. Quantized: an explicit `f32` `fma(scale, q, bias)`, rounded to the scales' type,
    then to `T`. Scales are `bf16` or `f32`; `f16` ones stay unsupported on Metal. Unquantized: the stored values, rounded to `T`.
  - *Addition.* Metal's own `a + b` in `T`, elementwise, as MLX has it.
  - *RMS norm.* `T(weight · T(x · inverse RMS))` with `f32` weights, so a product of `bf16` values rounds once. The reduction is
    MLX's, from `rms_norm.metal`: one pass up to 4096 values, and above that a loop over threadgroups. The sum depends on the
    threadgroup's size, which MLX takes from its own pipeline, so rheon uses a fixed 1024, and fixtures show whether the
    answers are the same. A pipeline that can't hold it is unsupported. The file carries MLX's notice and says what differs.
  - *Oracles for the norm.* With `f32` weights and `bf16` rows, MLX converts everything to `f32` first, which isn't this
    contract. So fixtures use MLX's norm with `bf16` weights, whose widened values are what a checkpoint gives. For other
    `f32` weights, they compute the stages apart: MLX's norm without weights in `bf16`, then the product in `f32`, rounded.
- **Tokens are checked** as [Piece 1](#piece-1-device-and-queues) says. `embed` records a check and a snapshot. The worker
  waits for the part before it, copies the tokens, and fails the batch if one isn't a row of the matrix. The kernel reads the
  snapshot.
- **Launches.** `Dispatch` takes its arguments with their indices, as bytes of any size, since these kernels leave gaps and take
  `f32` and 64-bit values. Offsets are 64-bit in rheon's kernels; `gemv`'s 32-bit ones are checked as in piece 2, over all rows
  of the call.

**Tests.**

- *Bytes* against MLX on the same GPU: dense products in both directions, at each choice of blocks and just past it (so at 4095 and
  4096 outputs), with 5 outputs, whose tiles overlap, and fewer than 4; `bf16` and `f32`; embeddings at 1, 2, 4 and 8 bits, with every group size, at halfway points, and with `f32` scales; sums; norms of 1
  to over 4096 values, on and off a multiple of 4 and 128. Several rows are compared with one-row answers, put together.
- *Against the CPU*, within its tolerance.
- *Checks.* An unknown token fails its batch, and nothing after it runs. Tokens written earlier, by the same batch or the one
  before it, are checked after that write. A token changed after its check isn't used.
- *Rows* alone and together. *Recorded commands* say what they read and write. *Planted mistakes* for each choice above.

### Piece 4: `ffn` and `moe`

Each family is several launches. Fused kernels come later, once measured, and have to give the same bytes.

- **SwiGLU** is a kernel of rheon's: with `l` the limit in `T`, `T(T(g · sigmoid(g)) × u)`, for `g` the gate capped at `l` and
  `u` the up projection kept within `±l`. The sigmoid is MLX's, in `f32` with a precise `exp`: `y = 1 / (1 + exp(|x|))`,
  then `y` or `1 - y` by sign. NaN passes through a limit, as in MLX, and on the CPU too.
- **Feed-forward.** Gate, up, activation, down, each with its own weight arithmetic. How a product's terms are grouped can
  depend on its outputs, so it matters whether a reference computes gate and up as one product. Only the architecture knows,
  so `SwigluParams` gets `stacked`: gate and up are one product of both widths.
  - *GLM-5* sets it for dense layers and shared experts, not for routed experts. It looks at the loaded pair: matrices of
    different layouts aren't stacked, as in the reference. With limits they always share one; without limits they may not.
  - *Metal* still runs two launches, as each output's terms are its own. The width of both together decides how terms are grouped
    and how many parts a product has. Each matrix's own width decides everything about memory: alignment, narrow tiles,
    bounds and grid.
  - The CPU's answers don't depend on it. `down` stands alone.
- **Router.** One launch scores and one picks, with one recipe for every row:
  - *Scores.* In `f32`, added in the order of MLX's `x @ W` for one row and a matrix stored by inputs (`gemv_t`), which is how
    a reference holds it. rheon's matrix is `[experts, hidden]`, so a variant of that kernel, another patch to `gemv.h`, reads
    it with rows and columns exchanged, in its loop and in its tail: the same terms, in the same order, from other addresses.
  - *Picks.* Sigmoid, then the top `k` by `score + bias`, the lower id among equals, in descending order. Weights are the
    unbiased scores, divided by their sum in pick order plus `1e-20` if normalized and `k > 1`, then scaled. Our own kernel.
    NaN is picked last, as on the CPU and in MLX's sort.
    The reference's weights of one pick, and of more than 64, are computed in another way, so they aren't claimed.
  - `read_route` copies the buffer, and refuses an id that isn't an expert, as on the CPU.
  - *Prompts aren't exact yet.* This is the reference's recipe for decoded rows. It scores a prompt chunk in one matrix product,
    picks without sorting, and adds the weights in that order, so its picks can differ near a tie, and its weights in their
    last bits. That recipe has to be declared per chunk, like a product's, before a prompt can match. It is a later piece.
- **Experts.** Each lease is one record, so there is no stack to gather from, and a launch serves one expert.
  - The rows of all picks are first copied next to each other, in the order the outputs have. Gate and up then take each
    expert's range of them, one activation covers all picks, and down takes the ranges again.
  - *Stored* weights use the kernel that MLX's unsorted gather is built on: `qmv_fast` for whole blocks of inputs and outputs in
    eights, else `qmv`, and never `qmv_quad`, which reads past a record. So this choice isn't `Linear`'s.
  - *Rounded* weights use the sorted gather's kernel, `gather_qmm_rhs`, as a stack of one. Its tiles never mix experts, so
    a pick's bits depend on its own row and not on how many picks there are. One offset, zero, is all its schedule reads.
  - *Unquantized* records use `gemv`.
  - The batch waits for each load and holds each lease, as the family says. The records' parts are views into the leases.
- **Combine** is a kernel of rheon's. The route is known when it is recorded, so each row's picks become a list in combine
  order: where the output is, and its weight. From `T(0)`, each step is `T(acc + T(weight · output))`. Several parts are
  first copied next to each other. Rows may have different numbers of picks, or none. The compiler may not join a product and
  a sum into one rounding, as it does in `f32` even in safe math.
- **Patches to MLX's loaders.** In a short tile, `BlockLoader`, `QuantizedBlockLoader` and `store_result_safe` form pointers
  past the data for lanes that then do nothing. They keep the base pointer and an index instead, and only use it in range.
  `qmm_t` and `qmm_n` from piece 2 use them too, and their fixtures have to match still. Their 32-bit products are checked for
  records as for `Linear`'s matrices.
- **Tables** of picks and weights are buffers of any size, never inline arguments. A view's range is checked against its record
  part and the lease when it is recorded.
- **Views.** Products take views of rows, so that experts can use ranges. `Dispatch` checks nothing about sizes; each family
  does before it records.
- **Function constants.** `gather_qmm_rhs` takes two. A kernel's identity includes them.
- **Not claimed.** `ExactFeedForward`, as a rounded product's parts depend on the number of rows. `ExactMoe` is claimed for
  `Dense` and `Affine` once tests show a pick's bytes don't change with the rows, picks and experts around it, with either
  kind of weight, and that combining doesn't either.

**Tests.**

- *Bytes* against MLX on the same GPU: SwiGLU, with and without a limit, over values up to where `exp` overflows, in both
  types; dense layers as a stack and as separate products, at sizes where their bytes differ, and with
  stacks whose halves aren't whole tiles (48 outputs each when rounded, and 2 each when unquantized); a mixed pair, quantized
  and not, where the width of both would change the answer; stored gathers, and the full sorted
  gather against groups of 1, 15, 16 and 17 picks, with outputs on and off a block, and a record that ends where its slot
  does; scores, ids and weights of decoded rows, with near-ties at the last pick; and combination in MLX operations.
- *Routes:* ties, also across SIMD lanes and at the last pick; `k` of 1; unnormalized; fewer experts than a lane group and not a
  multiple of 32; several rows against one at a time. Compared with the CPU's picks, and its weights within tolerance.
- *Whole blocks:* split over several ranks' parts, in any order, against unsplit; a row alone against with others; experts
  shared by several rows; rows without picks, and a route without any, over an output that isn't zero. Slots larger than a
  record. Against the CPU, within its tolerance.
- *Leases:* pinned until the batch resolves; a failed load, also of the last expert, fails the batch before any output is
  written. *Recorded commands* say what they read and write. Records that are too short, or routes that don't match, record
  nothing.
- *Planted mistakes* for each choice above.

### Piece 5: `ssm` and `attn`

Two steps, each with its own fixtures and review: delta attention, then latent attention. Rows have the recipe of decoded and
verified rows. A reference does some things differently in a prompt chunk: it normalizes `q` and `k` another way, tiles stacked products by the stack's
width, and masks keys instead of leaving them out. Those recipes are a later piece, so long chunks are only within tolerance here.

Bytes are claimed on the class of GPU that was measured (`s`), and for these parts:

| Bytes are claimed for | Elsewhere |
| ---- | ---- |
| Stored or dense products | Rounded ones have their own recipe, from piece 2 |
| Heads of delta attention whose width is a multiple of 32 | The same kernel, defined by rheon |
| `Once`, in `bf16`, at latents that are a multiple of 32 | The same kernel |
| Stored transposed products of 4 rows or more in the key maps, or under 1024 inputs | Piece 2's exception |
| `Staged`, with 16 heads or more, or in `f32` | With 2 to 15 heads in `bf16`, MLX has a product of its own (`gemv_wide`), which isn't reproduced |
| Index scores with 16 to 256 index heads and more blocks than an index key is wide | With fewer blocks MLX may split the product, differently when several rows share it; with one block or more heads it adds heads another way |
| Index keys of up to 6656 values | Above, MLX's layer norm is another loop |
| Products of more than one output | Piece 3's exception |

A layer's bytes are claimed where every part's are, and where its reference uses these parts: for delta attention that is one whose fused
kernel normalizes by length (widths 64 and 128). Where a reference uses an RMS norm instead, the bytes were equal in every row measured, but that isn't claimed.

**Both.**

- Products use `base::product`, row by row where a product is stored. Stacking quantized matrices doesn't change a stored row's bits, and a
  reference that stacks only quantized ones needs no more. So no stack widths are carried.
- Each head's matrix is a product of its own, so rows are copied between `[rows, heads]` and `[heads, rows]` order, and a head's
  rows are a view.
- A sequence's launches use views of its own rows, and nothing of another sequence.
- Cached rows are lists of segments. They are copied next to each other into scratch. One segment with nothing to add is read where it is.
  With a segment per step, a decoded token costs a copy of the cache and a launch per segment. `kv-contiguous`
  ([Piece 6](#piece-6-kv-contiguous)) is what makes it usable for long contexts, and comes before any timing.
- The step's caches are outputs of the batch like `out`. Later launches of the same batch read them.
- Everything is checked before anything is recorded, for every sequence, with checks the CPU shares. A call that fails records nothing.
- *Scratch* is allocated per call and kept until the batch resolves: a sequence's caches (`n` latents, `n / p` pooled keys), one row's
  head scores (index heads by `n / p`), block scores, and merged lists of scores and block ids (`n / p` each); for a `Staged` row of `L` keys its scores and weights
  (heads by `L`), its keys if sparse, and a split product's partial sums (parts by rows by outputs, `f32`). Position ids are never stored: a kernel expands blocks. Each size is checked like any other. It is reused only by launches that
  come later in the same encoder order.
- *Not claimed:* the exact forms for `Affine`, as a rounded product's parts depend on the number of rows. For `Dense`, once tests
  show that sequences, and the rows of a sequence split over steps, don't change each other.

**Delta attention.** Nine products (six inputs, `f_b`, `g_b`, the output) and one kernel of rheon's per sequence, which runs its rows
in order, as each needs the state before it.

- *Threads.* A threadgroup per head, of 32 SIMD groups. A lane has the next `⌈D / 32⌉` of the head's key positions, fewer or none at
  the end, and a SIMD group every 32nd of its value positions. Positions a thread doesn't have are neither read nor written, and add zero.
  Every thread reaches every barrier.
- *Convolution.* From the first tap's product, adding one rounded product after another. Then `T(x · sigmoid(x))`.
- *Lengths.* Squares, each rounded before it is added, in lanes: in blocks of 128 positions, 4 per lane,
  then the rest in the same way, then `simd_sum`. MLX adds a long row so; up to 64 values it adds one after another, which the reference's recurrence doesn't. The output's mean square is added likewise. `rsqrt` and `exp` are precise.
- *Recurrence.* Three places add a product: the state times the key, the key times the error into the state, and the new state times the query.
  Whether each is joined into one rounding (`fma`) is settled by fixtures that cancel, on the `f32` state as well as on the output, and is written
  out in the kernel, so that a compiler can't choose.
- *The window* after the step is a launch of its own: the last `taps - 1` of the committed and new rows. A sequence without
  rows gets copies of its window and state.

**Latent attention.**

| Part | How |
| ---- | ---- |
| Query | `q_a`, the RMS norm, `q_b`, then each head's key matrix, transposed |
| Latents | `kv_a`, the RMS norm, then copied to each sequence's `next_latents` |
| Index key | Product, then a layer norm of rheon's: the mean, then the mean square of the differences, each added 8 values a thread and over the SIMD groups as MLX does; `T` at the end |
| Gate | A dense gate is added as a matrix stored by inputs, with piece 4's exchanged `gemv_t`, for either type. A quantized one is an ordinary product |
| Pooled keys | A kernel of rheon's, in `f32`, position by position: the maximum, `exp` of the differences, their sum, then each weight times its key, added in order without joining. `T` at the end. It pools the last `start mod p` committed keys and gates, then the step's: their segments may hold more, and may be cut differently |
| Head weights | `T(T(weight · x) · T(scale))` |
| Block scores | Per row, over exactly the blocks that are complete for it, so a later row's blocks can't change its scores: `T(q_h · pooled)` is a matrix product, then a kernel adds over heads as the contract says |
| Choice | Sorting kernels of rheon's, below |
| Output | Each head's value matrix, then `o` |

- *Matrix products.* `base` gets the product of a dense `[M, K]` and a dense matrix on the device, in the cases and tiles of MLX's selector for the class of GPU that was
  measured (`s`; others split at another size, or take tiles that add a product's last inputs first): one row or one output runs `gemv` or `gemv_t`; `K ≥ 128` and `K ≥ max(M, N)`, for up to 2048 tiles of 16 by 16, is
  split along `K` and added in `f32` (`steel_gemm_splitk`); the rest is `steel_gemm_fused`. MLX turns heads that share keys into the rows of one
  product, so a `Staged` row is one product of `[heads, latent]` by the keys, and one of `[heads, keys]` by the latents.
- *Choosing.* Blocks are ranked in chunks of 1024, each by how many come before it. Every chunk keeps its best `topk / p`. Sorted lists are then
  merged in pairs by binary search, keeping the best, until one is left. The order is total, so it doesn't depend on the chunks.
- *`Once`.* A kernel of rheon's with the arithmetic of MLX's one-pass vector attention, over any list of keys: 32 SIMD groups
  each take every 32nd key, scale the query in `f32`, keep a running maximum, and rescale with `fast::exp`. At the end they rescale to the common
  maximum, and add the sums and each output with `simd_sum` across the groups. A sum of zero gives zeros. Rows that read every key list them in order. MLX's two-pass kernel isn't reproduced.
- *`Staged`.* `T(T(scale) · q)`, the product with the keys, MLX's `softmax` with `f32` sums (one pass up to 4096 keys, else its loop;
  fast `exp`, times the reciprocal of the sum, `T`), and the product with the keys again. The number of keys a row reads is known when it is recorded. A sparse row's keys
  are first copied in their order.
- *Which applies.* MLX has vector kernels for some widths, up to 32 query rows per key head. At 512 they need 8 heads per key head and at
  least 1024 keys. With 64 heads they never apply, so dense rows are `Staged`: measured at 40 to 4096 keys. A model with other heads declares it.

**On the CPU** the sums over heads, the order of blocks and of keys, and `q` and `k` change as above.

**Tests.**

- *Bytes* against MLX on the same GPU, from MLX operations and, for the recurrence, `mlx-lm`'s kernel: single parts and
  whole layers, stored and dense weights, in `bf16` and `f32`; convolutions of 1 to 4 taps, with fewer rows than taps; heads of 32, 64 and 128; caches of 1 to 5000 keys around 16, 128, 512,
  1024, 2048 and 4096; 1023 to 1025 and over 3072 blocks, with more than 1024 kept; ids themselves, with ties across chunks, at the last pick, signed zeros, infinities and NaN, with and
  without a tail; sums over 1, 7, 8, 9, 31, 32, 33 and 64 heads, with one that cancels, whose winning block depends on the last sum's type; index keys of 6656 values; steps that complete no block, one, or several. Scores, ids, weights, states and caches are compared, not only outputs.
- *Splits.* One step of several rows against one row at a time, also from a window and state in the middle, and with rows that choose different blocks, one of which is complete only for later rows;
  accepting none, some or all rows of a verified step, then another token; rows that share a block count, at a near-tie; several sequences of unequal length against each alone; a cache in one segment against many, with offsets and older rows.
- *Against the CPU*, within its tolerance, at every size above and at widths of 100, prompt chunks included.
- *Edges.* Sequences without rows, whose destinations hold other values; a step that fills a block begun earlier; odd widths, where a write could reach a neighbour; an invalid last
  sequence, which records nothing.
- *Recorded commands* say what they read and write; *planted mistakes* for each choice.

### Piece 6: `kv-contiguous`

*What is slow.* Per token and latent layer, with `n` cached rows, the engine allocates and zeroes `n` rows of scratch, records a
launch per segment, and copies `n` rows. A `bf16` latent of 512 is 1 KB, so 100,000 rows are 102 MB a layer: 1.1 GB copied and as much
zeroed per token, in 11 layers. Index keys and gates, of 128 each, are kept for every position (512 bytes), though only the unfinished block's
are read. Each step leaves three or four small buffers a layer for the length of the conversation, and a checkpoint clones the lists of them.

*What stays.* Scoring every block, `n / p` of them, and choosing among them is the model's own work. So is a row's read of `topk` keys and the tail.

**Published rows are never written again.** Everything below follows from it: whatever still reads them, a checkpoint, a fork or a recorded
batch that is committed late, reads what it was recorded for. Only a step's own rows can be taken back, and only once nothing uses them.

**Parts of a buffer (`core`).** An optional trait of a backend's buffers. No two handles write the same bytes, and none reads bytes that
another can write.

```rust
pub trait Parts: DeviceBuffer {
    /// Cuts the buffer at byte `at`, keeps what is before, and returns the rest. Fails if it is in use, or the backend can't cut there.
    fn split_off(&mut self, at: usize) -> Result<Self>;
    /// Whether this directly follows `before` in the same memory.
    fn follows(&self, before: &Self) -> bool;
    /// Adds `next`, which must follow this. Hands it back if it doesn't, or if either is in use.
    fn join(&mut self, next: Self) -> Result<(), Self>;
    /// Gives up writing this for good: a handle that reads `before`'s bytes, then these. Hands this back if it doesn't follow `before`, or is in use.
    fn freeze(self, before: Option<&ReadOnly<Self>>) -> Result<ReadOnly<Self>, Self>;
}
/// Derefs to `&T`, and never gives `&mut T` or `T`.
pub struct ReadOnly<T>(T);
```

- `byte_len`, reads, overwrites, writers and `in_use` are the part's.
- *Metal.* An `Allocation` becomes a range of shared memory (`Arc<Memory>`: the Metal buffer, its id and its `Access`). A view's offset is from the
  Metal buffer's start, and its bound is the part's end. A submitted part takes access once per memory, for its strongest use, in order of the
  memories' ids, and keeps every `Allocation` that it uses until it has completed. Host reads and writes take the memory's access too. This is coarser than needed:
  a queue that writes a cache keeps other queues and the host from reading it meanwhile. Cuts are whole words (`Unsupported` otherwise), so every type is aligned and a blit's
  range is its part's; only the last part has the padding. So a cache on Metal has rows of whole words, which an odd width of `bf16` isn't; the CPU takes any.
- *CPU.* A range of the same locked bytes, cut anywhere. No command holds a lock on one buffer while it takes another's.

**Copies (`core`).** `Batch::copy(from, to)` copies a buffer to one of the same size. Metal has it, as a blit.

**Caches (`core`).** One trait, so that other kinds fit later:

```rust
pub trait RowCache<B: Backend>: Sized + Send + 'static {
    type Settings: Clone + Send + Sync;
    type Snapshot: Clone + Send + Sync;
    type Pending: Send; // dropping it discards the step
    fn new(backend: Arc<B>, settings: &Self::Settings, row: TensorDesc) -> Result<Self>; // allocates nothing
    fn rows(&self) -> usize;
    fn snapshot(&self) -> Self::Snapshot;
    fn restore(&mut self, snapshot: Self::Snapshot);
    fn stage(&mut self, rows: usize) -> Result<Self::Pending>;
    /// The cache as an op takes it, with any copy that moves it recorded. Architectures call it through a `CacheView`.
    fn record<'a>(&'a self, pending: &'a mut Self::Pending, batch: &mut B::Batch) -> Result<CacheStep<'a, B>>;
    fn settled(pending: &Self::Pending) -> bool;
    fn publish(&mut self, pending: Self::Pending, accepted: usize); // a settled one, of this cache since its last change
}
/// A cache and its pending step, which can't be taken apart: `record` consumes it.
pub struct CacheView<'a, B, C> { cache: &'a C, pending: &'a mut C::Pending }
pub struct CacheStep<'a, B: Backend> {
    pub committed: Vec<CacheRows<'a, B>>, // oldest first
    pub next: Option<&'a mut B::Buffer>,  // the step's rows, if it has any
}
```

`CacheRows` moves to `core`; attention's operands don't change. `LayerView` holds `CacheView`s, so a lowering can't swap
two caches' steps, and its batch takes them. `Sequence` pairs the rest, so `publish` panics on a step that isn't the cache's. A snapshot of another model is
refused by the model's check, which is there today.

*Trusted:* that a lowering records into its own batch. One that records the copy into another batch, and drops that, publishes rows that were never copied, as it would publish outputs of
any op that were never written. `Step` checks the batch it commits, and nothing can check what wasn't recorded in it.

A `Step` that is dropped drops its unsubmitted batch first, so that the batch's uses of the pending rows have ended when the rows are given back.

**`rheon-kv-contiguous`.** `Contiguous<B>`, for `B::Buffer: Parts`: rows next to each other in one allocation (a slab) with room to grow. 

- *Committed* is a frozen part that holds exactly the committed rows, shared (`Arc<ReadOnly<Buffer>>`). A snapshot is the same, whatever the length.
- *The tail* is the writable rest of a slab, owned by one state. `stage` cuts the step's rows off its front. Publishing freezes the accepted ones onto the
  committed part and joins the others back to the tail. Dropping a step joins all of its rows back, if nothing uses them, into a slot that it shares with its cache; otherwise
  they and the tail are lost.
- *In place or moved.* A step's rows are written in place if they fit and the tail follows the committed part (or is a whole slab, with nothing committed).
  Otherwise the step gets a new slab: a part for the committed rows, one for its own, and the tail. `record` copies the rows to the first. So a
  cache moves when its slab is full, after a fork, after a restore to before published rows, and after a step that was dropped while in use. Until that step publishes, the state keeps the old slab; a
  step that is dropped takes its new slab with it. On publish the copy is frozen, with the accepted rows.
- *Settled* means: a cache that moves was recorded, the step's rows (and the copy) aren't in use, they have the length that was staged, they follow the committed part (or the copy), and the tail follows them. So a lowering that
  swapped a buffer is found out.
- *Growth.* A new slab has room for the larger of `reserve` rows (a setting, 0 unless given) and five quarters of the rows needed, rounded up to
  256, with checked sizes. Appending alone copies fewer than 5 rows per row. While a cache moves, both slabs are held, at their rounded sizes, in every layer that moves in that step: about
  2.25 times the rows of a long conversation. Checkpoints hold older slabs besides. A caller that knows its longest conversation reserves it, and only forks, restores and steps that were dropped while in use move.

**The unfinished block.** Index keys and gates stay lists of segments in `arch-glm5`, and a publish drops those before the unfinished block: at most `p - 1` segments
remain. The oldest may be a prompt chunk's, until its block is complete.

**On Metal.** `together` looks for rows that are already together before it copies: the bytes of each range asked for start where those before it end, in the same memory. A gap or an overlap takes the copy. Then it reads a view of all of them, which keeps each part in use. So
latents and pooled keys are read where they are, and scratch holds fewer than `p` cached rows.

*Not in this piece.* Prompt chunks still run row by row. Scratch is still allocated and zeroed per call, and some of it grows with `n / p`: head scores are 1.6 MB a layer at 100,000
rows. Whether to reuse it is decided when it is measured. The CPU reference reads every cached row, as it does now. A cache that writes a step's rows to several buffers needs a list in `next`.

**Tests.**

- *Parts*, on both backends: lengths, reads and writes at each end of a part and not beyond; cutting at 0, the end, past it, between words and while in use; joining and freezing
  in order, out of order, across memories, with a gap, while in use; a batch that reads one part and writes the next; a writer of one part, and `in_use`
  of its neighbours; many parts of one memory in one submission, all in use until it completes; two queues that take several memories in opposite orders; a host read during
  a write. `ReadOnly` gives no `&mut` (compile-fail).
- *The cache* on the CPU, against a plain list of rows: generated sequences of stage, record, publish (none, some, all), drop, snapshot, restore and fork,
  with small slabs so that growth happens. After each, every snapshot still holds its rows, and the number of moves is what the rules say.
- *Late work.* A fork records a read and is dropped with its checkpoint; the owner goes back to before those rows and writes others; the read, committed last and on another queue, finds the old rows. A batch that
  was swapped out and still holds a step's rows: the step doesn't publish, and the next one moves. A buffer swapped for another by lowering. A move
  whose copy was never recorded. An encoded step that is cancelled, after which the tail is used again.
- *Layers.* The attention fixtures and split tests run through one segment, many segments, and parts of one memory, with bytes equal, with a move in the middle, and with rows
  left out between two parts that follow each other.
- *GLM-5 on the CPU*: a conversation across growth, rejected drafts with replay, checkpoints kept and dropped, two forks of one checkpoint that grow
  apart, a failure while a later layer is staged: equal to the same without growth.
- *Cost, as recorded work and not as time*: launches, and bytes copied, of a decoded token are the same at 1,000 and 5,000 rows, scores set
  aside; the memory allocated per token grows only with blocks; copied rows across resizes and live bytes (256 to 257 rows, a large reserve, retained checkpoints) are within the bounds above; and a conversation of many
  steps holds a number of buffers that doesn't depend on its length.
- *Planted mistakes* for each rule.

*Measured once the GPU is free:* time per decoded token against `n`, before and after.

### Piece 7: `residual` and a small GLM-5

Two steps, each with its own review: the family, then a made-up model that runs from tokens to logits on the GPU.

**The contract, made exact.** Today's text leaves open what a GPU needs: divisions or reciprocals, the order of sums, and where a product and a sum are joined. With `R(…)` for a rounding to `f32`, and
`S` streams:

| Part | Arithmetic |
| ---- | ---- |
| Flat norm | `z = x · m`, `m = (Σ x² / (S·D) + norm_eps)^-1/2` over a row's `S·D` values widened to `f32`, in the order of MLX's `rms_norm` (one pass up to 4096 values, else its loop); `f32` at the end |
| Mixes | A row alone: MLX's `gemv` of one row, for a matrix stored by outputs. [Piece 8](#piece-8-prompt-chunks) adds chunks |
| Scaled mixes | `mix · scale + base` |
| `pre`, `post` | `1 / (1 + exp(-v)) + eps`, and `2 / (1 + exp(-v))`, with a fast `exp` |
| Row softmax | `e = exp(v - max)`, fast; `e · (1 / Σ e) + eps`, the sum in order |
| Balance | Columns: times `1 / (Σ + eps)`, the sum over rows as a SIMD group adds its lanes. Then `rounds - 1` times: rows, times `1 / (Σ + eps)`, the sum and `eps` in order; and columns again |
| `eps` in all of these | `f32(n · f32(1e-9))`, for the config's number rounded to `n` billionths in `f64` (nearest, ties to even), before it is an `f32`. That isn't always `f32(eps)`, so the config keeps `n` |
| Input | `T` of one nested sum in `f32`, from the last stream inwards: `fma(pre[0], x[0], fma(pre[1], x[1], … pre[S-1] · x[S-1]))`. Then `base`'s RMS norm |
| Write-back | `T(T(T(post[s]) · output) + T(mixed))`, where `mixed` starts as `T(comb[0][s]) · x[0]` and adds each next stream's `T(comb[t][s]) · x[t]` with `fma` |
| Merge | Streams added in order in `f32`, times `R(1/S)`, `T`. Then `base`'s RMS norm |

- Whether `mix · scale + base`, `e · reciprocal + eps` and `1 / (…) + eps` are joined into one rounding, and in which order the balance's column sums add, is settled by captures (below) that cancel, and is written out in the kernels, so that a
  compiler can't choose.
- The CPU follows the same order and reciprocals, with its own `exp`.
- `balance` runs a lane per stream, so more than 32 streams are `Unsupported` on Metal. Any width `D` works.
- *Bytes are claimed* for `S = 4` and a `D` that is a multiple of 4. A reference computes other shapes in another way (divisions, the setting's own `eps`, a sum from the first stream on), which isn't reproduced: there rheon's answer is this contract's.
- *Sizes.* `S · D`, `(2 + S) · S`, the matrix's length and the kernels' 32-bit positions are checked before anything is recorded, on both backends. A call without rows is fine; a width or a count of zero isn't.

**On Metal.** `start` is a kernel that copies a row into each stream. `merge` is a kernel, then the norm. `enter` is five launches: the flat norm (a kernel of `base` that reads `T` and writes `f32`), the product, the mixes to `pre`, `post` and `comb`, the input, and the norm.
`exit` is one. `step` is `exit` then `enter`, as one transaction: if `enter` fails, `exit` is taken back. The CPU checks both before it records either. A fused kernel comes later, once measured, and has to give the same bytes. `Plain` is `base`'s norm and addition. The mix is two buffers of the batch. Everything is
checked before anything is recorded, with checks that the CPU shares, and a call that fails records nothing. Rows are independent: `ExactResidual` is claimed for both kinds
once tests show it.

**Fixtures for the balance.** MLX's operations don't give its bytes. A generator of rheon's computes the formula above in a small kernel of its own, for made-up rows, and those fixtures run always. What they can't show is that the formula is the
reference's. So the same rows also go through the reference, once, and what comes out is compared; inputs and outputs of that stay out of this repository, like all captures. The byte claim for the balance, and so for `enter`, is made
once that comparison has passed, and says so here. The flat norm, the product, the nested sums and the write-back (in MLX a product of `[S, S]` by `[S, D]`) have MLX fixtures.

**The small GLM-5.** The tests of `arch-glm5` make a model of a few layers of each kind, with made-up weights. They become generic over the backend, and run on the CPU (as now) and on Metal (macOS), each with the same
weights, plan, store and caches. Today's weights don't fit that: matrices become `bf16` for `bf16` activations (and quantized scales `f32` for `f32` ones), what a family keeps in `f32` stays so, and index keys and latents get an even width, so that their rows are whole words. `ExactOn` isn't claimed on Metal: `FeedForward`'s exact form isn't.

- *Compared with the CPU:* logits after a prompt, after decoded tokens, and after verified rows; every layer's activations where they differ, so that a mistake is found at its layer. Tolerance is per layer type, measured over seeds
  before it is fixed, and a planted mistake in each family has to exceed it. Route ids and their order are equal, with weights whose scores have margins; route weights are within tolerance.
- *Compared with itself, bytes:* a step of several sequences against each alone; decoding again after a restore; a rejected draft replayed; two forks; experts evicted and loaded again; the same steps on two queues.
- *With `kv-contiguous`*, across a real growth of a slab, and in `bf16` and `f32`, with 4-bit and unquantized weights, stacked and not.
- *Failures:* a failed expert load, a token that isn't in the vocabulary, a step that is cancelled between segments: no state changes, and the next step is as if it hadn't been.

**Tests of the family.**

- *Bytes:* the first streams; `eps` at half a billionth and on both sides of it; the flat norm at 16 to 16,384 values; mixes of 1 to 6 streams (as `gemv`'s cases change); the input sum, with terms that cancel so that its order and joins show; the write-back, the same; merges; the
  balance at 1 to 20 rounds, large and small mixes, equal ones, and where `exp` saturates; whole `enter` and `exit` at `S = 4`, `D = 4096`. `bf16` and `f32`.
- *Rows:* several rows against each alone; odd widths, where a write could reach a neighbour; an `exit` into other memory than it reads; `step` against `exit` and `enter`; a `step` whose `enter` fails, on a batch that already has work, which stays.
- *Against the CPU* within tolerance. *Recorded commands* say what they read and write. *Planted mistakes* for each choice in the table.

### Piece 8: prompt chunks

Today a prompt chunk is computed as if its rows were decoded, and latent attention records every row's launches one after another: about
15 launches a row, 7,700 for 512 rows of one layer. The bits differ from the reference's too, because it computes a chunk
of over 16 rows with products of all its rows. This piece gives both: the reference's bits, and few launches. They go
together, as a product of many rows is what makes a chunk fast.

**What differs in a chunk.** The arithmetic of everything else stays the same, whether it reads one row (SwiGLU, layer norm, head weights, combination, embedding) or earlier ones too
(convolution, recurrence, pooling). The output norm of delta attention has another form in the reference, whose bits are the same.

| Part | Decoded row | Prompt chunk of `R` rows |
| ---- | ---- | ---- |
| Quantized products | Stored, each row alone | By the limits, as today; delta attention's six input products are tiled as one stack, if they share a layout |
| Key and value maps of the heads | One row | One batch of all heads over the whole chunk. MLX splits a rounded forward product only if it isn't in a batch, so these are never split, though a head alone might be |
| `q` and `k` of delta attention | `T((x · r) · D^-1/2)` and `T(x · r)`, `r = (Σ x² + 1e-6)^-1/2` | `T((x · m) · D^-1)` and `T((x · m) · D^-1/2)`, `m = (Σ x² / D + 1e-6 / D)^-1/2` |
| Index gate, router logits, mixes of hyper-connections | `gemv` of one row | One matrix product of `R` rows, in the case MLX's selector gives |
| Route weights | Unbiased scores in pick order, divided by their sum plus `1e-20` if normalized and `k > 1`, then scaled | The same for up to 64 picks, if fixtures say so |
| Head | One row | By how many rows are projected: `Stored` for the last row alone, the limits for more |
| Latent attention | One row at a time, over the keys it reads | In groups of up to 512 rows, below |

**Grouping (`core`).** A dense product's reduction depends on how many rows the logical product has, and not on how many the call has:

```rust
/// How a product with a dense matrix adds its terms.
pub enum Grouping {
    /// As a product of one row.
    Row,
    /// As a product of this many rows, which is at least how many the call has.
    Rows(NonZeroUsize),
}
```

- *The logical product decides once*: its shape, layout and batch choose the case, the parts along `K` and the width of keys. A slice of its rows keeps all of that. So one row of a group isn't a group
  of one row: alone, 64 heads by 2,051 keys split along `K`, and in a batch they don't.

- `MoeRouter::route`, `Residual::enter` and `step`, and `LatentArithmetic` (for the gate) take one. The architecture resolves it from the step's shape,
  as it does weight arithmetic. Expert parallelism doesn't split any of these.
- `DeltaArithmetic` gains `norms: Lengths` (`Length` or `MeanSquare`, the two rows of the table) and `stacked: bool`, as in `SwigluParams`.
- A backend picks the *case* (`gemv`, split along `K`, or whole) and the number of parts from the grouping, and runs the rows it was given in it. Within one
  case, rows don't change each other, so a chunk can be computed in pieces. Tests prove that against the same rows of one unsliced call of MLX, not against a row alone.
- `Size` in `base` gains whether the product is in a batch. The head maps set it, and stay outside the groups below: they are products of the whole chunk.
- *Rounded quantized products* (feed-forward layers, projections) get all rows of their logical chunk in one call, as a step has them. That is part of the families' contract, so their rows are the grouping. `ExactFeedForward` is claimed for it.
- *The exact forms* are claims at a fixed grouping: the same rows, in the same logical chunks and groups, give the same bits however they are scheduled. The traits say so.
- The CPU ignores groupings, and follows the two forms of `q` and `k`.
- Products with *unquantized* matrices in a chunk stay row by row: no checkpoint we run has them outside the parts above. Not claimed.

**Latent attention.** `Chunk` gains `together: bool`. Rows that attend together are `Staged`, and are computed as the reference computes a group:

- *Every row reads all its keys* (the group's last row has at most `topk`, or there is no index): MLX's fallback for attention. `T(T(scale) · q)`; one product of `[rows · heads, latent]` with the group's
  `last` keys, where `last` is how many the last row has; scores of later keys are set to the least finite value of `T`; MLX's softmax over `last`; one product with the keys. Both products' case is that of `rows · heads` rows.
  Claimed for heads and widths that take the fallback, as 64 heads by 512 do.
- *Otherwise* each row has `topk + block - 1` places (`topk` without a tail), also an early row that reads all its keys: those in order. Other rows have their best blocks' keys, best first, then the tail. Empty places come last. They gather key
  zero, as in the reference (so if that key isn't a number, neither is the row), and their scores are `-1e30` in `T`. Products are one per row, in a batch, so they aren't split along `K` unless the group has one row.
- *Blocks.* The group's scores are one product of `[rows · index heads, dim]` with the pooled keys of all blocks that the group's last row completes; then each head's term is rounded to `T`, and 32 heads are added in `f32`, neighbours first, as
  for decoded rows. A row only ranks its own complete blocks. (A reference sets the others to `-1e30` and drops any that it picks. That is the same unless a block scores NaN or less than that, which isn't claimed.)

`GLM-5` makes groups of 512 rows from the chunk's start. The size is part of the profile (`ProductLimits`), since it decides bits at the edges; 512 without one.

**Pieces and memory.** A group is run in batches of rows that fit a budget of scratch, in the group's case. For 512 rows of 64 heads over 2,051 keys, all at once would take 1.1 GB for gathered keys and 270 MB for
scores and weights. No launch is recorded per row. Bytes don't depend on the budget, and a test changes it.

- *A row's workspace* is 2.6 MB for its keys, scores and weights, and grows with blocks: at 25,000 it adds 1.6 MB of index-head scores (the product is run in ranges of blocks if that is too much) and 0.3 MB of scores and ids; partial sums besides,
  where products split. A batch has as many rows as fit 64 MiB (a constant), and at least one: at 100,000 tokens that is 14 rows, so 37 batches a group.
- *One workspace per call*, sized for the largest batch and used by one batch after another in the same encoder, as scratch is today. So it doesn't grow with the number of groups.
- *The chunk's own buffers* aren't in the budget. A chunk of 2,048 rows has four of `[2048, 64, 512]`, 134 MB each, and the plan holds its activations besides. Two of the four go when rows are copied to head order in place of both
  orders being kept. What a chunk needs is reported before it runs, so that a caller can pick its size.
- *Choosing in batches.* Ranking and merging take `[rows, blocks]` scores and each row's count. The chunk that ranks compares each block with every other of its 1,024, so 25,000 blocks and 512 rows are 13 billion comparisons a
  layer. The order is total, so how it is found doesn't change the answer. Smaller chunks with more merges, and a sort of tiles with a merge of the best, are timed against it before one is kept.
- *Batched products.* `Gemm` gains a batch of matrices (MLX's `gemm` takes one in its grid), and the logical rows, outputs and batch that choose the case. So a last range of one block isn't taken for a product of one output.
- *Keys* are read where the cache has them ([Piece 6](#piece-6-kv-contiguous)), and gathered per batch.
- *Scratch comes from a pool.* Zeroing the chunk's own buffers on the host would take longer than the attention. `Backend` keeps
  allocations that a batch has finished with, by size, and hands them out again without zeroing: up to a limit, the rest is freed. A family may only read what its own launches wrote. Tests fill the pool with
  NaN and 0xFF first. Buffers that `alloc` returns stay zeroed.
- *The step's own buffers* (`[R, heads · latent]` and the like) are pool scratch too.

**Experts.** A layer's step takes every expert that the chunk touches at once, and fails if there are more than the store has slots: a chunk of a few hundred tokens may touch most of the 288. So a long prompt doesn't run at all today
unless the store holds a whole layer. Waves fix that:

- `ExpertStore` gains `request_some(layer, ids)`: leases for as many of the ids as it can pin now, from the first on, and `Error::Pinned` if that is none. `OnDemand` does that under the lock that it takes today.
- The architecture's callback at the router's boundary reads the route, as today. If all experts fit, nothing changes. Otherwise it takes a wave, records `moe_experts` for its picks in a batch of its own on the same queue, waits for it, drops the
  leases, and goes on with the rest. Only the picks that the plan gives this rank are computed, so a pass that splits a block keeps its ownership.
- *Where results go.* All waves write one buffer of the layer, `[picks, hidden]`, cut into [parts](#piece-6-kv-contiguous) of a wave each, and joined when the last is done. It is bound with its picks' rows and positions as a value that the `Moe` block
  takes, combines in the route's order, and drops. So nothing is copied together. Where the buffer can't be cut (an odd number of odd `bf16` rows isn't whole words), each wave has a buffer of its own, and the combine takes several parts, as it can today: it copies them together, so both are counted. For 2,048 rows of 8 picks of 4,096 `bf16` values it is 128 MiB, which the report of what a chunk needs includes.
- A wave that fails, or finds no slot, is the callback's error: it poisons the step, as a failed read does today, and nothing publishes. Every wave before it has completed, so no slot stays pinned.
- Slots that others pin shrink a wave, and don't stop it unless none is left.
- No bits change: a pick's don't depend on the other picks (`ExactMoe`), and the chunk's choice of weights is made once.

The host still waits at each router and for each wave (Phase 3 removes that), and each expert is three launches, about 900 a layer. Host time for routes, loads and recording, and GPU time, are measured apart.

**Logits.** A prompt needs its last row's only. The plan says which rows its `Head` projects, the last or all, and `ResidualMerge` and `Head` run on those; today every row is projected. `Choices` gives the head's arithmetic for that many rows.

**Order of work.** The waves come first, as a prompt needs them. The fixtures are next, as they can still change the plan: each line of the first table; the order of `argpartition` with masked scores, over `[rows, blocks]`; the sum of route weights; groups of 1, 2, 8, 16, 17, 31, 512, 513 (a group of one row) and 520 rows, each against slices of it, down to one row; value maps at a shape where a head alone would split. Then delta attention, the router, the pool, latent attention, and last the mixes of piece 7.

**Claimed** on the class of GPU that was measured, for 4- and 8-bit matrices in groups of 64 with `bf16` scales, and the limits' coverage: whole prompt chunks of over 16 rows, accepted whole: every hidden row, every state and cache after it, and the logits that are asked for (the last row's, or all).

**Tests.**

- *Bytes* against MLX on the same GPU: each part, then whole layers over chunks of 17 rows up to several groups; a chunk that crosses `topk` in the middle of a group, at a group's edge, and one that starts past it; chunks that start in the middle of a block, over a cache; with and without a tail;
  fewer and more blocks than 1,024; `rows · heads` on both sides of each case of the selector; router logits on both sides of 2,048 tiles; `q` and `k` whose two forms differ.
- *Batches of any size* give the same bytes: budgets of one row, two, all; ranges of blocks with one block left over, and near-cutoff picks; a real group of one row against a batch of one; rows out of two chunks of two sequences aren't grouped.
- *Padding:* ids, scores, picks and outputs across `topk`, over a cache, with poisoned scratch and a key zero that isn't a number.
- *Whole:* a made-up model of four streams, with matrices in groups of 64 and layouts that its limits cover, over 513 rows, with the last row's logits and with all, and a decoded token from each cache. *State:* a chunk from a window and state that aren't zero, and the decoded token after it. Route weights for one pick, unnormalized, and at a near tie.
- *Waves:* fewer slots than a chunk's experts, one slot, slots that another caller pins, picks of one row in several waves; a wave that ends inside a word, with its peak of live bytes; parts that are gone once their layer has completed; a block that a pass has split; a failed load in the last wave; the same bytes as all at once.
- *The pool:* poisoned memory everywhere; nothing is handed out while a batch, recorded or submitted, still holds it; a failed recording returns it; the limit.
- *Against the CPU* within tolerance, and short prompts (16 rows or fewer) unchanged.
- *Cost, as recorded work:* launches of a group don't depend on its rows but for batches; live bytes of several groups in one unfinished batch stay in the budget, and a row over the budget runs alone.
- *Planted mistakes* for each choice.

*Measured once the GPU is free:* time per prompt token at several context lengths, and where it goes.

*Not in this piece.* Chunks that overlap, or run layer by layer (Phase 5); fewer launches for experts, which are measured first; attending together in verified rows.

## Execution model

- **Plan reuse.** Plans are built and validated once per shape. How much lowering can be replayed per token is
  measured in Phase 2 (see [Dispatch boundaries](#dispatch-boundaries)).
- **Lanes.** Each plan stage is bound to a lane: GPU queue, I/O pool, NIC or CPU. From Phase 3, lanes are
  joined by completions, never by host waits (Phase 2's synchronous router boundary is the one exception).
- **One host round trip per MoE layer, no queue drains.** The target shape of a MoE layer, in one continuous
  command stream:
  1. the GPU writes the picks and gates to shared memory and signals a completion;
  2. the host, on that completion, submits each owning peer its rows without blocking, as soon as the route
     is known, and issues demand reads for local misses and predicted prefetches for later layers; a request
     the channel can't take yet (no credit) is kept and retried without holding up local work;
  3. the GPU waits on the local experts' completion, then runs them;
  4. the GPU waits on each peer reply's completion, then combines and goes on to the next layer.

  Sending early is a measured optimization, not a rule: on the first target, staging the request later
  shortened local work but lengthened the peer branch more, and decode got 15% slower. A scheduling change is
  judged by the latest branch finish time per layer, not by the branch it shortens. A GPU-side wait is allowed
  only on a producer that progresses independently of the waiting queue: an I/O lane,
  or a peer reply whose producing work isn't queued behind any wait for it (a serving rank encodes the work for a
  peer's request on a queue, or at a position, that no wait for its own replies blocks). Otherwise submission is
  gated on the host, asynchronously ([Completion points](#completion-points)). Nothing else in the layer,
  attention included, reads a value back to the host. Phase 2 stays synchronous; this shape is Phase 3's.
- **Dependencies come from the architecture.** Each architecture declares what its router depends on (GLM-5's
  picks depend on the layer's own attention output, so nothing routes early) and its canonical reduction order.
  Lookahead from an earlier hidden state is a prediction and drives prefetch only.
- **Keep the queue fed.** Measured on the first target, the GPU lowers its clock on short kernels and gaps of
  about 2 ms. The host encodes ahead, across layer and step boundaries, wherever the plan's dependencies and the
  one-outstanding-step rule allow; the profiler records gaps and clock state, and measured gaps decide how far
  ahead to encode.
- **Multi-row forwards.** The decode window (the most rows one forward takes: the sum of each participating
  sequence's rows, its draft plus one for verification) is a plan parameter; width sweeps on each target decide
  how wide to go. A step whose sequences together exceed the window is split into several forwards in sequence
  order, each within the window. One sequence's verification never exceeds it on its own: with a window of W
  rows, drafts are capped at W − 1 tokens when they are staged (a verify step reads the held token and the draft, so
  it stages one token more than the draft. `StepShape::Verify { draft }` counts the draft; the check that compares the two
  changes with the [plain engine](plans/02-plain-engine.md)'s driver).
- **The expert call is the main cost.** Each expert-running rank's call (lease lookup, the host–GPU handoff, the
  expert kernels) costs far more than its weight traffic. Candidates, compared on a resident layer working set
  with lease safety, exact outputs and the multi-launch path kept as a fallback: bookkeeping without per-call
  copies or allocation (removing two per-call copies is the one measured so far: −2.5%), a fused expert launch per
  layer, GPU-side resident lookup, and a completion instead of a host–GPU handshake. On the measured two-rank run,
  shrinking it on one rank was estimated to save about half of what shrinking it on both would, since the slower
  branch changes from layer to layer.
- **Prefill overlaps across chunks.** Prefill runs layer-major over chunks. Where the dependencies allow, the next
  chunk's attention runs while the current chunk's experts are computed, locally or on a peer.
- **The host never blocks** (from Phase 3). The CPU enqueues ahead and reacts to completions; it never blocks a
  layer waiting on the GPU. It isn't entirely off the critical path: on a demand miss, its time from route
  ready to read issued counts toward token latency. The prototype's profile shows per-layer host overhead is a
  large share of decode; how much of it this removes is measured from Phase 2 on.

## Expert streaming

The store contract is portable: a lease gives the backend a readable expert buffer, however it got there (a
direct read into GPU-visible memory, or a staged upload). What follows is the first implementation, for
GLM-5's MLX-quantized experts on macOS and Metal:

- **Repacked records.** `rheon-repack` writes one contiguous, 16 KiB-aligned record per expert (all 9 ranges)
  with a manifest and checksums, which removes per-range requests. Whether that raises throughput is measured,
  not assumed: alignment alone adds at most 288 KiB per expert.
- **Reads.** `F_NOCACHE` + `pread` from a fixed pool of reader threads, in 512 KiB–2 MiB chunks (to be swept).
  Direct storage-to-GPU reads (Metal's `MTLIOCommandQueue`), which complete as GPU-visible events, are the
  alternative to measure against it.
  Two priority lanes, demand before prefetch, with in-flight dedup. `F_NOCACHE` keeps reads out of the file cache,
  but pages already there may still be used.
  A host may have several devices holding copies or shards of the records; each read goes to the device with
  the least in flight that holds it.
- **Mapped files or direct reads.** Start with direct reads for streamed experts. Mapping suits start-up, and models that
  fit in memory.
  - *Control.* The store knows the current picks, predicts later ones and decides what stays. The OS knows none of that.
  - *Memory.* Copying an expert out of a mapped file can leave a second copy in the file cache, beside the slot's.
  - *Timing.* A mapped page that isn't in memory is read when it is first touched, which stalls whoever touched it.
  - *Errors.* Creating a mapping can fail with an ordinary error. A failed page read later can end the process (`SIGBUS`),
    while a failed direct read fails only its load.
  - *The simple baseline.* `SourceReader` borrows bytes from any `TensorSource`, which may be a mapped checkpoint, and
    `OnDemand` copies them into slots.
  - *Measure both.* Phase 3 compares them under memory pressure on the same traces. Both start from the same cache state,
    with the same slots and record layout. It records stall time, bytes physically read, page-ins and memory. Mapped reads
    may only ship as a streaming path if they also pass the failed-read gate.
- **Slots.** Free → Loading → Ready. Pins are `Lease`s (see
  [Expert slots and leases](#expert-slots-and-leases)). Optional per-layer partitioning. `mlock` of the slot
  pool is optional and subject to the wired-memory limit.
- **Zero-copy.** On unified memory, reads land directly in GPU-visible memory (Metal shared storage). There,
  zero-copy is a gate item: GPU reads must observe slot refills without a copy.
- **Policies and predictors.** LRU, phase LFU and Least-Stale; router lookahead (local, or hints from the rank
  that routes) and previous-token predictors. All are type parameters of the store.
- **Subsets.** An expert mask (for example from pruning) removes experts from routing and storage. It composes
  with any store and changes the model, so outputs are compared against a reference run with the same mask. Checkpoints
  without the pruned experts are in [Pruning and training](#pruning-and-training).
- **Accounting.** `proc_pid_rusage` disk-read bytes against requested bytes, to detect read amplification.
  This is exposed through `rheon-observe`.

## Pruning and training

None of this is built. It lists what the rest of the design must leave room for.

### Pruned models

- **Layers may have different numbers of experts.** A mask hides experts. A pruned checkpoint leaves them out. Today
  `Glm5::load` refuses a layer whose count isn't the config's, and that check goes.
- **An expert has two numbers.** Its *id* is the one it had before pruning. Its *index* is where the checkpoint keeps it.
  Routes, leases and placement use ids. The catalog maps ids to indices, and the router maps its rows to ids before it
  chooses. An architecture whose ties go to the lower id, as GLM-5's do, needs that: mapping later would be too late. Without
  a map, the two are the same.
- **Combine order** stays the architecture's. Where it goes by expert (`CombineOrder::ExpertId`), it goes by id.
- **Product limits** use the number of experts that the reference stacked. A reference may keep the full stack under a mask.
  So a compact checkpoint records that number per layer, and `Choices` reads it there instead of from the config.
- **Choosing what to prune** takes scores and output sizes from a calibration run. An observer reads them and changes no
  output.

### What can be trained

| Mode | What changes |
| ---- | ---- |
| Adapters, one layer at a time | Adapters. Each layer learns to match a target, alone |
| Adapters, the whole model | Adapters. Gradients walk back through all layers |
| Direct | Base weights, in either of those ways |

**Adapters** are kept apart from base weights, in memory and on disk. A product takes an optional one beside its matrix, as
it takes its weight arithmetic. The contract says where its term is added and rounded. Without adapters, outputs equal the
plain engine's bit for bit.

**Backward passes** are optional, like exact forms. A backend without them still runs the model, and an engine that trains
on it doesn't compile. A family's backward pass gives two things:

- *Input gradients.* For `Y = X·Wᵀ` this is `dX = dY·W`, with the weights that the forward pass used. `matmul_transposed`
  computes it.
- *Parameter gradients.* This is `dW = dYᵀ·X`, added up over every use. Nothing computes it yet. Adapters need the same, also
  inside fused expert calls.

**A layer can run alone.** Today GLM-5's plan starts at the embedding, and a stage that ends one sublayer also enters the
next. A plan also has to cover one layer, or a range. A layer run alone is given, and owns or pins until it ends:

- its residual streams, position, and the cache or recurrent state it starts from;
- the chunk's choices of weights and, for a replay, its picks.

A fresh run, for example after an update, makes its own route. A replay keeps the picks, but not as constants: their
weights depend on the router's input through its scores and their normalization. For pick `i`, the gradient of its weight is
`dot(dY, output_i)`, and it flows on through the router, even if the router isn't trained.

The layer returns its output streams and the gradients asked for. Values kept in `Bindings` aren't enough, since they can be
replaced and don't hold state.

**Expert leases are taken again for the backward pass,** so a long walk can evict experts in between. Its picks are known, so
its reads can be planned. A step can keep values and commit nothing to its sequence.

**Order.** A training configuration supports the walk it offers: backward, one layer, or a range. Demand reads are right in
any order. A predictor may give no hints.

**Across ranks,** the rank that owns a pick gets its weighted output gradient, and returns its input gradient. `Exchange`
only carries rows forward, and only a test implements it.

### Model identity

State and caches depend on the model that made them. Today that is checked by whether two `Arc`s are the same, so only within
one process, and an expert's key is its layer and number. Each version of a model gets an identity that lasts, covering its
architecture and config, weights, expert map, mask, adapters and product limits.

- Saved state with another identity is refused, and expert stores keep identities apart.
- A version never changes. A training step makes a new one.
- A forward pass, its recomputation and its backward pass all hold one version. So weights can't change between them.

### Writing base weights

Base weights are read-only unless the user asks for direct training.

- **Direct training saves a new checkpoint.** The save creates its directory and fails if there is one, so it can't land on
  the source, whatever path names it.
- **Overwriting the original is a separate, explicit call:** `.enable_base_weight_modification()` on the builder. No
  default, config file, environment variable or other mode turns it on. Only the builder and engine types that it returns
  have a method that replaces a checkpoint. A type can't tell whether two paths are the same file, which is why a plain
  save only creates.
- **A checkpoint becomes current all at once.** One manifest names its weight files, config and expert map, by name, size
  and checksum. All files are written under new names and synced, then their directory. The new manifest is then renamed
  over the old one on the same filesystem, and the directory is synced again. Until then the old version is the current
  one, and after that the new one.
- **A reader takes one version,** when it opens the manifest. The old files stay until no reader can still be opening them.
  Mapped files stay valid, as files are replaced and never edited.
- **A save that isn't finished is never loadable.** Today's reader takes every shard it finds in a directory without an
  index. So a new version's files are written where that search doesn't look. A first save creates its directory, marks it
  unfinished and syncs both the mark and the parent directory before it writes any weights. A marked directory is refused,
  and the mark goes after the manifest is in place. The directory is synced once more before the save reports success, so
  that a crash can't bring the mark back.
- **Copies elsewhere,** such as repacked records or another device's, name the identity they were made from. One that
  doesn't match is made again.

How weights are held while they train is open: few-bit weights are usually too coarse for small updates, so a save may have
to quantize again, and what doesn't fit in memory may have to be streamed.

### Checks

- Gradients against numerical ones, in `f32` on the CPU. For an adapter `B·A` with `B` zero and `A` not,
  outputs don't change and the gradient of `B` isn't zero. One case has several picks and no ties, and checks the gradient
  that flows through the router.
- A pruned checkpoint, renumbered or not, equals the full one under the same mask. One case has a tie whose order
  renumbering would change, and one has a chunk whose arithmetic the smaller count would change.
- A layer run alone from saved inputs equals its part of the full run, also after its experts were evicted.
- State of another identity is refused. A first save that stops early leaves no checkpoint or a whole one. A replacement that
  stops early leaves the old or the new one, also where the source had no index. A reader that opened the old manifest before a
  replacement gets the old one.
- Without `.enable_base_weight_modification()`, replacing doesn't compile, and saving to the source under another name for
  it fails and changes nothing.

## Cluster

- **Topology.** `rheon-topology` describes hosts (memory budget, accelerator, storage devices with measured
  read rates) and links between them. Placement (which rank owns which experts, which sequences each rank runs
  attention for) is computed from it or given explicitly, and checked against each host's budget when the engine
  is built. Nothing assumes two ranks or fixed roles: any rank may route, serve experts, or both. Expert-cache
  budgets are what each host has left after its resident share (dense weights, KV and activations on a routing
  rank), so they are usually unequal.
- **`transport-jaccl`: an adapter over `jaccl-rs`.** `jaccl-rs` (crates.io, MIT OR Apache-2.0) is the RDMA
  layer, on `librdma-rs`; rheon owns no verbs code. rheon's exchanges run over its `Channel`, with rheon's own
  versioned message format. The adapter maps the group's exchanges onto `jaccl-rs` channels (one per exchanging
  pair while a channel links exactly two ranks, as in 0.2.1; that limit is being lifted) and checks at build
  time that the `Topology` has a link for every pair that exchanges. A group is one failure
  domain, and every member has a control path regardless of whether it exchanges experts (a rank in pure data
  parallelism may have no exchange channel): the group's control connection (TCP, as `jaccl-rs`'s side
  channel) carries an abort to every member, and a fault on any of a rank's channels aborts the group:
  - **`Channel`.** Point-to-point requests with correlated replies, one-way messages, non-blocking submission
    and credit-based flow control. A message travels as segments of the receiver's slot size, up to the maximum
    the receiver announces at setup (at most `u32::MAX` bytes). Both ends run `jaccl-rs` with the same channel
    version. Measured: a 16 KiB request with an 80 KiB reply takes 31.6 µs median and 42.8 µs p99; a 132 KiB
    request with a 1 MiB reply takes 173 µs, or 157 µs with the reply written straight into the caller's buffer.
  - **Completions.** `Channel::poll` reports readiness only; the data is claimed separately. One host lane per
    channel is its single event consumer: it drains `poll`, claims and validates each reply, then resolves one
    host `Signal` per ticket. Dependent batches wait on the paired `Completion`, so peer exchanges use the
    existing completion model.
  - **Bounded failure.** Every job carries an absolute deadline, and every channel call gets one derived from
    it. An `AbortHandle` aborts from another thread, and the channel's TCP control connection carries aborts to
    the peer. A failed transfer, an abort, a timed-out claim of a submitted request, or a submit, send or reply
    timing out after part of its message went out poisons the channel. Outcomes that don't poison are handled by
    kind: a claim that isn't ready (`WouldBlock`) is retried; a claim into a buffer that's too small claims the
    same ticket again into a larger one; a submit, send or reply that timed out before anything went out may be
    resubmitted; an idle `serve` or a `flush` timeout leaves the channel usable. A `close` that times out
    aborts the peer and still frees the channel. On poisoning, every rank in the group fails its active and
    queued jobs, waits until no destination can still be written, and only then frees buffers; recovery is a
    coordinated restart of the group.
  - **Local errors aren't transport faults.** Only transport faults and expired deadlines poison the group.
    An error in work overlapped with an in-flight exchange (a cancelled sequence) lets the exchange finish: the
    channel's event consumer keeps draining its tickets, the reply is claimed into its retained buffer and
    released, and the error surfaces after. A serving rank that can't compute a request (a rejected or failed
    request) sends a correlated error reply, so the requester never waits into its deadline. Either way the
    group keeps serving.
  - **Buffer ownership.** Request payloads are borrowed only for the submitting call. A reply can be written
    straight into caller memory (`submit_into`, `unsafe`): that memory belongs to the channel until a claim of
    the ticket returns anything but `WouldBlock`, `detach` returns, `close` returns or dropping the channel
    finishes, including after an abort. rheon wraps it in a network-job range type that pins its buffer like a
    lease and releases it only at one of those points; the contents are unspecified until a claim succeeds, so
    received data is published only then. Today `DeviceBuffer` has no host-access guard and `Batch::retain`
    takes only expert leases, so the range type is new work.
  - **Ordering per exchange.** A rank sends its request once its router completes. The serving rank starts
    compute when the request arrives and replies once compute completes. The requester joins the reply with its
    local compute before combine. With expert and data parallelism together, a rank that both routes and serves
    merges its own rows and a peer's request into one expert call per layer when the rows are compatible and
    the request is there in time.
- **Expert parallelism** is a plan pass, with ownership from the placement.
- **Data parallelism by sequence** is a separate plan pass: each rank runs whole steps for its own sequences.
  With replicated weights it stands alone. With expert parallelism also present, each rank runs attention,
  dense layers, router and head for its own sequences while routed experts stay expert-parallel.
- **`transport-inproc`** emulates N ranks in one process, so every parallelism pass is tested on the CPU
  backend with any rank count and uneven budgets. Where it can, it runs `jaccl-rs`'s `fake` links, which enforce
  Thunderbolt's rules.

## Testing and conformance

- `rheon-conformance` holds golden fixtures per op family and per architecture, with exact and tolerance
  modes, and reference runs: model, weights, inputs, settings and capability set, with the outputs they
  produced. Sources: the prototype's reference runs (emitted ids and logits; per-layer tensors, routes and cache
  state at fixed positions for debugging), and Metrale's Python golden generators (DSA, KDA, MoE, MTP).
- Reference runs come from the prototype at a recorded revision, taken when a phase needs them. A capture is
  used once two captures of the same run are bitwise equal. Captured tensors stay out of this repository (they
  derive from model weights and inputs that aren't public).
- The CPU backend is the reference for op fixtures. Every backend must pass the same suite.
- Composition invariance ([Capabilities and composition](#capabilities-and-composition)) is tested per
  capability: on the CPU backend with emulated ranks for every supported combination, and on hardware for the
  combinations each phase ships.
- Full-model parity needs streamed experts: the routed experts alone are ≈159.5 GiB. The model-parity gates
  therefore use per-layer fixtures and a full-model run with a minimal synchronous on-demand expert reader.
- Tests run with `cargo nextest`.
- Hardware benchmarks need exclusive access to the hosts and links under test, and must be coordinated with
  anything else using them. Every run verifies its live path early and aborts fast on a wrong one.

## Exactness

Exact mode means: for the same model, weights, inputs, settings and expert mask, rheon's emitted ids and
logits are bitwise equal to a reference run of the prototype, through prefill, decode and continuation from a
checkpoint, and every valid composition of capabilities gives the same bits
([Composition invariance](#capabilities-and-composition)). Each architecture defines its arithmetic
contract: its canonical reduction order and the rules below. GLM-5's is the prototype's MLX + custom-kernel
path, which fixes the MoE combine:

- Expert outputs are BF16 per pick. Under expert parallelism, each rank's per-pick outputs are restored to
  their original pick positions before combining. Ranks never pre-sum partials, since that changes
  floating-point association; this is what makes expert parallelism invariant.
- Contributions accumulate in ascending expert id, ties by pick position. Each contribution is
  `bf16(weight_f32 × f32(y_bf16))`, and the accumulator is rounded to BF16 after every add. The shared expert
  is added after the routed sum.
- The router breaks equal scores by lower expert id, as the reference's fused router does.

For any architecture, exact mode rules out changes to its contract's association order or kernel choice. For
GLM-5 that means, as validated on the prototype: stable per-chunk and per-row shapes, no reduction split across
hosts (no split-K, no all-reduce of partial sums), and tensor parallelism, if ever added, only by output columns
joined with gathers. Expert parallelism is exact because each expert's output is computed whole on one host and
combined in the contract's order. MLA's latent cache is shared across heads, so it can't be partitioned by
head.

The CPU reference and fused Metal kernels use per-op tolerances in `rheon-conformance` until exact kernels
exist. The numeric bounds (per op, per dtype) are set when each op's first fixtures are cut, from the measured
spread of the reference against itself and an f32 recomputation, and gate that op's CPU reference.
Determinism (identical bits across runs) and batch invariance (results independent of batch composition)
are tested separately. The CPU backend already combines in the same expert-id order.

## Toolchain and lints

- `rust-toolchain.toml` pins Rust 1.100.1 (minimal profile plus rustfmt and clippy). Edition 2024.
- Workspace lints: `unsafe_op_in_unsafe_fn` deny; `missing_docs` and `unused_imports` warn; clippy `pedantic`
  warn, with `must_use_candidate` and `missing_errors_doc` allowed; `undocumented_unsafe_blocks` and
  `unwrap_in_result` warn; `unused_trait_names` and `empty_loop` deny. `clippy.toml` accepts `MoE` and `SwiGLU` in docs.
- CI on `macos-latest`: `cargo fmt --check`, `cargo clippy --all-targets --all-features -- -D warnings`,
  `cargo nextest run --all-features`, and `cargo test --doc` (nextest doesn't run doctests, which hold the
  compile-fail checks).

## Phases

Sizes count authored code. Vendored or imported code (for example MLX kernels) is tracked separately: it can
dominate LoC while saying little about numerical debugging or multi-host integration. Sizes from Phase 2 on are
budgets, not schedules, re-estimated as each phase lands.

**Performance baseline.** Where the prototype can run a matched configuration (same capability set, hardware,
workload, cache state and configuration), a phase compares with it on the same hardware. Where it can't (single-host
runs of a model the prototype only ran on two hosts, combinations it never built), the baseline is rheon's own
plain engine from Phase 2, and capabilities are judged by paired runs with the capability on and off. Where turning a
capability off makes the run infeasible (no streaming means the model doesn't fit), the control is the nearest
feasible one, named in the decision record (for example, the synchronous on-demand reader instead of the
streaming store). Before a phase starts, a decision
record fixes its target, the workload, the cache state, the metric and the noise rule (a repeated pair of
identical runs). Removable time is measured with those paired toggles; profiles attribute non-overlapping
critical-path intervals, never sums of per-rank medians, and attribute each parallel branch per layer: a layer
takes as long as its slowest branch, so a branch's gain is what it removes from the layers where it is the slower
one, and a measured toggle must exercise the code path the runs actually use. No phase ships slower than its baseline.

| Phase | Scope | Size (authored LoC) | Gate |
| ---- | ---- | ---- | ---- |
| 0 | Workspace scaffold: workspace, lints, CI, skeletons for `core`, `plan`, `backend-cpu` and the facade | ~1–2k | CI green. Done (`aaac95f`) |
| 1 | Reference runs and profile from the prototype (plus fixes to its capture tooling); `conformance` loading of captured tensors | ~1–2k | Captures of emitted ids and logits, and of per-layer tensors, routes and cache state at fixed positions, for the runs Phase 2 debugs against, with inputs, settings and prototype revision recorded; two captures bitwise equal. A critical-path profile (non-overlapping intervals, ≥ 90% of p50 step time attributed) plus paired on/off runs that rank capabilities by the time they remove |
| 2 | The plain engine: one host, one sequence, resident experts plus a synchronous on-demand reader behind a synchronous router boundary ([Step IR](#step-ir)). `core`, `plan`, `backend-cpu`, `backend-metal` (vendored MLX kernels), `quant-mlx`, `weights-safetensors`, `layers-*`, `arch-glm5`, `sched-single`, `kv-contiguous` | ~25–35k | (a) Bit-exact full-width per-layer fixtures for every layer type (dense, KDA, DSA/MLA, MoE, MTP head). (b) Full-model run bitwise equal to the reference (emitted ids, logits). (c) Per-op tolerance bounds for the CPU reference fixed and passing ([Exactness](#exactness)). (d) `arch-glm5` sets GLM-5's combine order (`CombineOrder::ExpertId`) on every route it produces; two rows picking different experts, with a clamp that changes the result, match the reference; a fused residual step equals exit then enter bitwise; split, fused and (from Phase 4) expert-parallel outputs agree bitwise with a nonzero shared expert. (e) Diagnostic: host time per expert call with every expert resident, and GPU time per layer against its weight traffic, against the recorded baseline; p95 CPU time per layer per token for encoding and commit, and what replay or re-encoding costs. (f) `observe` marks from the start: sampled per-layer marks on one clock across host threads (route ready, loads done, outputs ready; send and reply marks defined here and validated in Phase 4), GPU gaps and clock state, thread placement (performance or efficiency cores), pool counters |
| 3 | Single-host capabilities: `experts-ssd` (one or more devices), `cache-policy`, `predict`, `repack`, expert subsets, `checkpoint`, `resources`; independent lanes replace Phase 2's host wait at the router ([Step IR](#step-ir)) | ~10–15k | Composition invariance for every supported combination. Replaying recorded demand and prefetch traces, with the workload, starting cache state and metric fixed in the decision record: exposed demand-stall time per token ≤ 50% of the baseline's on the same traces: a matched prototype replay whenever one is feasible, otherwise rheon's synchronous on-demand reader. Zero-copy refill under an existing GPU view. A failed read, and a cancellation, on each shipped read path (including direct storage-to-GPU reads if shipped) leave the layer output untouched and resolve every waiter; a failed fill followed by a request for the same expert starts a new load that succeeds, while the old lease still observes the failure. Checkpoint → restore → decode bitwise. A child forked from a shared-prefix checkpoint continues bitwise equal to a run that prefilled its whole prompt. Admission refuses a configuration that doesn't fit. Masked runs equal masked reference runs. On qualification runs, complete `observe` counters show at most one routing readback per streamed MoE layer and zero queue drains (a structural check; speed is judged by the timed comparisons). Admission counts the peak live buffers of local overlapped work, tested with budgets just below and above the required peak |
| 4 | Multi-host: `topology`, `transport`, `transport-jaccl`, `transport-inproc`, `parallel-expert`, `parallel-data` | ~8–12k | Composition invariance with 1–4 emulated ranks and uneven budgets, with a changing, device-produced route each step on independently progressing lanes, joined through a `transport-inproc` peer. With three emulated ranks: an idle rank, a rank with no exchange channel (pure data parallelism), and a link failing while another exchange is outstanding; every member, including the one with no exchange channel, fails within the deadline. On hardware, outputs equal the single-host engine. Bounded failure: a link unplugged with a receive outstanding, and a live peer that never answers, each fail active and queued jobs on every rank within the job deadline plus a stated teardown bound, with no buffer reused while the NIC or GPU may still access it. A requester cancelling during an in-flight exchange, and a serving rank rejecting a request, each fail only that work and are followed by a successful exchange in the same group. Send and reply marks validated, paired across hosts with a per-link clock-offset estimate: peer compute is attributed separately, and wire time and wake-up are reported as one residual with its uncertainty, unless independent transport and scheduler timestamps support splitting them. Executed pick rows are counted by owner, in prefill and decode, including a rank that owns none of a step's picks: no rank computes experts it doesn't own. Admission covers exchange buffers, tested with budgets just below and above the required peak |
| 5 | Batching, speculation and prefill: `sched-batch` (lockstep, then continuous and pipelined), chunk-overlapped prefill, `spec-mtp` (within a sequence, then batched verification with row-to-sequence mapping and per-sequence draft lengths), `kv-paged`, the decode window as a plan parameter | ~8–12k | Every sequence in a batch equals its solo run, with batches of changing membership. `spec-mtp`: rejection at the first token, an interior prefix and full acceptance, each followed by checkpoint → restore → ordinary decode, bitwise equal to serial greedy decode including the correction token and continued state; speed measured as wall time per committed token on realistic continuations; an EOS drafted and confirmed by the target commits EOS, and a restore after it produces no tokens and runs no forward pass; a drafted EOS rejected in favour of a non-EOS target token emits that correction and continues bitwise equal to solo decode. Prompt windows equal serial prefill bitwise, a short chunk included. If overlap or `spec-mtp` isn't shipped because it doesn't pay, its gates are closed by the recorded measurement. Chunk-overlapped prefill, if shipped, is bitwise equal to serial prefill, and its profile shows the overlap actually happening; admission covers its peak buffers, tested just below and above. A step of several sequences exactly filling the decode window runs as one forward; one row over splits into two forwards, with outputs unchanged. Separately, a single sequence whose drafter proposes W or more tokens has its draft capped at W − 1 at staging, and its verify step fits one forward |
| 6 | More architectures, `backend-cuda`, `dyn`, `serve` | ~30k+ | Per feature, with the same composition-invariance rule |

Hardware validation, not code generation, is the bottleneck. Every phase stops on the first inequality.

## Prior art and sources

All are permissively licensed. When vendoring, keep the original copyright notices and record where the code
came from.

| Source | License | What to take |
| ---- | ---- | ---- |
| `ironbark-experts` 0.6.1, `ironbark-engine` 0.6.1 | MIT OR Apache-2.0 | Streamer base: strided `experts.bin`, whole-record `F_NOCACHE` reads, slot states, atomic pins, two-lane loader, in-flight dedup, `Records` trait, zero-copy MLX payloads |
| `turbospark-streaming` 0.11.0 | MIT | Chunked reads over parked threads, `proc_pid_rusage` I/O accounting, `mlock` of aligned slots, LFU with decay |
| `metrale-*` 1.0.0-beta-preview | MIT OR Apache-2.0 | Crate-split template; GLM-5 CUDA kernels (Phase 6); `ExpertLru` (pread pool, priorities, tickets, epoch pins); speculative policies (adaptive K, MTP gate); Python golden generators |
| `mlx-native` | Check before vendoring | Command scheduling pattern |
| MLX, mlx-c | MIT | Kernels for `backend-metal` |
| `jaccl-rs` 0.2.1, `librdma-rs` 0.1.0 | MIT OR Apache-2.0 | Dependencies, not vendored: `Channel` and collectives over Thunderbolt RDMA, and the verbs bindings beneath them |
| libp2p | — | Builder and transport-composition pattern (inspiration only) |

## Risks

1. **Abstraction against fusion.** Speed comes from fusing across module boundaries. Keep plan blocks coarse
   and resist turning the IR into a general compiler.
2. **Bit parity without MLX's runtime.** `backend-metal`'s vendored MLX kernels must reproduce the reference's
   dispatch, tiling, reduction order and compilation exactly ([Metal backend](#metal-backend)). Per-layer
   fixtures and the out-of-process oracle find drift early.
3. **Metal kernel engineering** for MLA/DSA, KDA and quantized MoE is the largest single effort.
4. **RDMA is a dependency.** Verbs bindings and the channel belong to `librdma-rs` and `jaccl-rs`, and rheon
   pins their released versions. Apple RDMA offers UC queue pairs with `IBV_WR_SEND` only; that constraint lives
   in those crates.
5. **Combinations.** Architecture × backend × quantization × capabilities grows quickly. Supported combinations
   are listed and built in CI; invalid ones have compile-fail tests; composition invariance is the one rule every
   combination is tested against.
6. **Compile times** from deep monomorphization. Mitigated by thin generics and only the combinations enabled
   by features.
7. **A messy reference.** The prototype is experimental and no longer developed. Comparisons record the
   revision they ran against, and a capability enters rheon only once the prototype has shown it exact and
   measured its effect.
8. **Memory.** The full model never fits; parity, tests and benchmarks all depend on streamed experts.
9. **Agnosticism without a second target.** All hardware tests run on one cluster at first. Emulated ranks with
   uneven budgets and `Topology` fixtures for other shapes keep the code honest until a second target exists.

## Open questions

- Placement: derive expert ownership and sequence assignment from the `Topology`'s measured rates, or take them as
  given at first?
- Offline `.metallib` or runtime compilation as the shipped path, once both are qualified.
- Repacked record format: alignment, manifest schema, checksum algorithm.
- Checkpoint format and its versioning.
- Async runtime for `serve` (tokio is the assumption), kept out of the data plane.
- MSRV policy. The toolchain is pinned to 1.100.1, but no `rust-version` is declared yet.
