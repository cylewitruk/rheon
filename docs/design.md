# rheon: design and plan

Status: draft, revised 2026-12-02: rheon is a hardware- and model-agnostic engine of composable capabilities,
verified against `dmlx-engine` by comparing outputs for the same inputs. Phase 0 (workspace scaffold) is
implemented; nothing beyond it yet.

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
- Memory safety: `unsafe` lives only in FFI and backend crates, each block with its invariant written down.
  `rheon-core`, `rheon-plan` and the facade currently `#![forbid(unsafe_code)]`; that is a default, to be lifted
  if a measured optimization needs it.

## Non-goals (for now)

- Training or autograd.
- A general graph compiler. The plan IR stays coarse (blocks, not ops).
- Backends other than CPU and Metal before Phase 6.
- Compatibility with `dmlx-engine`'s wire protocols, file formats, checkpoints or code structure. rheon has its own;
  the two engines meet only at inputs and outputs.

## Proving ground: dmlx-engine

`dmlx-engine` (Python + MLX) is where features, strategies and optimizations are tried first, on GLM-5.3-Flash and
two Macs. It is an experimental codebase, not a specification. rheon takes from it:

- **Which capabilities are worth building**, from measured effects;
- **reference outputs**: for the same model, weights, inputs and settings, rheon's outputs must equal
  `dmlx-engine`'s ([Exactness](#exactness));
- **a performance baseline**: the same capability set on the same hardware and workload.

rheon reimplements each capability from its idea and its reference outputs, not by porting `dmlx-engine`'s
structure, and adopts one only once `dmlx-engine` has shown it exact and its effect measured.

### Capabilities proven there

Numbers are `dmlx-engine`'s (branch `perf/mtp-integration`, `docs/perf-plan.md` and `docs/saturation-design.md`,
2026-12-01/02) on its first test cluster. They rank work and set baselines; they don't shape rheon's interfaces.

| Capability | Evidence in `dmlx-engine` | rheon crate |
| ---- | ---- | ---- |
| SSD expert streaming: slot pool, pinned leases, demand and prefetch reads | Runs a model whose routed experts (≈159.5 GiB) exceed both hosts' memory; ~6 GB/s per host measured (0.85 GB/s when this design started) | `experts`, `experts-ssd` |
| Several storage devices per host, reads routed to the least-loaded | A mirror on an external NVMe with least-in-flight routing | `experts-ssd` |
| Cache policies | Phase LFU (used in the measured runs) and Least-Stale (implemented) | `cache-policy` |
| Prefetch from router lookahead, including hints from another rank | Hints sent by the routing rank, together with two other serving-side cuts: +5% (n1) and +16% (n4) decode | `predict` |
| Expert subsets (pruning masks applied at load and routing) | HOPE keeps 144 of 288 experts per layer: 9.79 tok/s decode against 6.04 unpruned (n8) | `experts` |
| Expert parallelism with weighted ownership | Ownership as data (6:9, 8:7, 7:8); a synthetic resident-model test shows outputs equal single-rank. Its full-model runs always use both ranks | `parallel-expert` |
| Lockstep batched decode | n8: 6.04 tok/s decode unpruned against a profiled 312 ms/token at n1; every sequence equal to its solo run | `sched-batch` |
| Two-batch pipelining | Opt-in; slower so far (3.77 against 4.46 tok/s batched at n4) | `sched-batch` (later) |
| Attention data-parallel by sequence, one merged expert call per layer | −5.4%, −6% and −8.4% span at n8, n10 and n12 (HOPE; the n10 and n12 runs also change ownership); unmerged calls were slower | `parallel-data` |
| MTP speculative decoding, verification with rollback | Within one sequence, a two-token verify step costs ~1.65× a serial step for ~1.8 accepted tokens; MTP inside batches is not built yet | `spec-mtp` |
| Durable checkpoints, resume and forks | Restore then continue matches uninterrupted decode bitwise | `checkpoint` |
| Fewer host syncs per layer (deferred attention syncs) | Opt-in, exact | `backend-metal`, lanes |
| Replies received straight into the destination buffer | ~3% decode and prefill, measured together with vectorized reply handling | `transport-jaccl` |
| Memory admission and pressure guards | Refuses configurations that don't fit; stops on swap growth | `resources` |
| Critical-path decode profiler | Per-rank attribution of compute, reads and waits | `observe` |

Where time goes there, for ranking: in an older serial profile the routing host's GPU was 21% busy, with ~45 ms
per token in short gaps waiting on host submission; in the best batched runs both GPUs sit near their lowest
clocks and decode is bound by expert reads, the cross-rank wait and per-layer overhead. Read throughput is no
longer the gap it was; misses (policy, prediction, pool memory) and host overhead per layer are.

### First targets

These are the first configuration rheon is tested on, not assumptions in its design:

| Target | Value |
| ---- | ---- |
| Model | GLM-5.3-Flash. 45 layers: 34 KDA linear attention, 11 DSA sparse MLA. mHC hyper-connections, first 3 layers dense, 42 MoE layers, 288 experts, top-8, sigmoid + bias routing (n_group 1), MTP head |
| Weights | MLX 4-bit affine, group 64. One expert is 14,155,776 B, stored as 9 tensor ranges; routed experts total ≈159.5 GiB |
| Hardware | Two Apple silicon hosts (64 GB and 48 GB unified memory) over Thunderbolt 5 RDMA, each with an internal SSD, one with an external NVMe |

Reference code in `dmlx-engine`, for the ideas behind each capability:

| Concern | Path (under `runtime/src/tensorfold`) |
| ---- | ---- |
| GLM-5 model (KDA, MLA/DSA, MoE, MTP, caches, weights) | `families/glm5_next/` |
| Other architectures | `families/{qwen3_5,qwen3_5_moe,nemotron_h,deepseek_v4,gemma4,…}` |
| Expert streamer, slots, reads | `streaming/pool.py`, `streaming/hostsync/` |
| Cache policies (phase LFU, Least-Stale) | `streaming/cache_policy.py` |
| Router lookahead | `streaming/lookahead.py` |
| Expert parallelism | `streaming/expert_parallel.py`, `streaming/authority.py` |
| Checkpoints | `streaming/checkpoint.py` |
| Decode profiler | `streaming/profile.py` |
| Custom kernels | `kernels/` |

| Concern | Path (repository root; on `perf/mtp-integration` until merged) |
| ---- | ---- |
| Batched decode | `src/generation_steps.py`, `docs/interleaving-design.md` |
| Attention data-parallel by sequence | `src/attention_dp.py`, `docs/attention-dp-design.md` |
| Expert exchange over a message channel | `src/glm_expert_channel.py`, `src/glm_expert_server.py` |
| Reference runs and their comparison | `research/experiments/batch_check.py` |

## Design principles

1. **Architectures describe a plan; backends compile and run it.** A model crate never launches kernels. It
   emits a step plan of coarse blocks (attention decode, MoE block, norm + residual), which the backend lowers
   to fused executables.
2. **Op families are opt-in traits, checked at compile time.** If a backend lacks an op a model needs, the
   build fails. Composite families have defaults built from primitive ones (`MoeBlock` = `MoeExperts` then
   `MoeCombine`), so a new backend works on day one and gets fast by overriding blocks with fused kernels.
   Primitive methods are required, so a backend can't claim a family it doesn't implement.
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
| `Exact` mode | exact kernels for this architecture and quantization (`B: ExactKernels<A, Q>`): deterministic, and independent of batch width and composition | the plan's shapes are ones those kernels cover |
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
| `Architecture<B>` | Generic parameter, set with `.with_model::<Glm5Next>()` |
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
  Blocks inserted by a pass (dispatch, exchange, combine) are lowered by that pass's crate. Lowerers implement
  `Lower<B, S>` and compose as tuples tried in order, sharing one `Bindings` table.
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
  aliases (`type Glm5Metal = Engine<Glm5Next, metal::Backend, …>`).

## Crate layout

All crates are named `rheon-*`. The `rheon` facade re-exports them behind cargo features (`metal`, `glm5`,
`jaccl`, …).

| Layer | Crates | Notes |
| ---- | ---- | ---- |
| Core | `core` (dtypes, tensor descriptors, errors, block-level step IR, all traits), `plan` (plan passes only) | No heavy dependencies. The IR lives in core because `Architecture::plan` returns it |
| Backends | `backend-cpu` (reference and tests), `backend-metal` (objc2-metal, vendored MLX kernels plus our own fused kernels, `MTLSharedEvent`), `backend-cuda` (cudarc; Phase 6) | A `backend-mlx` bootstrap path is an open question |
| Quantization | `quant-mlx` (affine, mxfp), `quant-gguf`, `quant-nvfp4` | |
| Weights | `weights-safetensors` (memmap2), `weights-gguf`, `repack` (aligned expert records) | |
| Layers | `layers-attn` (GQA, MLA, DSA), `layers-ssm` (KDA, GDN, Mamba), `layers-moe` (router variants, combine), `layers-mtp` | Default compositions per op family |
| Architectures | `arch-glm5`, `arch-qwen3`, `arch-nemotron-h`, … | Depend only on `core`, `plan` and `layers-*` |
| Experts | `experts` (tier combinators, expert subsets; the store trait, `Slot` and `Lease` are in core), `experts-ssd` (pread pool over one or more devices, chunking, slots, pins), `cache-policy` (LRU, phase LFU, Least-Stale), `predict` (router lookahead, local or from another rank; previous token) | |
| Cluster | `topology` (hosts, memory budgets, storage devices, links; placement), `transport` (trait), `transport-jaccl` (adapter over `jaccl-rs`), `transport-tcp`, `transport-inproc` (emulated ranks for CPU tests, on `jaccl-rs`'s `fake` links where possible), `parallel-expert`, `parallel-data` (attention data-parallel by sequence), `parallel-pipeline`, `parallel-tensor` | Parallelism crates are plan passes |
| KV | `kv-contiguous`, `kv-paged`, `kv-quant`, `kv-spill` | Composable as tiers |
| Scheduling | `sched-single` (latency), `sched-batch` (lockstep and continuous batching, pipelining), `spec-mtp`, `spec-ngram` | |
| Cross-cutting | `checkpoint`, `resources` (memory admission, pressure guards), `observe` (tracing hooks, profiler), `conformance` (golden fixtures, reference runs), `py` (PyO3; later), `serve` | |
| Optional | `dyn` (runtime selection adapter) | Later, on demand |
| Facade | `rheon` | Cargo features only |

## Core traits (sketch)

All in `rheon-core`, as scaffolded in Phase 0 (signatures abridged):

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

/// Primitive op families; outputs are `&mut`, so a leased (shared) expert buffer is never an output.
pub trait MoeExperts<Q: QuantFormat>: Backend {
    fn moe_experts(&self, batch: &mut Self::Batch, x: &Self::Buffer, experts: Vec<Lease<Self>>,
                   out: &mut Self::Buffer) -> Result<()>; // row i = expert i's output
}
pub trait MoeCombine: Backend {
    fn moe_combine(&self, batch: &mut Self::Batch, route: &Routing, parts: &[PickRows<'_, Self>],
                   out: &mut Self::Buffer) -> Result<()>; // restore to pick order, then combine
}
/// Composite family; the default is experts into scratch, then combine. Backends override with fused kernels.
pub trait MoeBlock<Q: QuantFormat>: MoeExperts<Q> + MoeCombine {
    fn moe_block(&self, batch: &mut Self::Batch, x: &Self::Buffer, route: &Routing,
                 experts: Vec<Lease<Self>>, out: &mut Self::Buffer) -> Result<()> { /* default */ }
}

pub trait Architecture<B: Backend>: Sized {
    type Config: DeserializeOwned;
    type State: SequenceState;
    fn plan(cfg: &Self::Config, shape: StepShape, ctx: &mut PlanCtx<'_, B>) -> Result<StepPlan<B>>;
    fn lower(&self, stage: &Stage, cx: &mut LowerCx<'_, B, Self::State>) -> Result<bool>; // false: not mine
}

pub trait ExpertStore<B: Backend>: Send + Sync {
    fn request(&self, layer: u16, ids: &[u16], prio: Priority) -> Result<Vec<Lease<B>>>; // pinned
    fn hint(&self, layer: u16, ids: &[u16]); // predictions, low priority
}

/// Outward API: object-safe, no generic methods. One sequence.
pub trait EngineApi: Send {
    fn prefill(&mut self, tokens: &[TokenId]) -> Result<()>;
    fn decode(&mut self) -> Result<TokenId>;
    fn reset(&mut self);
}
```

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

This is the slot-lifetime rule from `dmlx-engine`, enforced by ownership. Handles that a backend aliases
internally while encoding are retained until the batch completes.

### Step IR

The step IR (`rheon_core::ir`) lives in core because `Architecture::plan` returns it. A `StepPlan<B>` is built
for one `StepShape` (prefill chunk, decode batch or speculative verify). It holds stages (block + lane), and
each stage lists the `ValueId`s it reads and writes. The block types are embed, attention, router, MoE,
dispatch, local experts, exchange, combine, norm/residual and head. `rheon-plan` holds only the passes: a
`Pass<B>` trait, composed statically as tuples (`(A, B)` runs `A` then `B`; `()` is the identity).

- **Signatures.** Each block has a fixed operand signature: value kinds read and written, in order (e.g. `Moe`
  reads `[Activation, Route]`). `validate` rejects a stage whose operands don't match, such as swapped inputs.
  Values are tokens, activations, routes, pick sets (positions and expert ids) and per-pick outputs.
- **Lowering.** `lower::encode` validates the plan, then hands each stage to a tuple of `Lower<B, S>`
  implementations, the architecture first and then each pass's lowerer. They share a `Bindings` table mapping
  `ValueId`s to buffers, routes and pick sets. A stage that no lowerer owns is an error.

A prototype two-rank expert-parallel pass (`rheon-plan/tests/expert_parallel.rs`) rewrites `Moe` into dispatch
→ local experts ∥ exchange → combine, and lowers those blocks on the CPU backend with an in-process peer. The
tests check that local experts and the exchange don't depend on each other, that the combine depends on both,
and that the rewritten plan's output is bitwise equal to the single-rank plan's.

**Known gap: routes are host values at encode time.** `Bound::Route` and `Bound::Picks` hold host vectors,
the prototype injects the route before encoding, and both ranks run in one batch. In a real decode, the
router produces the route on the GPU during the step, so it can't drive expert requests while that step is
being encoded. Phase 2 needs this already, since even a synchronous on-demand reader needs the actual expert
ids before it loads weights. So Phase 2 adds a synchronous path: a `Step` encodes up to the router and
commits; the host waits, reads the route, loads the experts and encodes the rest as a continuation batch of
the same step; publication waits for every batch of the step. Phase 3 replaces the host wait with independent
lanes:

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
  advances, so staged state can't be separated from the batches that encode it. Phase 0 implements the
  single-batch form below. From Phase 2 a step may commit several segments in order (up to the router, then a
  continuation; [Step IR](#step-ir)):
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
    with the declared prefill or verify length.
  - A failed encode poisons the step, so it can't be submitted.
  - Every batch carries a backend-assigned `BatchId`. `submit` refuses a batch that was swapped out through
    `batch_mut` or `LowerCx::batch`.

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
  tokens (`dmlx-engine`'s `KDACache.keep` is the reference for the arithmetic).
- **Shapes.** Plans are built per `StepShape`: `Prefill { tokens }`, `Decode { sequences }` and
  `Verify { draft }`.

## Builder

```rust
let topology = Topology::from_file(&cluster_toml)?; // hosts, memory budgets, storage devices, links
let engine = rheon::Engine::builder()
    .with_backend(metal::Backend::new()?)
    .with_model::<glm5::Glm5Next>(&model_dir)?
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

## Execution model

- **Plan reuse.** Plans are built and validated once per shape. How much lowering can be replayed per token is
  measured in Phase 2 (see [Dispatch boundaries](#dispatch-boundaries)).
- **Lanes.** Each plan stage is bound to a lane: GPU queue, I/O pool, NIC or CPU. From Phase 3, lanes are
  joined by completions, never by host waits (Phase 2's synchronous router boundary is the one exception):
  - router output → expert I/O requests. On a demand miss this hop is on the critical path, since the read
    can't be issued until the ids reach the host. Prediction can hide it only when it hits;
  - I/O completion → the completion the MoE stage waits on;
  - the local expert partial runs while the remote exchange is in flight, then the results are combined.
- **The host never blocks** (from Phase 3). The CPU enqueues ahead and reacts to completions; it never blocks a
  layer waiting on the GPU. It isn't entirely off the critical path: on a demand miss, its time from route
  ready to read issued counts toward token latency. `dmlx-engine`'s profile shows per-layer host overhead is a
  large share of decode; how much of it this removes is measured from Phase 2 on.

## Expert streaming

The store contract is portable: a lease gives the backend a readable expert buffer, however it got there (a
direct read into GPU-visible memory, or a staged upload). What follows is the first implementation, for
GLM-5's MLX-quantized experts on macOS and Metal:

- **Repacked records.** `rheon-repack` writes one contiguous, 16 KiB-aligned record per expert (all 9 ranges)
  with a manifest and checksums, which removes per-range requests. Whether that raises throughput is measured,
  not assumed: alignment alone adds at most 288 KiB per expert.
- **Reads.** `F_NOCACHE` + `pread` from a fixed pool of reader threads, in 512 KiB–2 MiB chunks (to be swept).
  Two priority lanes, demand before prefetch, with in-flight dedup. `F_NOCACHE` only bypasses the file cache.
  A host may have several devices holding copies or shards of the records; each read goes to the device with
  the least in flight that holds it.
- **Slots.** Free → Loading → Ready. Pins are `Lease`s (see
  [Expert slots and leases](#expert-slots-and-leases)). Optional per-layer partitioning. `mlock` of the slot
  pool is optional and subject to the wired-memory limit.
- **Zero-copy.** On unified memory, reads land directly in GPU-visible memory (Metal shared storage). There,
  zero-copy is a gate item: GPU reads must observe slot refills without a copy.
- **Policies and predictors.** LRU, phase LFU and Least-Stale; router lookahead (local, or hints from the rank
  that routes) and previous-token predictors. All are type parameters of the store.
- **Subsets.** An expert mask (for example from pruning) removes experts from routing and storage. It composes
  with any store and changes the model, so outputs are compared against a reference run with the same mask.
- **Accounting.** `proc_pid_rusage` disk-read bytes against requested bytes, to detect read amplification.
  This is exposed through `rheon-observe`.

## Cluster

- **Topology.** `rheon-topology` describes hosts (memory budget, accelerator, storage devices with measured
  read rates) and links between them. Placement (which rank owns which experts, which sequences each rank runs
  attention for) is computed from it or given explicitly, and checked against each host's budget when the engine
  is built. Nothing assumes two ranks or fixed roles: any rank may route, serve experts, or both.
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
  produced. Sources: `dmlx-engine` reference runs (emitted ids and logits; per-layer tensors, routes and cache
  state at fixed positions for debugging), and Metrale's Python golden generators (DSA, KDA, MoE, MTP).
- Reference runs are captured from a pinned `dmlx-engine` source, recorded as a commit plus a hash of the exact
  tree used (its work is often uncommitted), and re-captured deliberately, never silently. Two captures of the
  same run must be bitwise equal before a capture is used.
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
logits are bitwise equal to a pinned `dmlx-engine` reference run, through prefill, decode and continuation from a
checkpoint, and every valid composition of capabilities gives the same bits
([Composition invariance](#capabilities-and-composition)). Each architecture defines its arithmetic
contract. GLM-5's is `dmlx-engine`'s pinned MLX + custom-kernel path, which fixes the MoE combine
(`streaming/authority.py`, `kernels/glm/flash/v1/moe.py` `moe_combine`):

- Expert outputs are BF16 per pick. Under expert parallelism, each rank's per-pick outputs are restored to
  their original pick positions before combining. Ranks never pre-sum partials, since that changes
  floating-point association; this is what makes expert parallelism invariant.
- Contributions accumulate in ascending expert id, ties by pick position. Each contribution is
  `bf16(weight_f32 × f32(y_bf16))`, and the accumulator is rounded to BF16 after every add. The shared expert
  is added after the routed sum.
- The router breaks equal scores by lower expert id, as the reference's fused router does
  (`kernels/glm/flash/v1/moe.py`).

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

**Performance baseline.** Where `dmlx-engine` has a matched run (same capability set, hardware, workload,
cache state and configuration, from a pinned source), a phase compares with it. Where it doesn't (single-host
runs of a model it only runs on two hosts, combinations it never built), the baseline is rheon's own plain engine
from Phase 2, and capabilities are judged by paired runs with the capability on and off. Where turning a
capability off makes the run infeasible (no streaming means the model doesn't fit), the control is the nearest
feasible one, named in the decision record (for example, the synchronous on-demand reader instead of the
streaming store). Before a phase starts, a decision
record fixes its target, the workload, the cache state, the metric and the noise rule (a repeated pair of
identical runs). Removable time is measured with those paired toggles; profiles attribute non-overlapping
critical-path intervals, never sums of per-rank medians. No phase ships slower than its baseline.

| Phase | Scope | Size (authored LoC) | Gate |
| ---- | ---- | ---- | ---- |
| 0 | Workspace scaffold: workspace, lints, CI, skeletons for `core`, `plan`, `backend-cpu` and the facade | ~1–2k | CI green. Done (`aaac95f`) |
| 1 | Reference runs and profile, from `dmlx-engine` (read-only use, plus fixes to its capture tooling); `conformance` loaders | ~2–4k | Reference runs for each capability rheon will build: inputs, settings, capability set, configuration and source hash recorded with the outputs; emitted ids and logits for every run, durable or not; per-layer tensors, routes and cache state at fixed positions for the runs Phase 2 debugs against; two captures bitwise equal. A critical-path profile (non-overlapping intervals, ≥ 90% of p50 step time attributed) plus paired on/off runs that rank capabilities by the time they remove |
| 2 | The plain engine: one host, one sequence, resident experts plus a synchronous on-demand reader behind a synchronous router boundary ([Step IR](#step-ir)). `core`, `plan`, `backend-cpu`, `backend-metal` (vendored MLX kernels), `quant-mlx`, `weights-safetensors`, `layers-*`, `arch-glm5`, `sched-single`, `kv-contiguous` | ~25–35k | (a) Bit-exact full-width per-layer fixtures for every layer type (dense, KDA, DSA/MLA, MoE, MTP head). (b) Full-model run bitwise equal to the reference (emitted ids, logits). (c) Per-op tolerance bounds for the CPU reference fixed and passing ([Exactness](#exactness)). (d) Diagnostic: p95 CPU time per layer per token for encoding and commit, and what replay or re-encoding costs |
| 3 | Single-host capabilities: `experts-ssd` (one or more devices), `cache-policy`, `predict`, `repack`, expert subsets, `checkpoint`, `resources`, `observe`; independent lanes replace Phase 2's host wait at the router ([Step IR](#step-ir)) | ~10–15k | Composition invariance for every supported combination. Replaying recorded demand and prefetch traces, with the workload, starting cache state and metric fixed in the decision record: exposed demand-stall time per token ≤ 50% of the baseline's on the same traces: a matched `dmlx-engine` replay where one exists, otherwise rheon's synchronous on-demand reader. Zero-copy refill under an existing GPU view. A failed read leaves the layer output untouched and resolves every waiter. Checkpoint → restore → decode bitwise. Admission refuses a configuration that doesn't fit. Masked runs equal masked reference runs |
| 4 | Multi-host: `topology`, `transport`, `transport-jaccl`, `transport-inproc`, `parallel-expert`, `parallel-data` | ~8–12k | Composition invariance with 1–4 emulated ranks and uneven budgets, with a changing, device-produced route each step on independently progressing lanes, joined through a `transport-inproc` peer. With three emulated ranks: an idle rank, a rank with no exchange channel (pure data parallelism), and a link failing while another exchange is outstanding; every member, including the one with no exchange channel, fails within the deadline. On hardware, outputs equal the single-host engine. Bounded failure: a link unplugged with a receive outstanding, and a live peer that never answers, each fail active and queued jobs on every rank within the job deadline plus a stated teardown bound, with no buffer reused while the NIC or GPU may still access it |
| 5 | Batching and speculation: `sched-batch` (lockstep, then continuous and pipelined), `spec-mtp` (within a sequence, then batched verification with row-to-sequence mapping and per-sequence draft lengths), `kv-paged` | ~8–12k | Every sequence in a batch equals its solo run, with batches of changing membership. `spec-mtp`: rejection at the first token, an interior prefix and full acceptance, each followed by checkpoint → restore → ordinary decode, bitwise equal to serial greedy decode including the correction token and continued state; an EOS drafted and confirmed by the target commits EOS, and a restore after it produces no tokens and runs no forward pass; a drafted EOS rejected in favour of a non-EOS target token emits that correction and continues bitwise equal to solo decode |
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
| `dmlx-engine` | — | The proving ground: capability ideas, reference runs and baselines; no code is ported |
| libp2p | — | Builder and transport-composition pattern (inspiration only) |

## Risks

1. **Abstraction against fusion.** Speed comes from fusing across module boundaries. Keep plan blocks coarse
   and resist turning the IR into a general compiler.
2. **Bit parity without MLX's runtime.** `backend-metal`'s vendored MLX kernels must reproduce the reference's
   dispatch, tiling and reduction order exactly. Per-layer fixtures find drift early; a `backend-mlx` bootstrap
   path is the fallback ([Open questions](#open-questions)).
3. **Metal kernel engineering** for MLA/DSA, KDA and quantized MoE is the largest single effort.
4. **RDMA is a dependency.** Verbs bindings and the channel belong to `librdma-rs` and `jaccl-rs`, and rheon
   pins their released versions. Apple RDMA offers UC queue pairs with `IBV_WR_SEND` only; that constraint lives
   in those crates.
5. **Combinations.** Architecture × backend × quantization × capabilities grows quickly. Supported combinations
   are listed and built in CI; invalid ones have compile-fail tests; composition invariance is the one rule every
   combination is tested against.
6. **Compile times** from deep monomorphization. Mitigated by thin generics and only the combinations enabled
   by features.
7. **A moving, messy reference.** `dmlx-engine` changes fast and its features are experimental. Reference runs
   are pinned and re-captured deliberately; a capability enters rheon only once `dmlx-engine` has shown it
   exact and measured its effect.
8. **Memory.** The full model never fits; parity, tests and benchmarks all depend on streamed experts.
9. **Agnosticism without a second target.** All hardware tests run on one cluster at first. Emulated ranks with
   uneven budgets and `Topology` fixtures for other shapes keep the code honest until a second target exists.

## Open questions

- A `backend-mlx` bootstrap path for early parity, or vendored MLX kernels in `backend-metal` from the start?
- Placement: derive expert ownership and sequence assignment from the `Topology`'s measured rates, or take them as
  given at first?
- MLX version pin, and how `backend-metal` vendors MLX kernels without falling behind upstream.
- Repacked record format: alignment, manifest schema, checksum algorithm.
- Checkpoint format and its versioning.
- Async runtime for `serve` (tokio is the assumption), kept out of the data plane.
- MSRV policy. The toolchain is pinned to 1.100.1, but no `rust-version` is declared yet.
