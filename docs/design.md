# rheon: design and plan

Status: draft, 2026-12-01. Phase 0 (workspace scaffold) is implemented, revised after two review rounds; nothing beyond it yet.

## Goals

- Fastest possible decode for large MoE models on Apple silicon, on one host and across a cluster, by keeping
  disk, CPU, GPU and NIC busy at the same time rather than taking turns.
- Modularity: every feature is its own crate, assembled through a typestate builder (the libp2p model), so a
  build only compiles what it uses and new architectures don't touch the core.
- **Full static dispatch.** The engine is monomorphized from the builder down to the kernel launch. Dynamic
  dispatch is an opt-in adapter crate, added later (see [Dispatch boundaries](#dispatch-boundaries)).
- Bit-exact mode: deterministic, batch-invariant execution as a config switch, enforced by a shared
  conformance suite across backends.
- Memory safety: `unsafe` lives only in FFI and backend crates, each block with its invariant written down.
  `rheon-core`, `rheon-plan` and the facade currently `#![forbid(unsafe_code)]`; that is a default, to be lifted
  if a measured optimization needs it.

## Non-goals (for now)

- Training or autograd.
- A general graph compiler. The plan IR stays coarse (blocks, not ops).
- Backends other than CPU, MLX and Metal before Phase 4.

## Where this comes from

rheon replaces the Python + MLX engine in `dmlx-engine` (`runtime/src/tensorfold`). That engine runs
GLM-5.3-Flash with SSD expert streaming and expert parallelism across two Macs. Its measurements are why this
design looks the way it does.

| Fact | Value |
| ---- | ---- |
| Model | GLM-5.3-Flash. 45 layers: 34 KDA linear attention, 11 DSA sparse MLA. mHC hyper-connections, first 3 layers dense, 42 MoE layers, 288 experts, top-8, sigmoid + bias routing (n_group 1), MTP head |
| Weights | MLX 4-bit affine, group 64. One expert is 14,155,776 B, stored as 9 tensor ranges |
| Cluster | M4 Max 64 GB (rank 0) and M4 Pro 48 GB (rank 1) over Thunderbolt 5 RDMA (MLX JACCL). Expert parallelism with ownership weights 6:9, about 75 exchanges per token |
| Throughput | 1.43–1.70 tok/s (0.59–0.70 s per token) |
| Fixed cost | About 0.45 s per token not spent on expert reads. Raw RDMA latency for 75 exchanges is about 0.4 ms, but that omits peer service time. The rest is per-layer host↔GPU syncs, dispatch, compute and peer service, not yet broken down |
| SSD | About 0.25 s per token of expert reads; 0.85 GB/s achieved against 8.6 GB/s raw |
| Expert memory | Routed experts total 42 × 288 × 14,155,776 B ≈ 159.5 GiB, more than both Macs together (112 GB). The full model always streams experts |
| Existing overlap | Expert loads already sync GPU↔host through shared events (`streaming/hostsync/`), and Max dispatches the Pro's work before evaluating its own experts (`streaming/authority.py`) |

What follows from this:

1. Measure before redesigning. The baseline already overlaps loads and the two ranks. On a demand miss the
   router must produce ids before the right read or peer request can be issued. And the 0.45 s includes real
   compute. Phase 2b profiles both engines before the Metal port is sized.
2. Find the cause of the 10× SSD gap. Rounding nine ranges out to 16 KiB pages adds at most 288 KiB to a
   13.5 MiB expert, so alignment alone can't explain it. Candidates are request count, queue depth and
   demand stalls. Recorded traces are replayed to decide (Phase 2a).
3. Overlap expert I/O, compute and the expert-parallel exchange where the profile shows they serialize.

Reference code in `dmlx-engine`:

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
  re-encoding. Slots, KV positions and completion values still change every token. Phase 2c measures this
  before Phase 3 relies on it.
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
| Backends | `backend-cpu` (reference and tests), `backend-mlx` (via mlx-c; parity and bootstrap), `backend-metal` (objc2-metal, vendored MLX kernels plus our own fused kernels, `MTLSharedEvent`), `backend-cuda` (cudarc; Phase 4) | |
| Quantization | `quant-mlx` (affine, mxfp), `quant-gguf`, `quant-nvfp4` | |
| Weights | `weights-safetensors` (memmap2), `weights-gguf`, `repack` (aligned expert records) | |
| Layers | `layers-attn` (GQA, MLA, DSA), `layers-ssm` (KDA, GDN, Mamba), `layers-moe` (router variants, combine), `layers-mtp` | Default compositions per op family |
| Architectures | `arch-glm5`, `arch-qwen3`, `arch-nemotron-h`, … | Depend only on `core`, `plan` and `layers-*` |
| Experts | `experts` (tier combinators; the store trait, `Slot` and `Lease` are in core), `experts-ssd` (pread pool, chunking, slots, pins), `cache-policy` (LRU, phase LFU, Least-Stale), `predict` (router lookahead, previous token) | |
| Cluster | `transport` (trait), `transport-jaccl`, `transport-tcp`, `transport-inproc` (emulated ranks for CPU tests), `parallel-expert`, `parallel-pipeline`, `parallel-tensor` | Parallelism crates are plan passes |
| KV | `kv-contiguous`, `kv-paged`, `kv-quant`, `kv-spill` | Composable as tiers |
| Scheduling | `sched-single` (latency), `sched-batch` (continuous batching), `spec-mtp`, `spec-ngram` | |
| Cross-cutting | `checkpoint`, `observe` (tracing hooks, profiler), `conformance` (golden fixtures), `py` (PyO3), `serve` | |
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

  Phase 2c tests that a failed read leaves the layer output untouched and resolves every waiter.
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
being encoded. Phase 2b adds the missing pieces, gated there:

- a device-produced route binding;
- a submission boundary at router completion: the host reads the route, then issues demand reads, the peer
  request and the MoE batch;
- the join tested on independently progressing lanes (separate queues, `transport-inproc` peer) with a
  changing route each step.

### Sequence state

- **Facade.** `EngineApi` stays a single-sequence, object-safe facade.
- **`SequenceState`.** Beneath the facade, each sequence owns its state: KV pages, recurrent state and its
  committed position. It provides `checkpoint`, `restore`, `stage(tokens)` and `publish(step, accepted)`.
- **Submission boundary** (`rheon_core::sequence`). A `Step<S, B>` owns one batch and every sequence it
  advances, so staged state can't be separated from the batch that encodes it:
  1. `Step::stage(&mut seq, tokens)` reserves a step: its `Pending` value holds positions and the pages it
     writes, while the committed state doesn't change. A sequence has at most one step outstanding, so its
     steps publish in order.
  2. `Step::encode` lowers a plan into the step's own batch. Lowering sees each sequence's committed state
     read-only plus its staged step (`LowerCx::sequences`).
  3. `Step::submit` commits that batch.
  4. `Submitted::finish(sequences, accepted)` waits for it. Only success publishes, for every participating
     sequence at once; failure discards them all.

  Guards on the step:
  - Membership is frozen once a plan is encoded, and a plan is encoded at most once.
  - Staged token counts must fit the plan's `StepShape`: one token per sequence for decode, or one sequence
    with the declared prefill or verify length.
  - A failed encode poisons the step, so it can't be submitted.
  - Every batch carries a backend-assigned `BatchId`. `submit` refuses a batch that was swapped out through
    `batch_mut` or `LowerCx::batch`.

  Cancellation never blocks. Dropping a `Submitted` whose batch hasn't resolved hands each step's pages to
  its sequence's retirement list; the sequence stays busy, so `stage` and `restore` are refused, until the
  batch resolves. Dropping a `Step` before submission discards its steps; its batch was never committed.
  A refused `restore` hands the checkpoint back.
- **Dropping a sequence mid-flight.** If both the `Submitted` and its `Sequence` are dropped before the
  batch resolves, the retired pages return to their pool early. This is deliberately not prevented by the
  queue owning retired state, which would need type erasure on the data plane. Memory safety comes from the
  memory-reuse rule instead: a pool must not reuse a page while its buffer is `in_use`, and queued commands
  keep it in use until they have run.
- **Commit.** Sparse attention can truncate in place (`Commit::Truncated`). Recurrent KDA state can't, so it
  answers `Commit::Replay`. The engine then restores the pre-verify checkpoint and re-runs the accepted
  tokens. `dmlx-engine` does the equivalent in `KDACache.keep`.
- **Shapes.** Plans are built per `StepShape`: `Prefill { tokens }`, `Decode { sequences }` and
  `Verify { draft }`.

## Builder

```rust
let engine = rheon::Engine::builder()
    .with_backend(metal::Backend::new()?)
    .with_model::<glm5::Glm5Next>(&model_dir)?
    .with_experts(|s| s
        .resident(gib(16))
        .then(ssd::Streamer::new().readers(16).chunk(mib(1)).aligned())
        .policy(PhaseLfu::default())
        .predictor(RouterLookahead::layers(2)))
    .with_cluster(jaccl::Transport::from_env()?, ExpertParallel::weighted([6, 9]))
    .with_kv(kv::Contiguous::default())
    .with_scheduler(sched::SingleSequence::greedy().deterministic())
    .with_speculation(spec::Mtp::adaptive())
    .with_observer(observe::Profiler::sampled())
    .build()?; // Engine<Glm5Next, metal::Backend, …>
```

## Execution model

- **Plan reuse.** Plans are built and validated once per shape. How much lowering can be replayed per token is
  measured in Phase 2c (see [Dispatch boundaries](#dispatch-boundaries)).
- **Lanes.** Each plan stage is bound to a lane: GPU queue, I/O pool, NIC or CPU. Lanes are joined by
  completions, never by host waits:
  - router output → expert I/O requests. On a demand miss this hop is on the critical path, since the read
    can't be issued until the ids reach the host. Prediction can hide it only when it hits;
  - I/O completion → the completion the MoE stage waits on;
  - the local expert partial runs while the remote exchange is in flight, then the results are combined.
- **Host stays off the critical path.** The CPU enqueues ahead and reacts to completions. It never blocks a
  layer waiting on the GPU. How much of the ~0.45 s fixed cost this removes is unknown until the Phase 2b
  profile.

## Expert streaming

- **Repacked records.** `rheon-repack` writes one contiguous, 16 KiB-aligned record per expert (all 9 ranges)
  with a manifest and checksums, which removes per-range requests. Whether that raises throughput is measured,
  not assumed: alignment alone adds at most 288 KiB per expert.
- **Reads.** `F_NOCACHE` + `pread` from a fixed pool of reader threads, in 512 KiB–2 MiB chunks (to be swept).
  Two priority lanes, demand before prefetch, with in-flight dedup. `F_NOCACHE` only bypasses the file cache.
- **Slots.** Free → Loading → Ready. Pins are `Lease`s (see
  [Expert slots and leases](#expert-slots-and-leases)). Optional per-layer partitioning. `mlock` of the slot
  pool is optional and subject to the wired-memory limit.
- **Zero-copy.** Reads should land directly in GPU-visible memory (Metal shared storage, or MLX managed
  payloads via `mlx_array_new_data_managed_payload`). MLX's managed-pointer constructor copies when wrapping
  fails (mlx v0.32.4 `array.cpp`). So zero-copy is a gate item: GPU reads must observe slot refills without
  a copy.
- **Policies and predictors.** LRU, phase LFU and Least-Stale; router lookahead and previous-token predictors.
  All are type parameters of the store.
- **Accounting.** `proc_pid_rusage` disk-read bytes against requested bytes, to detect read amplification.
  This is exposed through `rheon-observe`.

## Cluster

- **Phase 2b:** MLX distributed (JACCL) through mlx-c, so we're wire-compatible with the current setup and reuse
  a proven stack. mlx-c's distributed ops take `mlx_array`s and an `mlx_stream`. Handing a native Metal buffer
  and completion to them is unspecified, so Phase 2c prototypes it.
- **Phase 4:** our own `transport-jaccl` on Apple RDMA (`librdma.dylib`), with registered buffers to avoid
  the memcpy on each side. Apple TN3205 (checked in the second review round) documents UC queue pairs with
  `IBV_WR_SEND` only:
  - no immediate data, so each frame carries its sequence number and length in-band;
  - receives are preposted to match sends, which must agree on frame count (4 KiB frames);
  - a sender completion is local only and doesn't prove receipt. Receiver completion and disconnect handling
    are verified on the actual pair before this replaces JACCL.

  nuvec-distributed is a reference for the verbs bindings only. Its `SEND_WITH_IMM` framing was tested on an
  emulated fabric. This transport isn't wire-compatible with MLX.
- **Expert parallelism** is a plan pass, with ownership maps and weights as data.
- **`transport-inproc`** emulates N ranks in one process, so every parallelism pass is tested on the CPU
  backend.

## Testing and conformance

- `rheon-conformance` holds golden fixtures per op family and per architecture, with exact and tolerance
  modes. Sources: tensor dumps from `dmlx-engine`, and Metrale's Python golden generators (DSA, KDA, MoE, MTP).
- The CPU backend is the reference. Every backend must pass the same suite.
- Full-model parity needs streamed experts: the routed experts alone are ≈159.5 GiB, against 112 GB on both
  Macs together. Phase 1 therefore has two gates:
  - full-width per-layer fixtures (captured inputs, routes, expert tensors and outputs for each layer type);
  - a full-model continuation proof using a minimal synchronous on-demand expert reader.
- Tests run with `cargo nextest`.
- Hardware benchmarks need exclusive access to the Macs and must be coordinated with any evaluation running on
  them.

## Exactness

Exact mode is bitwise against `dmlx-engine` on the pinned MLX + custom-kernel path. It covers prefill, decode
and continuation from a checkpoint. It fixes the MoE combine to match the reference
(`streaming/authority.py`, `kernels/glm/flash/v1/moe.py` `moe_combine`):

- Expert outputs are BF16 per pick. Under expert parallelism, each rank's per-pick outputs are restored to
  their original pick positions before combining. Ranks never pre-sum partials, since that changes
  floating-point association.
- Contributions accumulate in ascending expert id, ties by pick position. Each contribution is
  `bf16(weight_f32 × f32(y_bf16))`, and the accumulator is rounded to BF16 after every add. The shared expert
  is added after the routed sum.
- The router breaks equal scores by lower expert id, as the reference's fused router does
  (`kernels/glm/flash/v1/moe.py`).

The CPU reference and fused Metal kernels use per-op tolerances in `rheon-conformance` until exact kernels
exist. The numeric bounds (per op, per dtype) are set when the Phase 1 fixtures are cut, from the measured
spread of the reference against itself and an f32 recomputation, and are part of the Phase 1 gate.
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
dominate LoC while saying little about numerical debugging or two-host integration. The Phase 1–3 sizes are
budgets, not schedules. They are re-estimated after one full-width GLM layer passes parity and Phase 2c has a
measured latency breakdown.

The baseline everywhere below is `dmlx-engine` at its frozen runtime, run on the same Mac with the same
routes, cache budget, initial cache state and context.

| Phase | Scope | Size (authored LoC) | Gate |
| ---- | ---- | ---- | ---- |
| 0 | Workspace scaffold: workspace, lints, CI, skeletons for `core`, `plan`, `backend-cpu` and the facade | ~1–2k | CI green |
| 1 | `core`, `plan`, `backend-cpu`, `backend-mlx` (mlx-c), `quant-mlx`, `weights-safetensors`, `layers-*` needed by GLM-5, `arch-glm5`, resident experts plus a minimal synchronous on-demand expert reader, `conformance`, `py` | ~25–35k | (a) Bit-exact full-width per-layer fixtures for every layer type (dense, KDA, DSA/MLA, MoE, MTP) on the MLX path. (b) Full-model bit-exact continuation proof against `dmlx-engine` (emitted ids, logits, routes, cache state) using the on-demand reader. The proof decodes uninterrupted from the prompt; checkpoint/restore parity is Phase 2a. (c) Per-op tolerance bounds for the CPU reference fixed and passing ([Exactness](#exactness)) |
| 2a | `repack`, `experts-ssd`, `cache-policy`, `predict`, `checkpoint`, `observe` | ~10–15k | Replay recorded demand and prefetch traces on each Mac's SSD, with the baseline's request arrival times. Compare nine ranges, one record and chunked records at matched queue depth. **Gate:** exposed demand-stall time per token ≤ 50% of the baseline's. **Secondary target**, reported until each SSD has a matched baseline: useful throughput ≥ 2.55 GB/s (3× 0.85), where useful means demanded bytes supplied by reads, divided by the replay interval; cache hits and unused prefetches don't count. **Zero-copy:** refill the same allocation under an existing GPU view and check buffer identity or copy instrumentation. Checkpoint → restore → decode stays bitwise |
| 2b | Expert parallelism over MLX JACCL; device-produced routes with a router-completion submission boundary; baseline profile | ~5k | The two-rank join runs on independent lanes with a changing, GPU-produced route each step (CPU: separate queues and a `transport-inproc` peer), bitwise equal to single-rank. Two-rank continuation proof matches. Both engines profiled, recording router-ready, read completion, per-rank compute, join time and p50/p95 token latency. Attribution follows each token's critical path in wall time, before taking percentiles (summing overlapping GPU, SSD and peer times doesn't count). The profile attributes ≥ 90% of p50 token time to named components |
| 2c | Metal prototype: one changing-route MoE layer across both Macs with stable buffer bindings, fresh completion values each token and a peer reply | ~3–5k | **Gates:** the peer reply matches a known output across changing routes and reused buffers (for the chosen handoff, native-buffer ↔ JACCL or an alternative); no host copies of activations or experts on the local path; a failed read leaves the output untouched and resolves every waiter. **Diagnostic budget:** p95 CPU time per layer per token on each rank ≤ 50 µs, covering route binding, encoding and commit, reported with route-ready-to-GPU-start wall time. Phase 3 is sized from these numbers |
| 3 | `backend-metal`: fused MoE and attention, event-driven lanes, replay as proven in 2c | re-estimated after 2c | Candidate p50 token latency ≤ baseline p50 / 1.5 (the 2b baseline), p95 no worse. Conformance per [Exactness](#exactness) |
| 4 | Own `transport-jaccl`, `spec-mtp`, more architectures, `backend-cuda`, `dyn` | ~30k+ | Per feature. `transport-jaccl`: send-only framing and receiver completion proven on the actual pair; unplugging with a receive outstanding gives a bounded-time error on both ranks. `spec-mtp`: accepted lengths 0, an interior prefix and the full draft, each followed by checkpoint → restore → ordinary decode, bitwise against the reference |

Hardware validation, not code generation, is the bottleneck. Every phase stops on the first inequality.

## Prior art and sources

All are permissively licensed. When vendoring, keep the original copyright notices and record where the code
came from.

| Source | License | What to take |
| ---- | ---- | ---- |
| `ironbark-experts` 0.6.1, `ironbark-engine` 0.6.1 | MIT OR Apache-2.0 | Streamer base: strided `experts.bin`, whole-record `F_NOCACHE` reads, slot states, atomic pins, two-lane loader, in-flight dedup, `Records` trait, zero-copy MLX payloads |
| `turbospark-streaming` 0.11.0 | MIT | Chunked reads over parked threads, `proc_pid_rusage` I/O accounting, `mlock` of aligned slots, LFU with decay |
| `nuvec-distributed` 0.16.0 | MIT OR Apache-2.0 | Apple RDMA verbs bindings over `librdma.dylib`, UC QPs, side channel. Its `SEND_WITH_IMM` framing was tested only on an emulated fabric and isn't used |
| `metrale-*` 1.0.0-beta-preview | MIT OR Apache-2.0 | Crate-split template; GLM-5 CUDA kernels (Phase 4); `ExpertLru` (pread pool, priorities, tickets, epoch pins); speculative policies (adaptive K, MTP gate); Python golden generators |
| `mlx-native` | Check before vendoring | Command scheduling pattern |
| MLX, mlx-c | MIT | Kernels for `backend-metal`, distributed API for Phase 2b |
| libp2p | — | Builder and transport-composition pattern (inspiration only) |

## Risks

1. **Abstraction against fusion.** Speed comes from fusing across module boundaries. Keep plan blocks coarse
   and resist turning the IR into a general compiler.
2. **MLX wants to own evaluation.** That conflicts with event-driven lanes, so `backend-mlx` is for parity and
   bootstrapping, and `backend-metal` is the fast path.
3. **Metal kernel engineering** for MLA/DSA, KDA and quantized MoE is the largest single effort.
4. **Apple RDMA** offers UC queue pairs with `IBV_WR_SEND` only, which constrains transport design.
5. **Test combinations** of architecture × backend × quantization. The conformance crate keeps this
   manageable.
6. **Compile times** from deep monomorphization. Mitigated by thin generics and only the combinations enabled
   by features.
7. **The speedup is unproven.** The baseline already overlaps loads and ranks. Phase 2b's profile and Phase
   2c's prototype must show where time goes before Phase 3 is sized.
8. **Memory.** The full model never fits; parity, tests and benchmarks all depend on streamed experts.

## Open questions

- Should `backend-mlx` bind mlx-c directly (bindgen) or build on an existing Rust MLX binding?
- MLX version pin, and how `backend-metal` vendors MLX kernels without falling behind upstream.
- Repacked record format: alignment, manifest schema, checksum algorithm. Should it be shared with `dmlx-engine`?
- Checkpoint compatibility with `dmlx-engine`, or a new format?
- Async runtime for `serve` (tokio is the assumption), kept out of the data plane.
- MSRV policy. The toolchain is pinned to 1.100.1, but no `rust-version` is declared yet.
