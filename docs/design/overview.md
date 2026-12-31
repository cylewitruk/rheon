# Overview

## Design documents

| Document | What it decides |
| ---- | ---- |
| [Overview](overview.md) | Goals, non-goals and design principles |
| [Composition](composition.md) | Capabilities, how they are checked, dispatch boundaries, the builder's constraints |
| [Crates](crates.md) | Crate layout, what layer and model crates hold, the op families |
| [Execution](execution.md) | Core traits, completion points, the step IR, sequence state, the execution model |
| [Experts](experts.md) | Expert slots and leases, streaming experts from storage |
| [Cluster](cluster.md) | Several hosts: ranks, links and parallelism |
| [Backends](backends.md) | Product arithmetic and the GPU backends |
| [Numbers](numbers.md) | What "right" and "the same every time" mean, and how they are tested |
| [Training](training.md) | Pruning and training |
| [Sources](sources.md) | The reference prototype, prior art and sources |
| [Model families](families.md) | What different model families need from the engine |
| [Ready-made parts](ready-made.md) | Models composed from ready-made parts |
| [Text and serving](text-and-serving.md) | Conversations to ids and replies back, choosing tokens, the server and the program |

## Goals

- **Fast** inference of language models, on one host and across several: those that are fully in memory, and those that
  aren't, for which storage, CPU, accelerator and network are kept busy at the same time rather than taking turns. What a
  model doesn't need (streaming, a network) costs it nothing. Apple silicon first.
- **Composable capabilities.** Every feature, strategy and optimization (expert streaming, a keep policy, expert
  parallelism, guessing ahead, …) is its own crate. A build compiles only what it uses, and the compiler rejects
  combinations that can't work ([Composition](composition.md)).
- **Agnostic.** No assumption about the number of hosts, their memory, storage or links, or the model. Hardware is
  described as data; architectures are crates. Models of any family are the goal ([Model families](families.md)).
- **Full static dispatch.** The engine is monomorphized from its parts down to the kernel launch. Dynamic dispatch, if
  wanted, is an adapter over the object-safe `EngineApi` ([Composition](composition.md#dispatch-boundaries)).
- **Accurate.** Close to the model's public reference code, within published limits, however a prompt is cut, whoever shares a step and
  whichever host computes a part. Equal bytes are tested where work only moves, not promised ([Numbers](numbers.md)).
- **Memory safety.** `unsafe` lives in the backends, in FFI calls and aligned buffers (such as `rheon-experts-ssd` turning
  off the system cache for a file), and where memory is given to a link, each block with its invariant written down. Mapping
  a weights file is an `unsafe fn` whose caller promises the file won't change; reading the file instead is safe. Every crate
  under `crates/` has `#![forbid(unsafe_code)]` but the three backends, `rheon-experts-ssd`, `rheon-weights-safetensors`,
  `rheon-cli` (which maps a checkpoint), and `rheon-core` and `rheon-transport-jaccl`, which deny it outside named modules:
  `pins` in the first (pinned memory's `unsafe` trait, method and constructor); in the second, `zero`, which gives memory to
  `jaccl-rs`, and on Linux `affinity`, which sets a thread's CPUs. It is a default to lift only if a measured optimization needs it.

## Non-goals

- Automatic differentiation of operations (a tape or a traced graph). Each op family's backward is written by hand, and the
  step plan is reversed block by block; training is checked against numerical gradients ([Training](training.md)).
- A general graph compiler. The plan IR stays coarse (blocks, not ops), because speed comes from fusing across module
  boundaries.
- Another engine's runtime inside rheon. There is no `backend-mlx`: rheon vendors the kernels it needs and runs them
  itself.
- Compatibility with the reference prototype's wire protocols, file formats, checkpoints or code structure. rheon has
  its own; the two meet only at inputs and outputs.

## Design principles

1. **Architectures describe a plan; backends run it.** A model crate emits a step plan of coarse blocks (attention, MoE,
   residual boundary) and lowers its own blocks through op-family traits. It holds no kernels.
2. **Op families are opt-in traits, checked at compile time.** If a backend lacks an op a model needs, the build fails.
   Composite families have defaults built from primitive ones (`MoeBlock` = `MoeExperts` then `MoeCombine`), so a new
   backend works on day one and gets fast by overriding blocks with fused kernels. Primitive methods are required, so a
   backend can't claim a family it doesn't implement. Families live in `rheon-layers`, not in core
   ([Crates](crates.md)).
3. **Parallelism and offloading are plan passes, not model code.** Expert parallelism rewrites a MoE stage into local
   experts and an exchange with the owning peers, then a combine that restores pick order ([Numbers](numbers.md)).
   Model crates know nothing about clusters.
4. **Storage tiers compose as types.** An expert store is generic over where records come from and what it keeps
   (`OnDemand<B, R, K>`: a `Reader` and a `Keep` rule). A reader can itself be a tier, such as `Hosted<R>`, which keeps
   records in host memory in front of another reader.
5. **Control plane and data plane are separate.** Setup, config and serving may allocate and block. The per-token path
   is monomorphized code on dedicated threads, waiting on GPU completions.
6. **Accurate, and tested.** Each operation has a limit on how far it may be from the reference, and repeated runs are compared byte for
   byte ([Numbers](numbers.md)). What is claimed is what tests have shown, for named paths and hardware.
7. **Capabilities, not configurations.** A feature is a type that states what it needs from the rest of the engine. The
   compiler checks a composition; runtime configuration only sizes it.
8. **Hardware is data.** Ranks, expert ownership (`Placement`), memory budgets, storage devices and links are given at runtime. No
   code knows how many hosts there are or which one it runs on. Each [host](cluster.md#hosts-and-networks) describes itself,
   its devices and what its ports lead to, and the networks follow, over which an engine uses the others' devices; computing placement
   from it isn't built.
