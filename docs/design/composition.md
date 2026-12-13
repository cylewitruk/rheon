# Composition

## Capabilities and composition

A capability is a crate exporting types that plug into a slot of an engine. The plain engine,
`rheon_sched_single::Engine<B, A, P, Q, O, C>`, has six: backend `B`, model `A`, plan passes `P` (parallelism, and the
links and expert stores it uses), queue `Q`, observer `O` and where it chooses tokens `C` (`OnHost` or `OnDevice`). Each capability states its structural requirements as
trait bounds on the others, so a combination that can't work doesn't compile. What depends on the actual model, hardware
or configuration is checked when the engine is made, and numerical promises are proven by fixtures, not by types.

| Capability | Compile time (trait bounds) | Runtime (when made, or before a step) |
| ---- | ---- | ---- |
| Any plan pass | `Pass<B>` names its lowerer (`Pass::Lower`), which must lower the model's state (`Lower<B, A::State>`) and take its experts (`Takes<A::Experts>`); `rheon_core::pass::lowerer` checks both | Before each step, `lower::check` validates the plan and confirms that some lowerer owns every stage and knows the states it uses |
| `ExpertParallel` (`rheon-parallel-expert`): experts run on the rank that owns them; activations travel | links that send requests (`L: Requests`), a store for this rank's experts (`S: ExpertStore<B>`), a backend that combines (`MoeCombine`) and runs the model's experts; its lowerer takes only the experts it was made for | the model has experts; a link to every rank the placement names |
| `Lookahead` (`rheon-predict`): guesses later layers' experts | a store (`S: ExpertStore<B>`) | the routers of the layers it guesses |
| Guessing ahead with the model's own layer | the model drives drafts (`Drive<B>`, its `Draft`) | |
| Exact arithmetic | the model is exact on this backend (`A: ExactOn<B>`), which its crate implements where `B` has the exact form of every family it uses | |
| A model's experts | its experts are run by something that runs them on `B` (`RunsExperts<B, X>`); a composed model's parts implement `Mixer`, `Feed`, `Ends`, `TokenPart`, `DraftJoin` or `ExpertPart` for `B` and its format | |

`rheon_core::capability` also holds bounds for capabilities that aren't built yet, each with a compile-fail doctest:
`MtpHead` (speculative decoding with an MTP head), `Persist` (durable checkpoints, with a versioned format; an
in-memory checkpoint isn't enough) and `Hinted` (a store that accepts prefetch hints).

Rules:

- **Structure is checked by bounds.** Marker and capability traits carry the compile-time column;
  `#[diagnostic::on_unimplemented]` turns a failed bound into a message that names the missing capability. A bound
  only records that a crate claims a property; fixtures prove it.
- **Each documented invalid combination has a compile-fail test** (doctests with `compile_fail`, run by
  `cargo test --doc`): a model without an MTP head, a state without `Persist`, a model without `ExactOn`, a store
  without `Hinted`, a pass that lowers other experts than the model's, and routes or picks that don't claim exactness.
- **Sizes and counts are runtime data.** The number of ranks, expert ownership, pool and cache sizes, storage devices,
  chunk length and the number of saved points come from configuration, validated when the engine is made.
- **Composition invariance.** Under a fixed model, expert mask and [arithmetic profile](numbers.md), on paths and hosts
  qualified for it, a capability that doesn't change the model's arithmetic (streaming, keep policies, prediction,
  links, expert parallelism, batching, checkpointing) leaves every committed output unchanged: each sequence's emitted
  ids and target logits equal its solo run on the plain engine (one host, one sequence, resident or on-demand
  experts). Guessing ahead with greedy acceptance is held to the same rule, including the correction token and the
  state it continues from after a rejection, after an end token and after full acceptance. A masked engine is compared
  with the plain engine under the same mask.

## Dispatch boundaries

Everything is static by default:

| Piece | Mechanism |
| ---- | ---- |
| `Backend` | Generic parameter with associated types. No `dyn Backend` |
| Op families | Trait bounds on the backend, so fused overrides inline |
| Model | Generic parameter that carries its weight format: GLM-5's `Glm5<B, P, S, D>` through its `P: Parts`, a composed model's `Decoder<M, B, E>` through `M::Quant` |
| Expert stores | Generic types: `OnDemand<B, R, K>` over a reader and a keep rule |
| Plan passes | A type parameter of the engine; tuples compose them, `()` is none |
| Observer | Generic. `()` is the no-op implementation, so a disabled observer compiles to nothing |

Rules:

- **The plan IR is an `enum`, interpreted by `match`.** That's a runtime branch but not trait-object dispatch, and plan
  passes need the IR to rewrite. Stages name the values they read and write, so dependencies and possible overlap
  follow from def-use. `StepPlan::validate` checks every plan, including each stage's operands against its block's
  signature.
- **Lowering is statically bounded.** A generic lowerer can't recover `B: MoeBlock<K, Q>` from `Block::Moe`, so each
  architecture lowers its own blocks (`Architecture::lower`), with the op-family bounds on its impl. Blocks a pass
  inserts are lowered by that pass's crate. Lowerers implement `Lower<B, S>` (the architecture through `lower::Arch`),
  compose as tuples sharing one `Bindings` table, and each stage is lowered by the first lowerer that owns it. Composed
  models (`rheon-decoder`) have one lowering type, `Decoder<M, B, E>`, generic over the model's list of parts.
- **The CPU reference backend has no trait objects either.** Its queued commands are a closed `enum`.
- **The outward API stays object-safe.** `EngineApi` has no generic methods, so a later `rheon-dyn` crate can be a
  blanket `impl<E: EngineApi> DynEngine for E` plus `Box<dyn DynEngine>`, without changing any core crate. A
  `const _: Option<&dyn EngineApi> = None;` in core fails the build if that breaks.
- **No `dyn` in core, backend or tier traits.** Control-plane code (serving, config, error reporting) may use it.
- **Keep generic code thin.** Cold paths such as loading, validation and config parsing go in non-generic inner
  functions, so they compile once rather than per instantiation. Concrete engines are named with type aliases
  (`rheon::ranks::Split`).

## Builder

`rheon::Engine::builder()` puts an engine together from a family's folder ([plan 40](../plans/40-text-runner.md)): its steps
collect a backend (`with_backend`), a family and its folder (`with_model::<F>`), its settings (`with_settings`), its text files
(`with_text` for its chat format, `with_tokenizer` for raw text; neither, and the engine takes ids) and a rank's role (`routing` or
`serving`, over the link a connector makes); `build` (or `serve_experts`) does the work, in order. A family (`rheon::family`) is
what turns a folder into a model: `Family` apart from any backend, `LoadDense` or `LoadRouted` for each backend it loads on, and
`HasText` or `HasTokenizer` for what its text files hold. The builder knows no family: an adapter lives in its family's crate, in
its `family` module beside the model (`rheon_arch_glm5::family::Glm5`), with its preset, and that crate depends on `rheon`. The
builder takes any backend it can prepare (`Prepare`: the CPU's, Metal's and CUDA's, each under its feature of `rheon`), and an
adapter loads on any that has the ops its model is bounded by, written once for all of them: `rheon`'s tests compile its made-up
family (`rheon::testing`), dense and with routed experts, through the builder on all three, and each family's crate its own
adapters on those whose ops they ask for (GLM-5's and Llama's on all three, Qwen4's on the CPU's and Metal's), which for CUDA's is
all that is checked, as its kernels have run on no device. Engines are still made directly too (`rheon_sched_single::Engine::new`); `rheon::ranks::{routing, serving}`
put a rank together for any architecture, backend, store and link, and the builder over them. Which adapter a folder is,
`rheon::builder::detect` tells of a list of them, a tuple, by its tags or the name a caller gives; what is done with the one found
is a visitor of it. The `rheon` program (`crates/rheon-cli`) names its adapters once, in a list that says what each has,
detects a folder's, runs or serves it through the builder, and migrates or verifies its experts, in place of a program for each
family.

What it keeps:

- A missing required part is a compile error, and each `with_*` step carries the bounds of the capability it adds.
- Checks that depend on the model, hardware or configuration (placement against the hosts, memory sized to the
  budget) run once, when it builds.
- The same code runs on one host (no links, or in-process ones from `rheon_transport::inproc`) or many.
