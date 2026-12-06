---
name: new-capability
description: Add a composable capability to rheon - a layer kind, op family, strategy, store, policy, predictor, transport or scheduler piece - as its own crate or module with trait-bound requirements, readable compile errors, compile-fail tests, build-time checks and composition invariance. Use when adding a new kind of layer or op, extracting a shared piece from one family for another, adding an optional feature or optimization, or changing a shared trait in core, plans or layers-* crates.
---

# Add a capability

Every feature, strategy or optimization is a capability whose types plug into a slot of `Engine<…>` or of a model, statically
dispatched. A new engine-slot capability (a store, policy, predictor, transport, parallelism, scheduler) has its own crate; a variant of
an existing op family (another norm, an activation, a residual kind) lives in that family's module and uses its existing feature. Read [`AGENTS.md`](../../../AGENTS.md) ("Capabilities and composition", "Reuse and structure")
and [the design's capabilities](../../../docs/design.md#capabilities-and-composition) first.

## 1. Find its place

- **Look for what exists.** Search for a piece that already does the job or most of it (an index, a router, a residual kind, a store
  rule). If one family has a variant, generalize it: one piece, named for what it does, that both families use, the first family's
  bytes unchanged.
- **Name it for what it does,** never for the model that first needs it.
- **Pick its home:** an op family's trait in a `layers-*` crate, its CPU implementation in `rheon-backend-cpu` (the reference), device
  implementations in the backends; a mixer, residual or decoder part in `rheon-mixers`, `rheon-layers-residual`, `rheon-decoder`;
  stores, predictors, transports, parallelism and schedulers in their own crates. Model-specific constants and orders stay in the
  `arch-*` crate, passed in as values.
- **When it changes a shared contract** (core, plans, a `layers-*` trait), hold it against three unlike families (for example a plain
  one, one with unusual norms and inputs, one without attention): which would use it, which wouldn't, and why the contract still fits.
  Write that into the plan or design before building.
- **A plan pass** names its lowerer (`Pass::Lower`), so composing passes composes their lowerers; the rewritten plan's stages are
  checked (`StepPlan::validate`, and `lower::check` that a lowerer owns every stage) before anything is encoded.

## 2. Requirements as bounds

- **Structural requirements are trait bounds** on the other slots (a transport, a store that accepts hints, a state that can roll
  back), so a combination that can't work doesn't compile.
- **Each bound a user can miss gets `#[diagnostic::on_unimplemented]`** with a message that names the missing capability:

  ```rust
  #[diagnostic::on_unimplemented(
      message = "`{Self}` has no MTP head, so it can't be used for speculative MTP decoding",
      label = "this architecture doesn't implement `MtpHead`"
  )]
  pub trait MtpHead<B: Backend>: Architecture<B> {}
  ```

- **Each documented invalid combination gets a compile-fail doctest** (`compile_fail`, with the error code where it's stable, such as
  `compile_fail,E0277`). Doctests run with `cargo test --doc`, not nextest.
- **A bound records a claim; a fixture proves it.** Don't let a marker trait stand in for a numerical promise.
- **Don't widen shared traits by default.** A new mandatory bound on a shared trait affects every family and backend; prefer a new
  trait the capability requires, or a default method.

## 3. Checks when the engine is built

What depends on the actual model, hardware or configuration is checked in `build()`, with an error that says what is missing: counts,
sizes, placements, weights present in the checkpoint, formats and versions. Sizes and counts are runtime data from configuration and
the `Topology`; never constants.

## 4. Static dispatch

- No `dyn` in core, backend or tier traits; capabilities are type parameters and combinators, and a disabled piece is `()` or a
  no-op type that compiles to nothing.
- Keep generic code thin: cold paths (loading, validation, parsing) in non-generic inner functions.
- Platform specifics stay in backend and transport crates; core traits don't know about them.

## 5. Composition invariance

Under a fixed model, expert mask, settings and arithmetic profile, on qualified paths and hosts, a capability that doesn't change the
model's arithmetic leaves every committed output unchanged: each sequence's emitted ids and logits equal its solo run on the plain
engine. Test it on the CPU backend, with emulated ranks of varying counts and uneven budgets where placement is involved, and with the
capability on and off. A capability that does change arithmetic is off unless asked for, and is qualified against the reference
([reference-fixtures](../reference-fixtures/SKILL.md)).

## 6. Features and gating

- A capability behind a cargo feature compiles and lints with that feature alone and with none: CI runs clippy with each feature
  alone (`cargo hack clippy --workspace --each-feature --exclude-all-features --all-targets`), not only `--all-features`.
- A dependency only some targets have (`cfg(unix)`) stays behind that target in every crate that pulls it in; check another target
  builds.
- A new crate is re-exported by the `rheon` facade behind a feature.

## 7. Done

- Tests: its contract against the CPU reference; composition invariance; compile-fail doctests; build-time errors.
- Measured, if it's an optimization: kept only if its effect is measured in rheon and it changes no answer
  ([bench-protocol](../bench-protocol/SKILL.md)).
- [`docs/families.md`](../../../docs/families.md) and [`docs/ready-made.md`](../../../docs/ready-made.md) updated if it fills a need
  listed there; [`docs/status.md`](../../../docs/status.md) updated.
- Reviewed against [the review checklist](../port-model/references/review-checklist.md), especially composition, gating and wasted
  work.
