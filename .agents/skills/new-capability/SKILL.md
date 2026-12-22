---
name: new-capability
description: Add a composable capability to rheon - a layer kind, op family, strategy, store, policy, predictor, transport or scheduler piece - as its own crate or module with trait-bound requirements, readable compile errors, compile-fail tests, build-time checks and composition invariance. Use when adding a new kind of layer or op, extracting a shared piece from one family for another, adding an optional feature or optimization, or changing a shared trait in core, plans or rheon-layers.
---

# Add a capability

Every feature, strategy or optimization is a capability whose types plug into a slot of `Engine<…>` or of a model, statically
dispatched. A new engine-slot capability (a store, policy, predictor, transport, parallelism, scheduler) has its own crate; a variant of
an existing op family (another norm, an activation, a residual kind) lives in that family's module of `rheon-layers`. Read [`AGENTS.md`](../../../AGENTS.md)
first.

## 1. Find its place

- **Look for what exists.** Search for a piece that already does the job or most of it (an index, a router, a residual kind, a store
  rule). If one family has a variant, generalize it: one piece, named for what it does, that both families use, the first family's
  bytes unchanged.
- **Name it for what it does,** never for the model that first needs it.
- **Pick its home:** an op family's trait in its module of `rheon-layers`, its CPU implementation in `rheon-backend-cpu` (the reference), device
  implementations in the backends; a mixer, residual or decoder part in `rheon-mixers`, `rheon_layers::residual`, `rheon-decoder`;
  stores, predictors, transports, parallelism and schedulers in their own crates. Model-specific constants and orders stay in the
  `arch-*` crate, passed in as values.
- **Its slot comes with it,** if a user can supply or replace it, with the known alternatives, where there are any, modelled beside it
  ([AGENTS.md](../../../AGENTS.md#reuse-and-structure)): in tests or checked examples, each exercising what sets it apart, at least one
  through the public API only, from an integration test or an example outside the workspace. An empty implementation that only
  satisfies the bounds shows nothing.
- **When it changes a shared contract** (core, plans, a `rheon-layers` trait), hold it against three unlike families (for example a plain
  one, one with unusual norms and inputs, one without attention): which would use it, which wouldn't, and why the contract still fits.
  Write that into the plan or design before building.
- **A plan pass** names its lowerer, so composing passes composes their lowerers; the rewritten plan is validated, and every stage
  checked to be owned by some lowerer, before anything is encoded.
- **A part the builder takes** (a store, reader or keep rule, a guesser, a link, what assigns experts) also has what makes it:
  implement the contract in `rheon::builder::{store, guesser, link, placement}`, with a settings section of its own. Nothing in the
  builder changes for it, and `crates/rheon/tests/choices.rs` shows one of each from outside.

### Pieces in a composed model

Follow the [composition contracts](../../../docs/design/composition.md#models-composed-in-code) and
[the outside example](../../../examples/composed/src/lib.rs). Keep the builder independent of each new piece.

- **Describe and load.** Implement `Describe` for the piece. Its backend-independent description names tensors and
  tables (`Named`, `Named::tables`) and implements its slot's loader (`LoadMixer`, `LoadFeed`, `LoadShortcut`, `LoadEnds`,
  `LoadTokens` or `LoadJoin`). Reuse `LoadCx` even when a family still loads other pieces by hand.
- **Check the slot's extra requirements.** Attention has separate loaders for keys, reading, head norms and rotation.
  Token parts use `TokensChoice`. Check `NamedJoin` for the draft residual, `NamedShortcut` for a distinct last merge
  and `NormWeight` for a norm stored less one.
- **Carry arithmetic in descriptions.** The family translates its profile into product choices. Trace `FeedChoice`,
  `JoinChoice` and `DescribesExpert::arithmetic` through `Resolved::arithmetic`. Check the resulting choices per matrix,
  including what a serving rank receives.
- **Separate the expert, route and runner.** See `DescribesExpert`, `RouteChoice` and `RouteOn`, and `MakeRouted` for
  running experts from device routes. Keep ranking for guesses consistent with the route.
- **For multiple ranks**, implement `Compared` with a stable name and the settings that affect agreement, including
  arithmetic. Omit checkpoint tensor names. [Routes](../../../crates/rheon-decoder/src/spec/compare.rs) use
  `ComparedKind` for scoring and `Compared` for picking and weighting. Test agreement and a meaningful mismatch.

## 2. Requirements as bounds

- **Structural requirements are trait bounds** on the other slots (a transport, a store that accepts hints, a state that can roll
  back), so a combination that can't work doesn't compile.
- **Each bound a user can miss gets `#[diagnostic::on_unimplemented]`** with a message that names the missing capability, for
  example:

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

For [exact composition](../../../crates/rheon-decoder/src/exact.rs), check each level under fixed arithmetic.

- Bound `ExactPiece<B, Q>` by the backend's exact claims for the operations the piece uses. Before claiming it, test
  each row's output and retained state alone, batched and across cuts using
  [reference fixtures](../reference-fixtures/SKILL.md#invariances).
- A composed model gets `ExactModel` through its mixer, feed, token part, ends and join. The decoder's `ExactOn` also
  needs its experts, residuals and terms. For routed experts trace `ExactExperts`, `ExactRoutes` and `ExactRouted`.
- Test that a missing claim prevents the bound. Qualify the actual paths on the hardware they ship on.

## 6. Features and gating

- A capability behind a cargo feature compiles and lints with that feature alone and with none, not only with all features: run
  the per-feature clippy job exactly as the CI workflow does.
- A dependency only some targets have (`cfg(unix)`) stays behind that target in every crate that pulls it in; check another target
  builds.
- A new crate of the engine's pieces is re-exported by the `rheon` facade; a backend or a format behind a feature named for its
  crate. A crate that implements the builder's contracts (a family, a transport's link) depends on `rheon` instead, and is added
  beside it.

## 7. Done

- Tests: its contract against the CPU reference; composition invariance; compile-fail doctests; build-time errors.
- Measured, if it's an optimization: kept only if its effect is measured in rheon and it changes no answer
  ([bench-protocol](../bench-protocol/SKILL.md)).
- A new crate has a README. Document the contract in [the design](../../../docs/design/overview.md).
- [`docs/status.md`](../../../docs/status.md) updated, and any doc that tracks which needs of model families are built or which
  ready-made parts exist.
- Reviewed against [the review checklist](../port-model/references/review-checklist.md), especially composition, gating and wasted
  work.
