---
name: new-capability
description: Add a Rheon op, layer variant or replaceable engine or model piece. Generalize across families or change a shared contract. Use device-kernel for GPU work on an existing op.
---

# Add a capability

Find the existing slot and the closest implementation. Generalize on second use and check the original family's
bytes. Name the piece for its behavior. Keep model-specific constants and orders in the family crate.

## Choose the boundary

| Change | Where to work |
| ---- | ---- |
| Op or variant | Family module of `rheon-layers`, CPU reference in `rheon-backend-cpu`, device implementations in backends |
| Token mixer, residual or decoder part | `rheon-mixers`, `rheon_layers::residual` or `rheon-decoder` |
| Composed piece, route, rank agreement or exactness claim | Read [composed pieces](references/composed-pieces.md) for the relevant traits and proofs |
| Replaceable engine strategy | A crate and a public slot. A setting that configures a piece is a value |
| Builder choice | Implement its factory in `rheon::builder::{store, guesser, link, placement}` and supply settings. See [outside choices](../../../crates/rheon/tests/choices.rs) |
| Plan pass | Name its lowerer. Validate the rewritten plan and coverage of every stage before encoding |

## Design and test

1. Check shared contract changes against three unlike families before building. Exercise known alternatives under
   [the extension rules](../../../AGENTS.md#reuse-and-structure), including one through the public API.
2. Express structural requirements as trait bounds. Prefer a separate trait or default method to widening every
   implementation. Add `#[diagnostic::on_unimplemented]` for user-facing bounds and a compile-fail doctest for
   each documented invalid combination. Run `cargo test --doc` separately.
3. Validate model sizes, placement, checkpoint formats and hardware-dependent constraints at build time.
   Test meaningful failures. Keep cold validation and parsing outside generic implementations where practical.
4. Test the contract against the CPU. With fixed model, expert mask, settings and arithmetic, compare
   with the plain engine: whole sequences by bytes where the capability only moves data or work between devices with
   the same kernels, else each operation on the same inputs within its limit, and record how often whole sequences differ. Toggle the capability, vary emulated
   ranks and budgets for placement, and run on shipping hardware. Keep changes to the model's arithmetic opt-in and [check against the reference](../reference-fixtures/SKILL.md).
5. Re-export engine pieces from `rheon`, gating backends and formats by their features. Crates implementing
   builder contracts depend on `rheon` and sit beside it. Check target gating throughout the dependency chain.
6. For optimizations, [measure the effect](../bench-protocol/SKILL.md). Review composition, gating and wasted work
   against the [checklist](../port-model/references/review-checklist.md). Follow [repository checks](../../../AGENTS.md#working-in-this-repo)
   and update design, status and crate documentation.
