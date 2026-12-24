# Pieces in a composed model

For the full contract see [composition](../../../../docs/design/composition.md#models-composed-in-code) and
[the outside example](../../../../examples/composed/src/lib.rs). Keep the builder independent of each new piece.

- **Describe and load.** Implement `Describe` for the piece. Its backend-independent description names tensors and
  tables (`Named`, `Named::tables`) and implements its slot's loader (`LoadTokenMixer`, `LoadFeed`, `LoadShortcut`, `LoadEnds`,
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
  arithmetic. Omit checkpoint tensor names. [Routes](../../../../crates/rheon-decoder/src/spec/compare.rs) use
  `ComparedKind` for scoring and `Compared` for picking and weighting. Test agreement and a meaningful mismatch.

## Exactness

For [exact composition](../../../../crates/rheon-decoder/src/exact.rs), check each level under fixed arithmetic.

- Bound `ExactPiece<B, Q>` by the backend's exact claims for the operations the piece uses. Before claiming it, test
  each row's output and retained state alone, batched and across cuts under the same history.
- A composed model gets `ExactModel` through its mixer, feed, token part, ends and join. The decoder's `ExactOn` also
  needs `ExactResidual` for trunk and draft, `ExactTerm` and exact experts. For routed experts trace
  `ExactExperts`, `ExactRoutes` and `ExactRouted`.
- Test that a missing claim prevents the bound. Qualify the actual paths on the hardware they ship on.
