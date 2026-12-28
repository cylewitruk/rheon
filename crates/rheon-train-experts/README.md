# Resident expert adapter training

`Owner` holds resident SwiGLU expert records, projection terms and their optimizer state. A product names an expert and its gate,
up or down projection. Terms use `TermBack`. LowRank is the provided choice. Gate and up terms apply before the SwiGLU activation;
down terms apply before expert-output weighting. Every term is added at `AddAt::Rounded`.

The `rheon` facade exposes `train` and `train_experts` with its `training` feature. Each `Owner` has a fixed rank and
a portable `Layout` descriptor. The routing rank can decode peers' descriptors from bytes using `Layout::from_bytes`,
without loading their records or allocating adapter buffers. `Owner::new` uses the term's file metadata when available,
and `Owner::with_term_layout` takes metadata directly for a term that only runs and trains.

Create a routing `Ranks` from its local owner, placement, the expected remote layouts and its provider. Give
`Ranks::into_pass()` to `Trainer::with_passes`. Use `()` as the provider on one rank, or `Linked` and `serve_updates` on the
peers. Use a dedicated session for one routing trainer. When the routing model has no trainable terms of its own, supply
an empty list of model parameter keys. The owner gradients remain private; `Trainer::gradients` previews the routing
gradients and does not advance any owner.

Save between updates with `Trainer::save_with_owners`. Its closure calls `Owner::save` for each rank at the pass's selected
version, returning all receipts. To resume, load each owner with `Owner::prepare_resume` and pass the resulting tuple or vector to
`Trainer::go_on_with_owners`. It checks that the prepared states belong to the current manifest before installing the
trainer and owners. Resume with the same owner assignment and term layouts and with no outstanding work on the old session.

See [training design](../../docs/design/training.md#trainable-terms-on-resident-expert-owners) for ordering,
version selection and failure semantics.
