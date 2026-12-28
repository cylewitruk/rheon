# Resident expert adapters

Trainable terms on resident SwiGLU expert projections. A single-rank owner keeps its parameters,
gradient sums and optimizer state on its device. The trainer selects a new version after prepare.

Create a pass with `Ranks::local(owner, &placement)?.into_pass()`, then give it to
`Trainer::with_passes`. Use an empty model parameter key list for expert-only updates. Read the
selected owner version from the pass. Trainer-only save and resume refuse a pass that owns terms.

See [the training design](../../docs/design/training.md#trainable-terms-on-resident-expert-owners).
