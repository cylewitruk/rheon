# Attention outputs

What each attention layer of the made-up model (`testing::steps`: four layers of delta and latent attention, its layer that
guesses on) gives, that `tests/attention.rs` holds every way of loading its mixers to, in each profile (`replay_*`, `native_*`), in
two forms: four-bit in `bf16` (`bf16_fourbit.*`) and dense in `f32` (`f32_dense.*`). After each step, the whole output of each
attention layer, rows of the model's width in its type: the trunk's as `{form}.steps.{n}.layers.{l}.attention`, of the step's rows,
and the layer that guesses' as `{form}.steps.{n}.draft.attention`, which after a prompt also holds the row that waited, first. The
steps are those of the recorded guesses: prompts whose last row waits, checks kept whole and in part, and decodes.

They were recorded, with `RHEON_RECORD=1`, with the hand loader of revision `3499581`, with the pinned toolchain, on the CPU
(`*_cpu`, which hold anywhere) and on an Apple silicon host's GPU (`*_metal`, which hold only on the kind named in `gpu.txt`).
