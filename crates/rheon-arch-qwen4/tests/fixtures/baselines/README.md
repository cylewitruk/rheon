# Baselines

The made-up models' bytes that `tests/baselines.rs` holds every way of loading them to: after each step, the scores of every head
and what each state keeps, named by the part that writes it (`part.{n}` of the layout, `draft.part.{n}` and `draft.waiting` of the
layer that guesses). `moe` reads a prompt, decodes, a check taken whole, one kept in part and decodes after them, its layer that
guesses on, its n-gram tables in memory and gathered by the host alike; `dense` a prompt and decodes; `dense_guessed` the dense model
with a layer that guesses of weights the test makes, shaped as its last layer, through `moe`'s steps.

They were recorded, with `RHEON_RECORD=1`, with the hand loader of revision `93fc177`, with the pinned toolchain, on the CPU
(`*_cpu`, which hold anywhere) and on an Apple silicon host's GPU (`*_metal`, which hold only on the kind named in `gpu.txt`).
