# Baselines

The made-up model's bytes (`testing::steps`: four layers of delta and latent attention, four-bit in `bf16`, its layer that guesses on)
that `tests/baselines.rs` holds every way of loading it to, in each profile (`replay_*`, `native_*`): after each step, its logits
(`steps.{n}.logits`) and what each state keeps, named by the part that writes it and the state's place among that part's uses
(`steps.{n}.part.{p}.use.{u}.*`, `steps.{n}.draft.part.{p}.use.{u}.*`, and the row that waits, `steps.{n}.draft.waiting.use.0.*`).
The steps are those of the recorded guesses: prompts whose last row waits, checks kept whole and in part, and decodes; then, under
`fork.`, those after the first step again, of a fork made there whose waiting row is paired with another token.

They were recorded, with `RHEON_RECORD=1`, with the hand loader of revision `8b6d2f9`, with the pinned toolchain, on the CPU
(`*_cpu`, which hold anywhere) and on an Apple silicon host's GPU (`*_metal`, which hold only on the kind named in `gpu.txt`). They
are apart from `../recorded`, whose GPU kind they would otherwise write over.
