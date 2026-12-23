# Recorded bytes

The made-up model's index and read on Metal and the CPU, in each profile (`deepseek4_captures_*`, `tests/captures.rs`): each
layer's picks, candidates, read (before its heads are turned back), heads' values and output, and the shared index's scores and
picks at the model's sizes and at those Metal scores in lanes. They were recorded, with `RHEON_RECORD=1`, from revision `cbca65f`
with the captures' instrumentation added, on an Apple silicon host's GPU and the CPU, with the pinned toolchain, before GLM-5's
sparse attention moves into the shared ops they use. When the made-up tokenizer's special tokens moved to their own ids, which changes
the model's n-grams, and one token of the prompt changed, as the earlier prompt then had ties, the same code (`695f378`), which still
gave the earlier bytes on the earlier fixtures, recorded them again.

Metal's hold only on the kind of GPU they were recorded on, named in `gpu.txt`; elsewhere they are left unchecked. The CPU's hold
anywhere.
