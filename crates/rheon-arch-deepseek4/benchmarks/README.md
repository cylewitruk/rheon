# Measured: DeepSeek-V4.1

DeepSeek-V4.1's device work on Metal, measured alone, and its distance from the authors' code: the made-up model's, and that of a cut
of the real checkpoint. The whole checkpoint has run by token ids; its speed isn't
[measured yet](../../../docs/plans/37-deepseek-v41.md#measured).

The family's own records are here; the others were measured on it under a [subject](../../../docs/benchmarks/README.md).

| Record | What was measured |
| ---- | ---- |
| [Products in blocks of floats on Metal](products-on-metal.md) | FP8 and FP4 products alone: the input packed first against rounding it as it is read, the grouped output against copies, MLX's products beside them, and launches, copies and scratch |
| [The read on Metal](read-on-metal.md) | Each read timed alone, by entries: `Wide`, over several sources, against the kernel of one source, and `Blocks` against the read by head; decode of 1 row and of 4 sequences, prompts of 64 and 512 rows |
| [The index on Metal](index-on-metal.md) | Its pieces alone: scores of up to 1,048,576 entries, picks by counting against a threshold, masked and not, candidates and gated pools |
| [A made-up model against the authors' code](against-the-authors-code.md) | On the CPU: each part alone, every layer's writes, scores and attention, and each row's logits, in `Replay`; of `Native`, its read and its index, each apart; and [Metal against the CPU](against-the-authors-code.md#metal-against-the-cpu) |
| [A cut of the real checkpoint](a-cut-of-the-checkpoint.md) | 26 layers of 16 experts with the real weights, prompts of 15 and 1,200 ids: the CPU against the authors' code, also where candidate blocks are left out; Metal against the CPU [stage by stage](a-cut-of-the-checkpoint.md#metal-against-rheons-cpu-stage-by-stage); and Metal [run through](a-cut-of-the-checkpoint.md#run-through-reported), reported |
| [The checkpoint](the-checkpoint.md) | Its settings and sizes; and, observed [whole](the-checkpoint.md#run-whole-observed) on a 48 GB host, no reference running it: its tensors as stored, and 64 greedy tokens after prompts of 15 and 705 ids |
