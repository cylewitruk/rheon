# Benchmarks: DeepSeek-V4.1

DeepSeek-V4.1's device work on Metal, measured alone on an Apple silicon host, and its distance from the authors' code: the
made-up model's, and that of a cut of the real checkpoint. The whole checkpoint has run by token ids; its speed isn't measured yet.
Each record is a step under [where the plan stands](../../plans/37-deepseek-v41.md#where-it-stands) until the plan is closed or cut
down; [what is measured](../../plans/37-deepseek-v41.md#device-work-measured-alone) says what each of step 6's compares, and [the
real checkpoint on one host](../../plans/37-deepseek-v41.md#the-real-checkpoint-on-one-host) what step 8a's do.

| Record | What was measured |
| ---- | ---- |
| [Step 6a: products in blocks of floats](../../plans/37-deepseek-v41.md#where-it-stands) | FP8 and FP4 products: the packed form against rounding as it reads, the grouped output against copies, and MLX's products |
| [Step 6b: the read](../../plans/37-deepseek-v41.md#where-it-stands) | Each read timed alone, by entries: `Wide`, over several sources, against today's tree kernel, and `Blocks` against the read by head; decode of 1 row and of 4 sequences, prompts of 64 and 512 rows |
| [Step 6c: the index](../../plans/37-deepseek-v41.md#where-it-stands) | A row's scores of 1,048,576 entries and its candidates; masked picks by counting against a threshold |
| [Step 4: the made-up model against the authors' code](../../plans/37-deepseek-v41.md#where-it-stands) | On the CPU: rows, entries, keys, scores and every layer's attention to the bit, and each row's logits' distance from the authors' |
| [Step 7a: the whole model on Metal against the CPU](../../plans/37-deepseek-v41.md#where-it-stands) | The made-up model's logits' distance from the CPU's, its experts by id and their weights, in both profiles |
| [Step 8a: a cut of the real checkpoint, the CPU against the authors' code](../../plans/37-deepseek-v41.md#where-it-stands) | 26 layers of 16 experts with the real weights, prompts of 15 and 1,200 ids, bounds frozen on a third of 705: each row's logits against the authors' code with its `f32` sums in rheon's CPU's order, and the rows where rheon's own blocks, picks and experts differ, each an exact tie; the prompt of 1,200 ids again with 128 candidate blocks, which excludes blocks and entries |
| [Step 8a: Metal against the CPU on the cut, stage by stage](../../plans/37-deepseek-v41.md#where-it-stands) | Each stage fed the CPU's inputs, on both prompts: the furthest attention, `f32` mixes, logits and picks against their frozen bounds, and the rows where Metal picks otherwise than the authors |
| [Step 8a: Metal's chained run on the cut](../../plans/37-deepseek-v41.md#where-it-stands) | Reported, not a pass: the median distance of a row's logits from the authors' code in rheon's order, how far the authors' code in torch's order and by its functions is, and the share of rows whose best token is the same |
| [Step 8a: the whole checkpoint](../../plans/37-deepseek-v41.md#where-it-stands) | Observed on a 48 GB host, no reference running it: on the CPU with 8 slots, every tensor the family asks for stored as its form says; on Metal with 16 GiB of slots, 64 greedy tokens after prompts of 15 and 705 ids |
