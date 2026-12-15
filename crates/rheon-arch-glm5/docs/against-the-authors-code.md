# Made-up GLM-5 models against the authors' code

**What was measured.** How far each stage of a whole GLM-5 is from its authors' code, on tiny made-up models: every stage of
rheon's CPU got the authors' inputs, so a difference shows where it begins. Their text model was read in full: Transformers
5.22.2, `glm5_next`, with `eager` attention and experts, on PyTorch 2.15.0 and one CPU thread. No host was noted, and no revision
of rheon: it came with [#3](https://github.com/cylewitruk/rheon/pull/3), and the tests that hold it are `rheon-arch-glm5`'s
`tests/reference.rs`, over fixtures that `tests/fixtures/generate.py` makes. What rheon chose by it is in
[Numbers](../../../docs/design/numbers.md#differences-from-the-authors-code).

These models have 8 to 12 keys a row, where GLM-5.3-Flash has 2,048, and with more keys roundings weigh differently: the record
says nothing of [real sizes](../../../docs/plans/00-numbers-and-speed.md#real-checkpoints-over-long-contexts).

| Compared | Result |
| ---- | ---- |
| Names of a checkpoint's tensors, stacks and transposes | Agree: their loader takes the same checkpoint |
| `f32`, every stage | Apart by at most about `1e-5` of the row's largest value |
| `bf16`, the activations that every stage makes, except latent attention's | At least 99% of the values of each kind of stage are equal, over a run |
| `bf16`: the `f32` numbers of shortcuts and routes; the picks | Within `2^-15`; the same experts |
| `bf16`, latent attention: largest difference in a row, relative to its largest value. Worst rows per layer, in two models, with the roundings of replays and without the tie | 0.8% to 2.3%. Their `bf16` is 0.3% to 4.5% from their own `f32` |

So in latent attention, what differs is noise of one size in both, and the measure is the distance to a more exact answer: their
`f32`, with the same inputs and the same keys.

| Where the two calculate differently | What was found |
| ---- | ---- |
| **Latent attention.** Theirs expands keys and values first, and rounds keys, scores, scaled scores, weights and the sum. rheon's moves the query and the result through the head's matrices, and rounds `Once`, or `Staged` | Rows read in a prompt: `Once` and theirs are about equally far from the exact answer. Decoded rows: `Once` is closer. rheon's order of products with *their* roundings is further away than either |
| **Delta attention.** Theirs keeps the unit vectors `q` and `k` in `f32`, rheon's rounded them | rheon's was further from the exact answer. Without that rounding both are the same |
| **Block scores.** Theirs are `f32`, from the `bf16` queries and pooled keys on. rheon's rounded each head's score, weight and sum | Other blocks in some rows, where scores are close |
| **Pooled keys.** Theirs round the softmax, then each product, then the sum; rheon's round once | Within the measurements above |
| **One pick.** Theirs is divided by its sum, if weights are normalized | Other weights |
| **Exact ties.** Theirs takes any. Tiny models have many, because `relu` makes scores of 0 | One such row was 41% from the exact answer, with other, equally good blocks |
| **Division.** Theirs divides by lengths, rheon multiplies by reciprocals. Theirs reads prompts in chunks of 64 rows, rheon row by row | Last digits of `f32` |
| **Without the unfinished block** (`tail` off). Theirs reads complete blocks only, even when there are few keys, and its first rows read everything evenly | Other answers |

## What the limits leave out

The limits were set by looking at two models (`f32` and `bf16`); `bf16_confirm`, `long` (65 rows, for their chunks of 64) and
`one_pick` are others. In `bf16`, rows whose blocks nearly tie aren't compared with the exact answer, and may be a tenth of those
that have a choice: 3 of 44 and 3 of 46 were. What rheon picks in those rows is tested only in its own CPU tests; picked blocks
aren't compared with theirs directly.
