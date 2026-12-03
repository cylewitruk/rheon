# What may change answers

Step 13 of the [roadmap](../roadmap.md). Everything before this step keeps the model's answers exactly as they are. The ideas here don't: they make the model smaller or do less work. Each needs proof that it is still good enough.

*Running* a mask that the user gives is correctness work, and comes earlier: with [loading](06-loading-experts.md). This step is about *choosing* one, and the quality test.

**Needs first:** the [quality test](01-baseline.md#quality-test), with the unmodified model's results and the maintainer's margin.

## Rules for all

| Rule | Why |
| ---- | ---- |
| Off unless asked for | Nobody gets another model by surprise |
| A name of its own | It covers the model, the settings, the arithmetic and the text used to make it. States, saved files and caches of one are never used for another |
| Still the same every time | Same input, same settings: same answer. Waiting, loads and timing must not change it |
| Checked in two ways | *Is it built right?* Against a slow, simple version that does the same, within the CPU's usual bounds, and byte for byte where bytes are promised. *Is it good enough?* The quality test |
| One at a time | Then the best ones together, tested again as one |
| Picked, then confirmed | Candidates are chosen on one set of tasks, and the winner is confirmed once on a fresh one |

A pruned or smaller model is compared with the full one for quality, and with itself for exactness.

## What each idea is worth looking at

| | Idea | Saves | Main risk | First look |
| ---- | ---- | ---- | ---- | ---- |
| 33 | **Deeper pruning:** fewer experts per layer | Loads, memory | Rare skills lost | Uses a mask, which is designed |
| 34 | **Other cuts per layer** | The same | The same | The same |
| 37 | **Fewer experts per token** (6, not 8) | A quarter of expert work | Every token changes | One setting |
| 35 | **Fewer bits for rare experts** | Disk reads, memory | Rare skills worse | Formats per matrix exist |
| 31 | **Smaller conversation memory** | Memory at long context | Details forgotten | Below |
| 36 | **Merging similar experts** | Loads, memory | Two skills blurred | Needs work outside the engine |
| 39 | **Skipping layers** | Compute | Hard to say when | Research |
| 38 | **Prefer loaded experts** | Waiting | Answers depend on timing | **Breaks a rule,** below |

**Order:** 33, 34 and 37 first, as they need almost no new code. Then 35 and 31. 36 and 39 stay research until someone says how merged experts are weighted when both were picked, or how a skipped recurrent layer's state moves on. 38 isn't built.

## The first three: masks and fewer picks

- A **mask** says which experts of each layer exist. The router never picks the others. [Pruned models](../design.md#pruned-models) describes it, also for checkpoints that leave them out.
- **Running** a mask and **choosing** one are separate. Running must equal the slow version, byte for byte. Choosing is a program that reads scores from a calibration run, and has no effect on answers by itself.
- Calibration text is never from the quality test's tasks.
- *Fewer picks* is a setting of the router. It saves a quarter of the picks; what that does to loads and time is measured.

Both change the router, which then works like this:

| | Step |
| ---- | ---- |
| 1 | Experts that the mask hides are left out, before anything is ranked |
| 2 | The best ones by score *with* bias are picked. Ties go to the lower original number |
| 3 | Weights are the scores *without* bias, in the order of picking |
| 4 | If the model says so, and more than one is picked, they are divided by their sum plus `1e-20`. Then they are scaled |

The [choice of kernels](../design.md#product-arithmetic) for a prompt is worked out again for the new number of picks. It still uses the number of experts that the reference kept together.

**The router's own product** must not change either. Its size decides how terms are added: with 2,048 prompt rows, 288 experts are added in one way and 144 in another. So a checkpoint without the removed experts says how many there were, and the router computes as if they were still there. Scores, picks and weights are compared with the full router under the same mask, at that size.

## Fewer bits for rare experts (35)

Each expert's record may have its own format. Experts that are used often keep theirs. Today, all experts of a layer have one format, so the catalog has to say for each expert: format, places and length. Reads take the real length.

| Question | Answer |
| ---- | ---- |
| Which are rare? | From calibration, with a margin. Rare doesn't mean unimportant, so the test includes tasks that use them |
| Slots | All have the size of the largest record. So a smaller one saves reading, not slots, unless there are slots of two sizes |
| Kernels | One launch may serve only experts of one format. Each format's kernels are tested. Results are still added up in the route's order, also with several hosts and waves |
| Making them | A tool rounds the stored weights again. That adds to the rounding already in them. The original checkpoint would be better, if there is one |

## Smaller conversation memory (31)

For the first target, 100,000 tokens need 1.2 GB. That is little next to the experts, so this pays only for very long or many conversations.

- **Only latents** are stored with 8 bits instead of 16, with one scale per row. What chooses *which* rows are read keeps its precision, as a small error there changes whole rows.
- **Every row makes the round trip,** also the newest one, before anyone reads it. Otherwise, where a chunk ends would change the answer in a new way.
- The scale's type, rows of zeros, rounding and the largest values are fixed, and tested against a slow version that packs and unpacks.
- Memory is counted with scales and scratch.
- Paged and spilled caches lose nothing, and are judged on their own.

## Prefer loaded experts (38)

**Not built, under the rules above.** The idea: if an expert that is in memory scores nearly as well as one that isn't, take it. It saves waiting. But what is in memory depends on timing and on other conversations. So the same question could get another answer tomorrow, and no test could be repeated.

It could be made repeatable: "loaded" would mean a *fixed* set that is chosen before and never changes. That would be another way of scoring, with its own quality test.

## What a candidate must bring

| | |
| ---- | ---- |
| Quality | Its net loss is below the margin, with the confidence that was set beforehand |
| Benefit | Named before: faster, or a longer conversation that fits. How much is worth it is named too. Speed is timed on fixed words, and quality judged on words the model writes |
| Other signs | Answers that don't end, broken tool calls, length, tasks in other languages |
| Cost | Work to make it, disk space, code |

The results go in a record that names the model, the settings, the tasks' version and the numbers, also for candidates that failed.

## Tests

- *Built right:* each idea against its slow version, on the CPU and Metal, alone and with streaming, two hosts, guessing and windows.
- *Off is off:* with it off, bytes equal those without its code.
- *Names:* states, files and guessers of another variant are refused.
- *Repeatable:* same answer with few and many slots, one and several hosts, alone and with helpers.
- *Router:* six picks, with and without dividing by the sum; a checkpoint with new numbers and a tie at the last pick.
- *Smaller memory:* through windows, forks, saving; chunks that end elsewhere.
- *Edges:* a mask with fewer experts than picks is refused; ties among masked experts; records of two formats in one layer.

## The maintainer decides

Which ideas may be tried at all, the margin (one for each, or one for all), and whether a variant may ever become the default.
