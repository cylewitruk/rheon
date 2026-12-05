# rheon: roadmap

What comes next, in order. **[Status](status.md) says what is done, in progress and dropped.** [design.md](design.md) has the details, and its [phases](design.md#phases) say when a step is done.
Numbers like (3) point to the [ideas](#ideas) at the end. What the trial program proved moves into rheon by [plan 23](plans/23-from-the-trial.md), across steps 2, 3, 4, 6 and 7.

## How the order was chosen

rheon is a general engine, for models that fit in memory and models that don't. The *first* workload it is tried on is one coding agent with a very large model: one long conversation at a time, plus two to four small helpers now and then.
That decides the order here, and nothing in the design. So:

1. **Nothing works without it.** A real model has to run, and be measured, before anything is made faster.
2. **Waiting that a person notices** comes first: reading a long prompt, and the time per token.
3. **Safe before risky.** What can't change answers comes before what can. The rest needs a quality test first, and is off unless asked for.
4. **Measured before guessed.** An idea whose gain depends on a number we don't have waits for that number. Two ideas that compete are compared as time saved per session.

## Order

Pieces 6 to 8 of the [build order](design.md#build-order) are designed. [Numbers and speed](plans/00-numbers-and-speed.md) comes before and beside them.

| Step | Design | What it settles | Ideas |
| ---- | ---- | ---- | ---- |
| 0 | **[Numbers and speed](plans/00-numbers-and-speed.md)** | What is right, what stays the same, what is measured. Checks against the models' public code, a scoreboard, and experiments for rheon's own arithmetic and kernels | 26 |
| 1 | **Baseline and checks** | Which reference run, prompts, chunk boundaries and cache states everything is compared with. How time is measured, and how noisy it may be: a cold prompt, a short follow-up, time per committed token, alone and with helpers. The coding quality test, whose baseline is taken with the unmodified model | |
| 1b | **[Composable models](plans/15-composable-models.md)** | A model as a list of choices that anyone can replace, with ready-made ones; kernels that take pieces; hooks; mixed experts. Two slices on the CPU first, the second with step 2b. Step 2's builder waits for the first slice, [Experts as parts](plans/16-expert-parts.md) | 35, 40 |
| 2 | **Plain engine and memory** | From token ids to prompt, greedy choice, end of text and continuation, on one host. What memory is split into, sized to a budget. A conversation stays in memory between turns | 21 |
| 2b | **A second model that fits in memory** | A small, common family, dense first: Llama, with a checkpoint of a few hundred million weights. It has grouped query heads, positions by rotation and shared embeddings, none of which the first model has. Shows that nothing is tied to one model, and that a resident model pays nothing for streaming. Its scores are compared with its public code, and its speed with MLX on the same machine. A dense model can't show that resident *experts* are free; a small expert model follows. Needs its own plan | |
| 3 | **Smallest expert parallelism** | Two unequal hosts, one link, explicit ownership. Each host computes only its own experts, in prompts and in decoding. Ordered combining, cancelling, deadlines | |
| 4 | **Turns, shared prefixes and forks** | Which part of an earlier conversation may be reused without changing bytes, what is kept and dropped, and helpers' share of memory | 11, 28 |
| 5 | **One routed layer, from router to result** | Measuring its parts. Cheaper bookkeeping, fewer launches, and the next work prepared early. GPU-side lookup and recorded commands only if measurements ask for them | 22, 23, 26, 27 |
| 6 | **Loading experts** | Bounded direct reads first, with failed reads and refills under the GPU, and running a given expert mask. Then each on its own, measured: cache rules, read-ahead in prompts and in decoding, record order, more disks, disk straight to GPU | 8, 9, 10, 12, 13, 14 |
| 7 | **Guessing ahead, one conversation** | One verifier with rollback. Copying from the prompt, and the model's own guesser, compared on real coding text. How far ahead, and when to stop. Rows together in attention, wider exact windows | 2, 3, 4, 24, 25 |
| 8 | **Prompt windows** | Several chunks go through the model together, so that a layer's experts are read once for all of them. Then, perhaps, overlap | |
| 9 | **Helpers** | Small batches whose members come and go, reading while others write, reading while a tool runs | 16, 29 |
| 10 | **Conversations on disk** | A versioned format, save and restore. Spilling a cache that is in use only if measurements ask for it | 30 |
| 11 | **More from several hosts** | Better shares, then copies of popular experts, then several links. Splitting conversations, and reading and writing apart, get plans of their own | 15, 17, 18, 19, 20 |
| 12 | **Guessing ahead in batches, and other guessers** | Which row belongs to which conversation; trees; trained guessers and draft models behind one interface | 1, 5, 6, 7 |
| 13 | **What may change answers** | After the quality test of step 1, one at a time, off by default: choosing expert masks; fewer experts per token; fewer bits for rare experts; a lossy cache format. Merging and skipping layers stay research. Loaded experts first (38) isn't built, as answers would depend on timing | 31, 33 to 39 |
| 14 | **Training** | Running with adapters, one layer alone, one dense layer taught on the CPU; then more kinds of layer and distillation | 40 |

| Phase | Steps it covers |
| ---- | ---- |
| 1 | 0, 1 and the first slice of 1b |
| 2 | Pieces 6 to 8, 1 and 2 |
| 3 | 2 (memory budgets), 4 (checkpoints in memory, shared prefixes), 5 (lanes), 6 (with masked runs that equal masked reference runs, and the repacked records' manifest and checksum, if files are repacked), 10 (checkpoints on disk) |
| 4 | 3 (expert parallelism), 11 (splitting sequences, and the rest) |
| 5 | 7, 8, 9 and 12. Lossless paged caches are part of 9. What isn't shipped because it doesn't pay is closed by its measurement |
| 6 | 2b begins it; the rest is deferred |

**Step 2b can be built beside step 3.** **Step 8 is tried right after step 3,** beside step 4 and before 6 and 7. Steps 4 and 5 can be built side by side. Steps 6 and 7 are tried side by side, and measurements order them again. Step 12 doesn't need step 11.

**Deferred:** shipped shader libraries, a minimum Rust version, the serving runtime, more architectures and backends. Their [open questions](design.md#open-questions) stay open.
**Not rheon's:** trimming context (32) is the client's choice of what to send.

## Why these places

- **Two hosts early (3).** The routed experts of the first target are about 160 GiB, more than either host holds. One host is the control that shows the engine is right. It runs if its working set fits; what people will use is two.
- **A conversation that stays in memory (2) comes before one that is saved (10).** Most turns continue the last one. How much saving to disk is worth is: prompts not read again per session, times what each costs. That is measured against tokens per session times what a faster token saves.
- **The routed layer (5) before loading (6).** In the prototype's profile, each host's call for experts took about 2 ms, overlapping with the other's, for 0.15 ms of weight traffic when nothing had to be loaded.
  Sending to the peer later made one configuration 15% slower, though it shortened local work. So the whole layer is designed at once, and judged by its last branch.
- **Guessing (7) beside loading (6), not after it.** Two measurements of different work say different things. One profile went from 329 ms for one row to 722 ms for about three, so that needs more than 2.19 committed tokens to win. Verifying two tokens cost 1.65 times a
  step, for about 1.8 accepted. A trial decides, and it counts drafting, rejection and replay.
- **Prediction (9)** has no bound yet for guessing the next token's experts. For the *next layer's*, perfect and timely guesses would have saved at most about 17% of decode, on one masked trace. Replay (6) gives a bound for each.
- **Prompt windows (8) early.** If every chunk used every expert, a cold prompt of 100,000 tokens would read them all 49 times, and 7 times in windows of 8 chunks. That is about 600 seconds less of ideal reading. How many experts chunks really share is measured first.
- **Overlapping prompts (in 8)** took 12.7% off a long prompt in the prototype, without changing its answer. Its hosts both computed all experts of a prompt, so this is measured again after step 3.
- **Splitting sequences over hosts (15)** paid off at 8 to 16 conversations at once, which isn't the main use.

## Ideas

| Ideas | Design today |
| ---- | ---- |
| 1 batched guesses, 2 longer guesses, 4 adaptive guesses | `spec-mtp` |
| 3 copying from the prompt | Named: `spec-ngram` |
| 5 trees, 6 trained guesser, 7 draft model | Open |
| 8 read-ahead for prompts | Open; read-ahead in decoding is `predict` |
| 9 trained predictor | An interface and simple predictors; none is trained |
| 10 cache rules, 12 more disks, 13 disk to GPU | `cache-policy`, `experts-ssd` |
| 11 short follow-ups | Open |
| 14 experts laid out together | Records are laid out, not ordered |
| 15 splitting sequences, 16 reading while writing | `parallel-data`, `sched-batch` |
| 17 copies, 18 moving work, 19 reading and writing apart, 20 several links | Open; `topology` describes the hardware |
| 21 no interpreter between steps | Native; the plan's stages are read at run time on purpose |
| 22 GPU-side lookup, 23 fewer stops, 26 fused kernels | Execution model |
| 24 rows together in attention | Prompts: Piece 8. Verified rows: open |
| 25 wider exact windows | The window is a setting; wider exact shapes aren't proven |
| 27 recorded commands | An experiment |
| 28 more conversations kept, 30 on disk | `checkpoint` |
| 29 reading while a tool runs | Open |
| 31 lossy cache format | Named: `kv-quant` |
| 33 deeper pruning, 34 per layer | Running a mask is designed; choosing one isn't |
| 35 mixed bits | Formats are per tensor; choosing them isn't designed |
| 32 trimming context, 36 to 40 | Open |
