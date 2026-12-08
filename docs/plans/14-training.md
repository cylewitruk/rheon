# Training

Step 14 of the [roadmap](../roadmap.md). So far, rheon only runs models. This plan lets it teach them a little: small add-ons change how a model answers, while its own weights stay as they are.

[Pruning and training](../design/training.md#pruning-and-training) says what the rest of the engine must leave room for. This plan starts with the smallest complete case.

**Needs first:** for judging what training gives, the plain engine with captured runs, and the
[quality test](01-baseline.md#quality-test). The machinery of [backward passes](35-backward.md) needs neither.

[Backward passes](35-backward.md) builds parts 1 to 4, part 5's first layer taught alone, and part 6's Metal, whole-model and
`Dense` base-weight training, on one host or several, with experts held or read from disk. Quantized base weights don't train.

## Words used here

| Word | Meaning |
| ---- | ---- |
| **Adapter** | A small add-on to a matrix. The matrix itself doesn't change |
| **Forward** | Running the model, as always |
| **Backward** | Working out how each adapter number should change to make the result better |
| **Teacher, student** | A good model, and one that learns to give the same results |
| **Loss** | How far the student's results are from the teacher's. Smaller is better |

## Order

| | Part | Result |
| ---- | ---- | ---- |
| 1 | **Run with an adapter** made elsewhere | Useful by itself |
| 2 | **Run one layer alone** | Saved inputs go in, the same results come out |
| 3 | **Teach one dense layer on the CPU.** Save it, stop, go on | The first complete training |
| 4 | **More kinds of layer:** experts, recurrent, attention, streams between layers | One at a time, each with its own test |
| 5 | **Teach a student layer by layer** | Distillation (40) |
| 6 | **On Metal, the whole model, base weights** | Each needs its own plan |

A trained [guesser](12-more-guessing.md#a-trained-guesser-6) is another goal: guess the next word well. It needs only part 3's machinery for its own layer, and doesn't wait for part 5.

## 1. Running with an adapter

For a product `Y = X · Wᵀ`, an adapter adds `s · (X · Aᵀ) · Bᵀ`, with a fixed number `s`.

| Question | Rule |
| ---- | ---- |
| In which precision? | `X · Aᵀ` and its product with `Bᵀ` in `f32`, then times `s` |
| Where is it added? | Fixed for each product, as part of its arithmetic: before the base result is rounded, or after. A kernel that can't add it there doesn't support it. A test uses numbers for which the two differ, before a second kernel or host may claim it |
| Before or after other steps? | Before clamps, activations and route weights |
| Experts? | Their owner adds it before it sends results. It keeps the same adapter version until the work is done |
| No adapter, or `B` zero? | The same bytes as today |
| Another model? | Refused. A model *with* an adapter has its own name |

One adapter for the whole engine at first.

## 2. One layer alone

| In | Out |
| ---- | ---- |
| Streams, starting state, position, the chunk and its choices | Streams, next state |

Normally, the end of one layer and the start of the next are one step. Here they are separate, so that a layer begins and ends with streams. The results equal its part of a full run, byte for byte.

So a model far larger than memory can be handled one layer at a time.

## 3. The first training

One dense layer, on the CPU, in `f32`. Its adapter learns to match saved results.

1. **Forward,** with one fixed version of the model and adapter.
2. **Loss:** the mean of the squared differences of the results.
3. **Backward.** The base weights don't change, but they do count in what is passed back.
4. **Change** the adapter a little, with a standard method (Adam).
5. **Save** everything at once: adapter, the method's memory, count of updates, place in the data, and the random numbers' state.

Forward, backward and change all use the *same* version. Stopping and going on gives the same adapter as not stopping.

## 4. More kinds of layer

| Kind | What counts in backward | What doesn't |
| ---- | ---- | ---- |
| **Experts** | Each use of an adapter, added up. Route weights, through their scores and their sum | *Which* experts were picked. That stays fixed |
| **Recurrent** | The state and window from row to row, back to a set point | Anything before that point |
| **Attention** | Weights and the rows that were read | *Which* blocks were chosen. So the part that chooses doesn't learn here |
| **Streams** | Both paths, the mixes, the norms, each round of balancing | |
| **Rounding** | Passed through as if it weren't there | |

A student picks its own experts and blocks in forward. Backward uses exactly those. Experts that were dropped since are read again.

**Check:** change one number a little and run again. That is done in plain `f32`, away from ties and limits. How well training works with real rounding is tested apart.

## 5. Teaching a student layer by layer

The student is the same kind of model, for example with fewer experts. A student with fewer *layers* needs a list that says which of its layers stands for which of the teacher's.

| Way | The layer's inputs |
| ---- | ---- |
| A | The teacher's |
| B | The student's own, from its layers that are done, over the same text |

With A, later layers meet inputs that they weren't taught with. With B, they don't, but each layer has to wait for the one before. Both are tried on a few layers. Targets are always the teacher's, at the same place in the text.

A layer is kept if it does better than untaught on text it wasn't taught with. The *whole* student is then compared with the untaught whole one, and only the quality test says whether it is good.

### Space

Streams are 32 KB per token and layer. For a million tokens, that is 33 GB for the inputs of *one* layer, and as much for the targets. Starting states and what backward needs come on top. So text is taken in portions, which are made again when needed.

## Data

- Text is split by repository *before* anything is captured: teaching, choosing, and quality test never share one.
- Each record names the teacher, the tokenizer, the cuts and the sources.
- Captured rows stay on the user's machines, in one folder that can be deleted.
- The maintainer checks the licenses of the text and the teacher.

## Tests

- *Adapters:* a nonzero one against a separate simple program; zero `B` changes nothing, and its first change isn't zero; each matrix; streaming, two hosts, guessing.
- *One layer:* equals its part of the full run, from the start and the middle.
- *First training:* a made-up layer with a known best *result* reaches it (many adapters can give the same result); stop and go on; a crash while saving.
- *Each kind in part 4:* against small changes; several picks; rows that depend on earlier ones; experts read again.
- *Students:* A and B on a small made-up model; aligned targets; a list of layers that doesn't fit.
- *Memory:* one byte below and at the peak.
- *Base weights:* their files never change.

## The maintainer decides

What to teach first, which text may be used, and how long the machines may be busy.
