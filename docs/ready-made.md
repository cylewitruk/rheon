# Ready-made parts

Most people pick from a list. So every slot of an engine comes with the common choices, under names. One's own is always the last row, and is as good as the others.

## Rules

1. **A name is an architecture.** What differs between families is a part of it: a *behavior* that the architecture asks for. Sparse attention is one thing. Which candidates it scores, how it scores them, and what it picks are behaviors.
2. **Two things share a name if they share the contract:** what is asked of a behavior, what is kept, what is read. Two that only share a word don't.
3. **Where a behavior lives.** What several families use is in a `layers-*` crate, named for what it does. What one family does is in its `arch-*` crate. Both implement the same trait, and neither the architecture nor a backend knows which it has.
4. **One's own uses the same contracts,** steps and recording interface as ours. Each slot is shown to be one by a replacement from outside the workspace.
5. **Numbers stay numbers.** A choice that differs only in a size isn't another choice.
6. **What can't work is refused where it can be seen:** by types, when a plan is checked, at load, or when a step ends. Nothing is refused for being unusual.
7. **A choice is ready** when it is tested alone against public code or its definition, and in one model. Its [labels](plans/00-numbers-and-speed.md#promises) come from tests of the composition.

**Status:** *built* (on the CPU; with Metal where it says so), a plan's number, or *open*. Open ones come with the first model that needs them.

## What a model is

Replacing one makes another model.

### Reading the past

| Architecture | Asks for | Status |
| ---- | ---- | ---- |
| `Attention` | *Keys*, *sources*, *combine*, norms, positions | Built |
| `Sparse`: attention to what an index chose | Keys, and an *index* | GLM-5's: built, Metal; 18 as a part |
| `Linear`: a memory that each row changes | A *transition* | Delta's: built, Metal; 18 as a part |
| `StateSpace`: a selective scan | Its scan and its projections | Open |
| `Convolution`: the last few rows, weighed | Its kernel | Open (LFM2) |
| `Cross`: rows of another input | Keys, combine | Open (vision, speech) |
| One's own | A `Mixer` | [18](plans/18-second-model.md) |

| Slot | Choices |
| ---- | ---- |
| **Keys:** what is made and kept for each row | Grouped (MHA, GQA and MQA are one, with a number of heads): built. Latent (MLA): built, Metal; 18 as a part. One's own |
| **Sources:** which rows a row may read | All: built. The last `n`, its block of `n`: 18. Every `n`-th: open. Rows, then compressed entries: open. One's own |
| **Combine:** scores to a sum | Softmax: built. With a sink (gpt-oss), after steps of one's own (Gemma's soft cap, ALiBi's distances): 18 |
| **Cache:** whose it is | A layer's own: built. Another layer's: 18 |

**Sparse.** In the authors' code, GLM-5's index is made from DeepSeek-V3.2's. What all of them share: a decision, per row, about which entries attention reads. How the decision is made has parts, and each family fills them in its own way:

| | DeepSeek-V3.2 | GLM-5 | Qwen4-Exp | Mistral-Large-4 | MiniMax-M3 | DeepSeek-V4 (CSA) |
| ---- | ---- | ---- | ---- | ---- | ---- | ---- |
| **Asks with** | The main query, before its heads | The same | The row | The row, scaled by a learned number for its place | The row | The main query |
| **Keeps** | A key for each row | A key and a gate for each row. Pooled keys are made from them, again or once | A key for each row | A key for each row | A key for each row | A compressor's own entries, and the rows and the overlap of an unfinished one |
| **Candidates** | Rows | Complete blocks, pooled by learned gates | Complete blocks, averaged, then normed | Rows | Blocks | Complete entries, made of windows that overlap |
| **Rotation in the index** | By halves | None | Keys at a block's first row, queries at their own | In pairs, or none | On every row | Entries at theirs, queries at their own |
| **Score** | Weighed sum over heads of `relu(q · k)` | The same | Sum of `relu`, not weighed | As V3.2 | `q · k` of each row; a block has its best *visible* row's | As V3.2 |
| **Select** | The best `k` | The best; the unfinished block, if its config says so | The best, and the unfinished block | The best `k` | The best, with local blocks in the count | The best |
| **Shared by heads** | All | All | All | All | Those of one key head | All |
| **Other layers** | | May use an earlier layer's picks | | May use its picks, its keys, or both | | |
| **Read** | Latent | Latent | Grouped | Latent | Grouped | Rows of a window, and the chosen entries of a *second* compressor |

| Slot of an index | Ready-made | A family's own |
| ---- | ---- | ---- |
| `Query`: what it asks with | The main query: 18. The row: open | |
| `Memory`: what survives a step, a `State` | Keys of rows: open | GLM-5's blocks: 18, in `arch-glm5`, with Replay's rounding |
| `Score<Q, M>`: scores of *these* candidates for *this* query | Weighed `relu`: 18. Not weighed, by best visible row: open | |
| `Select`: scores to entries, with their order and who shares them | The best `k`, with or without an unfinished block, all heads: 18. With local ones, by key head: open | |
| Whose picks | A layer's own: 18. An earlier layer's, as a value of the step: open | |

A backend may run a whole composition with one kernel, as `Own`. GLM-5's does, and only for GLM-5's behaviors. Another composition then runs by parts, or brings a kernel.

**Linear.** Delta (GLM-5, Kimi Linear), gated delta (Qwen3-Next) and lightning (MiniMax-01) each keep a memory and change it row by row. Whether they share projections and gates as well is decided when the second is built. Until then they share only `Linear`'s contract: a transition, and a state that is replaced.

### Positions

Four choices, as they vary apart:

| Slot | Choices |
| ---- | ---- |
| **Kind** | Rotation (RoPE): built. None (NoPE): 18. A penalty by distance (ALiBi: BLOOM, MPT), a learned relative bias (T5), a learned row (GPT-2): open. One's own |
| **Frequencies** | Plain, Llama 3's: built. Linear, YaRN's, LongRoPE's, proportional: open. They are tables, from a formula |
| **When they change** | Never: built. With the length (dynamic; LongRoPE picks one of two tables): open |
| **What is turned** | The whole head: built. A part of it (GPT-NeoX, GLM-4), several axes (vision): open. A number, and a list |

A size on `cos` and `sin` (YaRN's) is a number.

### The other part of a layer

| Architecture | Asks for | Status |
| ---- | ---- | ---- |
| `Gated` (SwiGLU and its kind) | An activation | SiLU: built, Metal. GELU (Gemma): open |
| `TwoMatrices` | An activation | As an expert with ReLU or squared ReLU: built. Dense: open |
| `Routed` (MoE) | The slots below | Built; GLM-5's on Metal |
| None | One part per layer, as Mamba | 18 allows it |
| One's own | | 18 |

| Slot of `Routed` | Choices |
| ---- | ---- |
| **Score** | Sigmoid, softmax, square root of softplus, raw: built. One's own |
| **Pick** | Best, by the token (hash, DeepSeek-V4): built. Best in groups: open. One's own |
| **Eligible** | All, a mask: built |
| **Weigh** | Of the scores, softmax of the picks: built. One's own |
| **Expert** | Gated; any in steps: built. One's own |
| **Storage** | One way for all, or each its own: built |
| **Order of adding up** | By id, by pick: built |
| **Beside them** | Nothing, a shared expert (GLM-5, DeepSeek): built, Metal. A gated shared one (Qwen2-MoE): open |
| **Around them** | Nothing: built. A projection before and one after (latent MoE, Nemotron-H): open |

An activation may depend on its row: Gemma 3n subtracts a cut-off from the row's own statistics, then keeps what is above zero. Open.

### How a part joins the stream

| Name | What | Found in | Status |
| ---- | ---- | ---- | ---- |
| Plain, norm before | `x + part(norm(x))` | Llama, most | Built |
| Norm of the output | `x + norm(part(x))` | OLMo 2 | Open |
| Norm of the sum | `norm(x + part(x))` | OPT (small) | Open |
| Norms before and after | Both | Gemma 2, GLM-4 | Open |
| Parallel | Both parts read the same row, and are added together | GPT-NeoX, Cohere | Open |
| Scaled | A number on each addition | Granite | Open |
| Several streams (hyper-connections) | Mixed by weights from the streams | GLM-5, DeepSeek-V4 | Built |
| Sides | Two mixers in one layer, with a join | Falcon-H1 | 18 has the place |
| One's own | A `ResidualKind` | | Built |

**Norms** are a slot: RMS with its weight after rounding or before (built), without weight (18), layer norm (inside GLM-5's index; open as a part), none, one's own.

### Ends

| Name | Found in | Status |
| ---- | ---- | ---- |
| A head of its own | Larger Llamas, GLM-5 | Built |
| The embedding is the head | Small Llama, Qwen, Gemma | Built |
| Scaled embedding; squashed scores | Gemma | Open |
| Inputs for every layer | Gemma 3n | Open |
| A draft head (MTP) | DeepSeek-V3. GLM-5 has one in its weights, not in its public code | [7](plans/07-guessing-ahead.md) |
| One's own | | 18 |

## How it is run

Replacing one keeps the answers, or says that it doesn't.

### Guessing ahead

`Speculate` asks for a *guesser*, a *shape* of guesses, and a *check*. With greedy picks, and for widths and arithmetic that are proven, a guess changes only the speed.

| Guesser | What | Needs | Status |
| ---- | ---- | ---- | ---- |
| None | One token at a time | | [2](plans/02-plain-engine.md) |
| Prompt lookup | What followed the same words before | Nothing | 7 |
| Draft model | A smaller model | The same tokens, for now | [12](plans/12-more-guessing.md) |
| The model's own head (MTP) | A layer trained for it | A draft head, and a state that can go back | 7 |
| Early exit | The model's first layers | A head for them | Open |
| Trained heads | Others' heads on its inner rows | Those rows | 12 |
| Block drafting | A whole block at once (DFlash) | A drafter trained for it | Open |
| Several, one after another | The first that has a guess | As each | 7 |
| One's own | | | 7 |

| Slot | Choices |
| ---- | ---- |
| **Shape** | A line: 7. A tree, which needs rows that know their parent: 12 |
| **How many** | Fixed; by how sure it is: 7 |
| **Check** | The model's own pick: 2. Sampling that keeps the odds: open |

### The rest

| Slot | Choices |
| ---- | ---- |
| **Picking a token** | The best: 2. Temperature, top-k, top-p, min-p, penalties, grammars: open. One's own |
| **Cache storage** | In pieces: built. Contiguous: [6](design.md#build-order). In pages, fewer bits, spilled to disk: open |
| **Saved conversations** | In memory: 2. On disk: [10](plans/10-saving.md) |
| **Weight encoding** | Unquantized, MLX's affine: built, Metal. Others (GGUF's, GPTQ, NVFP4), several in one model: open. One's own |
| **Files** | Safetensors: built. GGUF: open. One's own |
| **Expert storage** | On demand, with room for all or some: built. Prefetched, in tiers, from another host: [6](plans/06-loading-experts.md), [11](plans/11-more-hosts.md). One's own |
| **Expert cache rule** | Least recent: built. By phase, least stale: 6. One's own |
| **Expert predictor** | None: built. From the router, the last token: 6 |
| **Several hosts** | One: built. Experts on their owners: [3](plans/03-expert-parallel.md). Conversations, layers: 11, open |
| **Transport** | None: built. In the process, TCP, RDMA: 3 |
| **Prompts** | Whole, in chunks: 2. Windows over layers: [8](plans/08-prompt-windows.md) |
| **Many conversations** | One: 2. Batches whose members come and go: [9](plans/09-helpers.md) |
| **Adapters** | None: built. One beside a product: [14](plans/14-training.md). Merged, several at once: open |
| **Activation type** | `bf16`, `f32`: built. `f16`: open |
| **Arithmetic** | Replay: built, Metal. Native: built on the CPU, for GLM-5's attention there only. Portable: [0](plans/00-numbers-and-speed.md) |
| **Mode** | As labelled; `Exact`, which refuses what isn't proven: built |
| **Observer** | None: built. Marks, captures: [1](plans/01-baseline.md) |
| **Backend** | CPU, Metal: built. One's own |

## What doesn't go together

| Doesn't work | Why | Seen |
| ---- | ---- | ---- |
| An index whose candidates need keys that aren't kept | Nothing to score | By types |
| A window on a recurrent layer | It keeps no rows | By types |
| MTP on a model without a draft head | Nothing to guess with | By types; missing weights at load |
| Saving to disk a state without a format | It can't be written | By types |
| Experts on several hosts without a transport | Nothing to send with | By types |
| A way to run something, on a backend without its steps | It can't be calculated | By types |
| A layer that reads another's cache, of other sizes or kind | It isn't what it reads | At load, and when a plan is checked |
| Picks by token, in a plan whose router isn't given any | Nothing to look up | When a plan is checked |
| Guesses undone on a state that can neither be cut there nor be replayed | It can't go back | When the step ends |

**Works, though it may look odd:** recurrent layers beside attention, in one layer or by turns. GLM-5's candidates with DeepSeek's keys. Experts with different numbers of bits. Positions in some layers only. Every `n`-th row, without an index.
