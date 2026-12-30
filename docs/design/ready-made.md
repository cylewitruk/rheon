# Ready-made parts

Most people pick from a list, so every slot of an engine comes with the common choices, under names. One's own is always the last
row, and is as good as the others.

## Rules

1. **A name is an architecture.** What differs between families is a part of it: a *behavior* that the architecture asks for. Sparse
   attention is one thing; which candidates it scores, how it scores them and what it picks are behaviors.
2. **Two things share a name if they share the contract:** what is asked of a behavior, what is kept, what is read. Two that only
   share a word don't.
3. **Where a behavior lives.** What several families use is in `rheon-layers` (or `rheon-mixers`, `rheon-decoder`), named for
   what it does. What one family does is in its `arch-*` crate, its models for the builder too. Both implement
   the same trait, and neither the architecture nor a backend knows which it has.
4. **One's own uses the same contracts,** steps and recording interface as ours. Each slot is shown to be one by a replacement from
   outside the crate that defines it.
5. **Numbers stay numbers.** A choice that differs only in a size isn't another choice.
6. **What can't work is refused where it can be seen:** by types, when a model is made or a plan is checked, at load, or when a step
   runs. Nothing is refused for being unusual.
7. **A choice is ready** when it is tested alone against public code or its definition, and in one model. Its promises come from
   tests of the composition ([Numbers](numbers.md)).

*Built* means on the CPU, Metal and CUDA unless the row names backends. CUDA is tested on the CPU's terms only, not yet on a GPU.

## What a model is

Replacing one makes another model. A model built from these is a `Model` of `rheon-decoder`: a mixer, a feed, token parts, a
residual, ends and a layer that guesses, with the order of parts as data (a `Layout`). Every family is one.

### Reading the past

A layer that reads the past is a `TokenMixer` (`rheon-mixers`): attention or a recurrent layer, the part that moves information between
tokens. Two kinds in one model are `Either`, or `Same` if they share a state.

| Architecture | Type | Status |
| ---- | ---- | ---- |
| Attention | `Attention<K, A, C, N, R>`, below | Built |
| Sparse: attention to what an index chose | `Indexed` reading (Qwen4's); GLM-5's pooled index inside latent attention (`PooledIndex`) | `Indexed`: CPU, Metal. GLM-5's: built |
| Linear: a memory that each row changes | `GatedDelta` mixer (Qwen3.5, Qwen4); delta attention (`DeltaAttention`, GLM-5's) | Built |
| State space: a selective scan | | Not built |
| Convolution: the last few rows, weighed | `ShortConv`, as a step inside n-grams, not as a mixer | Not built as a mixer |
| Cross: rows of another input | | Not built |
| Any of these on another device of the host, as also a feed, a token part, ends or a join | `Elsewhere<D, P>` ([how](cluster.md#a-part-of-the-model-on-another-device)) | Built: CPU, Metal |
| One's own | A `TokenMixer` | Built |

| Slot of `Attention` | Choices |
| ---- | ---- |
| **Keys** (`Keys`): what is made and kept for each row | `Grouped` (MHA, GQA and MQA are one, with a number of heads). `GatedGrouped`: reads gated by a projection of the row (Qwen3.5, Qwen4). Latent (MLA): GLM-5's, composed of shared parts in its crate (`latent_by_parts`), not as a `Keys` choice. One's own |
| **Reading** (`Reading`): which rows a row reads | Any `Sources`: `All`, `Window` (the last `n`), `Chunk` (its block of `n`). `Indexed`. Every `n`-th: not built. One's own |
| **Combine** (`Combine`): scores to weights | `Softmax`, `Sink` (a learned score of nothing). One's own, from steps before the softmax: a function of each score, an offset or a slope times distance per head (enough for Gemma's soft cap and ALiBi) |
| **How weights meet values** (`Weighting`) | `Wide`: the softmax and its products in `f32` or wider. `Blocks`: in blocks of picks, each weight rounded before its value, as DeepSeek-V4.1's reference kernel does; only `AttendPicked` reads so, in DeepSeek-V4.1's own mixer, on the CPU and Metal. `Once` and `Staged`: GLM-5's latent read, of one key head whose keys are its values, in `f32` and rounded once, or rounded at each stage with products as wide as each row's reads; only `AttendPicked` reads so, picks in any order of whole blocks (`PickOrder::Blocks`) or a range a row. Normalized weights rounded to `T` before the values, as Llama 3's reference does: not built |
| **Head norms** (`HeadNorms`) | `NoNorms`, `RmsHeads` (queries and keys). One's own |
| **Rotation** (`Rotation`) | `Rotary`, `PartialRotary`, `NoRotation`. See positions below |
| **Cache storage** | Resident by default, growing in place where supported, otherwise a buffer per step. Shared pages per tensor, and NVMe backing if read traces justify it, are proposed in [composable KV caches](https://github.com/cylewitruk/rheon/issues/346). The reader supplies the logical order. [Lossy formats](https://github.com/cylewitruk/rheon/issues/163) are separate. |
| **Cache:** whose it is | A state has one layer that writes it and any number that read it (`Effect`): a layer's own, or another's. A state keeps every row, or the last that any reader needs |

**Sparse.** The families agree on one thing: per row, a decision about which entries attention reads. How it is made differs in every
part, so rheon's two indexes are separate choices, not one contract:

| | DeepSeek-V3.2 | GLM-5 | Qwen4-Exp | Mistral-Large-4 | MiniMax-M3 | DeepSeek-V4 (CSA) | DeepSeek-V4.1 |
| ---- | ---- | ---- | ---- | ---- | ---- | ---- | ---- |
| **Asks with** | The main query, before its heads | The same | The row | The row, scaled by a learned number for its place | The row | The main query | The low-rank query, its own heads rounded to FP4 |
| **Keeps** | A key for each row | A key and a gate for each row; pooled keys from them | A key for each row | A key for each row | A key for each row | A compressor's own entries, and the rows and overlap of an unfinished one | An entry and a key for each group of one or two rows, gated pooled; the rows of an unfinished group |
| **Candidates** | Rows | Complete blocks, pooled by learned gates | Complete blocks, averaged, then normed | Rows | Blocks | Complete entries, of windows that overlap | Complete entries; later layers only those in the candidate source's best blocks of entries, its newest pinned |
| **Rotation in the index** | By halves | None | Keys at a block's first row, queries at their own | In pairs, or none | On every row | Entries at theirs, queries at their own | Keys at their group's first row, queries at their own; adjacent pairs |
| **Score** | Weighed sum over heads of `relu(q · k)` | The same | Sum of `relu`, not weighed | As V3.2 | `q · k` of each row; a block has its best *visible* row's | As V3.2 | As V3.2, in `bf16` (`Replay`) or `f32` (`Native`) |
| **Select** | The best `k` | The best; the unfinished block, if its config says so | The best, and the unfinished block | The best `k` | The best, with local blocks in the count | The best | The best `k` (`PickBest`) |
| **Shared by heads** | All | All | All | All | Those of one key head | All | All |
| **Other layers** | | May use an earlier layer's picks | | May use its picks, its keys, or both | | | Read a source's entries and keys, and an index's picks, as states and values of the step |
| **Read** | Latent | Latent | Grouped | Latent | Grouped | Rows of a window, and the chosen entries of a *second* compressor | Rows of a window and the chosen entries, one key-value head, in one softmax with a sink |

GLM-5's latent attention with its index is composed of shared parts in its crate (`latent_by_parts`): `GroupedLinearTransposed`,
`LayerNorm`, `CopyRows`, `PoolGated`, `IndexScores`, `PickBest`, `ExpandBlocks` and `AttendPicked`. Qwen4's index runs as parts that
any backend may have (`PoolKeys`, `RectifiedScores`, `PickBest`, `ExpandBlocks`, `AttendPicked`), and so does DeepSeek-V4.1's
(`PoolGated`, `IndexScores`, `PickBest`, `RowBlockMax`, `MaskBlocks`, `AttendPicked`), in its own mixer (`arch-deepseek4`'s
`Sparse`).

**Reads by picks.** `AttendPicked` reads, for each row, what each source gives it, the sources in order, in one softmax. A source
gives it in one form for all of the call's rows (`PickedReads`); the call's sources may differ:

| Form | What a row reads | Checked |
| ---- | ---- | ---- |
| `Listed { picks, order, lengths }` | Places that another op wrote on the device, `width` a row, in `order`, then `UNPICKED`: rows of a buffer of the step's rows, the call's from `queries.start`. A `Staged` read is given each row's length | When the batch runs, once the work that writes them is done: a wrong row fails the batch |
| `Ranges { rows, width }` | One range of places a row, ascending, known to the host: the call's own rows, from its first. A `Staged` read's lengths are theirs | When called, before anything is recorded: one a row, each held by its sequence, none after its row, at most `width` long |

`width` is a source's slots in a row either way, so `Blocks` lays out a row's slots alike; the call's widths in all, times its rows,
must be a size. A range reads as ascending picks of its places do, so the two forms give the same bytes. An empty range reads nothing.
A backend that reads ranges as picks writes them on the host (`range_picks`), each place below `UNPICKED`.

GLM-5's latent attention by parts reads ranges when no row of the step ranks its blocks (`best_blocks` gives no ids, by
`PooledIndex::ranks`): each row reads every place through its own, `0..place + 1`. No places are expanded or written on the device;
on the CPU and Metal no picks are checked or gathered either, the ranges checked when called, while CUDA writes the ranges as picks and checks them on the host. A step with a ranked row lists every row's places, as before, rows that read every place but rank among them (2,049 to 2,051
places at a `topk` of 2,048). Qwen4's index (`Indexed`) does the same, by its order of blocks (`BlockOrder::ByPlace`): when no row of
a call sees more complete blocks than it keeps, each reads the places its picks would list (`PooledIndex::unranked`), and the
index's queries aren't made, normed or turned; its raw and pooled keys are kept either way. Its read is `Wide`, whose ranges Metal
and CUDA write as picks on the host and upload. DeepSeek-V4.1 lists its picks.

**Linear.** Delta (GLM-5, Kimi Linear), gated delta (Qwen3-Next, Qwen3.5, Qwen4) and lightning (MiniMax-01) each keep a memory and
change it row by row. Delta and gated delta are separate op families in `rheon_layers::ssm`; what they share is the kind of state, a
`Recurrent` one of fixed-size tensors that a step replaces.

### Positions

| Slot | Choices |
| ---- | ---- |
| **Kind** | Rotation (RoPE), none (NoPE). A penalty by distance (ALiBi) as one's own combine. A learned relative bias (T5), a learned row (GPT-2): not built. One's own `Rotation` |
| **Frequencies** | Plain; Llama 3's (`Scaling::Smoothed`); YaRN's (`Scaling::Yarn`, as DeepSeek-V4.1's reference computes it; another family's is checked against that first). Linear, LongRoPE's: not built. They are tables, from a formula, that layers may share |
| **When they change** | Never. With the length (dynamic): not built |
| **What is turned** | The whole head (`Rotary`), its first channels (`PartialRotary`); its last channels, in adjacent pairs, and turned back (`Channels::Last`, `Pairs::Adjacent`, `Unrotate`: DeepSeek-V4.1's, in its own mixer). Several axes (vision): not built |

### The other part of a layer

A part that doesn't read the past is a `Feed`; routed experts are a part of their own, with an optional feed beside them on the same
input.

| Architecture | Type | Status |
| ---- | ---- | ---- |
| Gated (SwiGLU), products with or without biases | `Gated` | SiLU: built. GELU: not built |
| A feed scaled per row by a sigmoid gate | `Scaled<F>` | Built (Qwen's shared expert) |
| Two matrices (ReLU, squared ReLU) | | Not built as a feed or expert kind; an expert written in steps can be one |
| Routed experts (MoE) | `Routed`, slots below | Built |
| None: one part per layer, as Mamba | A layout without feeds | Built |
| One's own | A `Feed` | Built |

| Slot of routed experts | Choices |
| ---- | ---- |
| **Route** (`Routes`) | `Fused`: the backend's sigmoid router kernel. `Parted<S, P, W>`: logits on the device, the rest on the host. `Packed<S, P, W>`: finished on the device, for `Best`; `Softmax` with `OfScores` on CPU and Metal. One's own |
| **Score** (`Score`) | `Sigmoid`, `Softmax`, `RoundedSoftmax`, `SqrtSoftplus`, `Raw`. One's own |
| **Pick** (`Pick`) | `Best`; `Table`, by the token (DeepSeek-V4's hash). Best in groups: not built. One's own |
| **Eligible** | All, or a mask |
| **Weigh** (`Weigh`) | `OfScores` (divided by their sum or not, scaled), `SoftmaxOfPicks`. One's own |
| **Expert** (`Expert`) | `Swiglu`. Any written in steps (`Formula`, run `ByParts`): CPU, CUDA. One's own, with a `RunsExperts` |
| **Run** | `Own` (the backend's kernels), `ByParts`. From routes that stay on the device (`RunsRouted`): CPU, Metal; a way of making it of the backend, the catalog and the store (`MakeRouted`: `OnHost`, `Listed`, `Early`) |
| **In a spec** | `RoutedExperts<K, R, W, E>`, of `Swiglu` (described as a gated feed is) or one's own (`DescribesExpert`) and `Parted` or `Packed` with `OfScores` (`RouteSpec`, `OfScoresSpec`), `Parted` picking the best or by a table of tokens its description holds (`TokenTable`), or `Fused` with a bias to pick by (described as they are, its logits and weights unrounded, its epsilon its kernel's), run as `W` says (`OnHost`, `Listed`, `Early`), each block as `E` does (`Own`, or `ByParts`, its routes landing on the host): Qwen3.5's, Qwen4's, DeepSeek-V4.1's, GLM-5's (fused); experts declared for their records alone (`Spec::declare_records`, the layers that guess of Qwen4 and of GLM-5 where it doesn't guess). A bias to pick by (`RouterSpec::pick`, `Parted` routes, DeepSeek-V4.1's); a shared expert in the sum where the experts weigh their own picks (DeepSeek-V4.1's) |
| **Record layout** | One for all experts, or each its own |
| **Order of adding up** | By expert id, by pick (`CombineOrder`) |
| **Beside them** | Nothing, a shared expert (GLM-5, DeepSeek), a gated one (`Scaled`, Qwen) |
| **Around them** | A projection before and one after (latent MoE, Nemotron-H): not built |

An activation that depends on its row (Gemma 3n subtracts a cut-off from the row's own statistics): not built.

### How a part joins the stream

A residual is a `ResidualKind` (`rheon_layers::residual`).

| Name | What | Found in | Status |
| ---- | ---- | ---- | ---- |
| `Plain`, norm before | `x + part(norm(x))` | Llama, most | Built |
| Norm of the output | `x + norm(part(x))` | OLMo 2 | Not built |
| Norm of the sum | `norm(x + part(x))` | OPT (small) | Not built |
| Norms before and after | Both | Gemma 2, GLM-4 | Not built |
| Parallel | Both parts read the same row, and are added together | GPT-NeoX, Cohere | Not built |
| Scaled | A number on each addition | Granite | Not built |
| `HyperConnections` | Several streams, mixed by weights from the streams | GLM-5, DeepSeek-V4, DeepSeek-V4.1 | Built; in a spec, `HyperSpec` |
| `GatedStreams` | Several streams; a part reads their gated mean, and its output is added to each, weighed | Qwen4 | CPU, Metal |
| Sides | Two mixers in one layer, with a join | Falcon-H1 | Not built |
| One's own | A `ResidualKind` | | Built |

**Norms** are a slot: RMS that rounds twice or once (`NormRounding`), RMS without a weight, none, one's own. Layer norm exists only
inside GLM-5's index.

### Ends

| Name | Type | Found in | Status |
| ---- | ---- | ---- | ---- |
| A head of its own, or the embedding as the head | `Table`, scoring every row (`Whole`) or some (`Copied`) | Most | Built |
| An embedding and a head apart, such as on two devices | `Apart<E, H>`, of an `Embeds` and a `Scores` | | Built: CPU, Metal |
| Scaled embedding; squashed scores | | Gemma | Not built |
| Inputs for every layer | | Gemma 3n | Not built |
| Parts that add what they make of the step's tokens | `TokenPart`: `NGrams`, n-grams hashed into tables in memory or on disk; `arch-deepseek4`'s own `NGrams`, of compressed ids, its tables with scales | Qwen4; DeepSeek-V4.1 | Qwen4's: CPU, Metal. DeepSeek-V4.1's: built |
| A layer that guesses the next token (MTP) | `DraftJoin`: `StreamJoin`, fed the trunk's streams (in a spec, `StreamJoinSpec`); `ConcatJoin` (GLM-5's), fed its rows merged, its own residual plain (in a spec, `ConcatJoinSpec`) | DeepSeek-V3, GLM-5, Qwen4 | Built |
| One's own | `Ends`, or a half of them (`Embeds`, `Scores`), `TokenPart`, `DraftJoin` | | Built |

## How it is run

Replacing one keeps each operation within its [limit](numbers.md#promises), or says that it doesn't.

### Guessing ahead

With greedy picks, a guess is there for speed. Tested paths gave the same text as without guessing; a near tie may change a token.

| Guesser | What | Status |
| ---- | ---- | ---- |
| None | One token at a time | Built |
| The model's own layer (MTP) | Guesses in the step; the host or the device picks each row's token (a setting), and the plain scheduler decides what a check keeps on the host | Built (GLM-5, Qwen4) |
| From outside | Any line of guesses, checked by `Engine::check` | Built |
| Prompt lookup, draft model, early exit, trained heads, block drafting | | Not built |

| Slot | Choices |
| ---- | ---- |
| **Shape** | A line. A tree: not built |
| **Check** | The model's own pick. Sampling that keeps the odds: not built |

### The rest

| Slot | Choices |
| ---- | ---- |
| **Picking a token** | The best, on the device or the host. Sampled, with temperature, top-k, top-p, min-p and penalties (`rheon-sample`'s `Chooser`): on the host, and on the device on Metal and CUDA (CUDA's not run on a GPU). Limits of a pick, for tool choice. Grammars: not built. One's own |
| **Saved conversations** | Points in memory, which a read goes back to. On disk: not built (`Persist` has no implementation) |
| **Weight encoding** | Unquantized; MLX's affine at 1 to 6 or 8 bits, groups of 32, 64 or 128, set per matrix; FP8 and FP4 in blocks with their scales (`rheon-quant-fp`). GGUF's, GPTQ, NVFP4: not built. One's own `QuantFormat` |
| **Files** | Safetensors, read or memory-mapped. GGUF: not built. One's own |
| **Expert storage** | `Resident` (all loaded); `OnDemand` (slots for some, read when asked, or ahead by guesses, by threads); `Hosted` (a budget of records in host memory, between device and disk); `Disks` (reads from the sources added to it, safetensors folders or contiguous copies, past the system's cache on macOS and as whole blocks on Apple silicon). One's own `ExpertStore`, which may lay out its own memory (`Blocks`), or a `Reader` under `OnDemand`. Through the builder, what makes it: `MakeStore`, `MakeReader` (`Disks`, or `Given`, from the tensors the builder is given) |
| **Expert keep rule** | `Recent` (least recent goes), `Faded` (least used, uses fade), `Popular` (a group used most). One's own `Keep`, given to the builder as it is |
| **Expert predictor** | None; `Lookahead` (later layers' experts from their routers, on an earlier layer's rows). One's own `Guesses`; through the builder, `MakeGuesser`, bounded by what it reads of the model (`Lookahead`: `guesser::Routers`) |
| **Several hosts** | One; experts on the ranks a `Placement` gives (`ExpertParallel` over `Linked`), through the builder's `LinkedExperts`, over any number of ranks, assigned by `HelperShare` or one's own `AssignExperts`. Or on several devices of one host, or both (`ExpertPool`). One's own `ExpertProvider`, for what else runs experts. Splitting conversations or layers: not built |
| **Transport** | None, in the process, RDMA (`jaccl`). TCP: not built. One's own; through the builder, `MakeRequesting` and `MakeServing` |
| **Prompts** | Whole, or in chunks of a set length. Windows over layers: not built |
| **Many conversations** | One per engine. Batches whose members come and go: not built |
| **Adapters** | None; LoRA, as a term beside a product (`LowRank`), with a trainer on the CPU ([Training](training.md)). Other kinds: not built |
| **Activation type** | `bf16`, `f32`. `f16`: not built |
| **Arithmetic** | `Replay`: CPU, Metal and [selected CUDA operations](backends.md#cuda-backend). `Native`: built. Which weights a product uses: stored, rounded, fused, chosen by the model for a step's shape (`Model::arithmetic`) |
| **Exact claims** | Traits that record that a part is deterministic and independent of the batch and of cuts: `ExactOn` for a model on a backend (GLM-5's, Llama's, Qwen3.5's and Qwen4's, dense and with experts, on the CPU, and in `Dense` on Metal), `ExactPiece` for a model's pieces, of which a model composed in code is exact, `Exact*` for op families. A mode that refuses what isn't claimed: not built |
| **Observer** | None, hooks on each step (`Observe`), marks of the exchanges between ranks |
| **Backend** | CPU, Metal, CUDA. One's own |

## Construction failures

`Builder::build` and a worker's `run_over`, `run_once` and `start` return `BuildResult`. A failed build leaves other engines' health alone.
`BuildError` identifies the failed operation. A rank failure keeps the rank, operation and local cause. A component
that uses the execution contract keeps its original error. The owner can inspect the cause and try another build.

Settings distinguish parsing from validation at a setting path. Model selection distinguishes a family parser's error
from a valid configuration no model supports. Checkpoint reads name the file and tensor where known, including
the expected dimensions or byte count. Saving a store recording distinguishes creation from writing or flushing
and keeps the path and I/O error.

## What doesn't go together

| Doesn't work | Why | Seen |
| ---- | ---- | ---- |
| A window on a recurrent layer | It keeps no rows | By types |
| Experts on several hosts without a transport | Nothing to send with | By types |
| Training a part on another device | It has no backward | By types |
| A layer that reads the state of one on another device | What is kept doesn't cross | When a model is loaded |
| A way to run something, on a backend without its steps | It can't be calculated | By types |
| A layer that reads another's state, of other sizes or kind, or before it is written | It isn't what it reads | When a model is made |
| Picks by token without the rows' tokens | Nothing to look up | When the route runs |

**Works, though it may look odd:** recurrent layers beside attention, by turns. Experts with different numbers of bits. Positions in
some layers only.
