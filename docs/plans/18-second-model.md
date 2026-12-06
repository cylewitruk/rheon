# A second model

The CPU part of [roadmap step 2b](../roadmap.md#order), and the second slice of [Composable models](15-composable-models.md): what layers keep of the past. A small Llama, made of choices that anyone can replace. CPU first.

**Done when** a made-up Llama matches its authors' code, layer by layer and as a whole, and so do layers that share a cache, slide a window or norm their keys. A crate outside the workspace brings a layer with a state of its own.

Step 2b is done only with a real checkpoint and its speed against MLX. GLM-5 stays as it is here. It moves onto the same shell later, with its bytes unchanged.

## What is fixed today

| Today | Where | Who can't be expressed |
| ---- | ---- | ---- |
| A model is a crate that wires its own layers | `Glm5` | Everyone else, without copying it |
| GLM-5's state is an enum of its own layer kinds. Core doesn't ask for that, but there is no other example | `arch-glm5/state.rs` | A layer from another crate, in an existing model |
| A layer owns its cache | `SequenceState::layer` | Gemma 3n |
| A cache keeps every row | The same | Gemma 3, gpt-oss, Mistral |
| Plans don't know which states a stage uses | `Stage` | A pass could move a reader before its writer |
| Attention is one operation, without positions | `LatentAttention` | Nearly all |
| The embedding isn't the head | `Glm5` | Small Llama, Qwen, Gemma |

## The shell

One public type runs models of this shape: `Decoder<M, B>`, in `rheon-decoder`. A model is a list of choices:

```rust
pub trait Model: Send + Sync + 'static {
    /// Settings, all of them.
    type Config: DeserializeOwned;
    type Quant: QuantFormat;
    /// Reads the past.
    type Mixer;
    /// The other part of a layer.
    type Feed;
    /// How a part's output joins the stream.
    type Shortcut: ResidualKind;
    /// From tokens to the first stream, and from the last to scores.
    type Ends;
}
```

- **Bounds are on the impls,** as for `Parts`: `Decoder<M, B>` is an `Architecture<B>` where `M::Mixer: Mixer<B, M::Quant>`, and so on.
- **Several kinds of layers** are a sum, and which layer has which is data. `Same<A, C>` joins two that keep the same, so that one may read what the other wrote. `Either<A, C>` joins two that don't.
- **A layer is a list of parts,** in the plan. A preset may have one part per layer, or two side by side.
- **A preset** is a crate with a config, names of tensors, and one `Model`.
- **Without experts,** `Architecture::Experts` is the set of `NoExpert`.
- **An override** is a type that forwards all but one choice, as in plan 15. One for each slot is written by hand here. A macro comes when they repeat.

## Mixers and what they keep

A mixer says what it computes. A *state* says what is kept, and is a choice of its own. Both were [tried out](#tried-out).

```rust
/// Where a sequence is, and how many rows a step has of it.
pub struct Place { pub start: usize, pub rows: usize }

/// What is kept of one sequence. Kept parts are shared and never written.
pub trait State<B: Backend>: 'static {
    type Params: Clone + Debug + PartialEq + Send + Sync;
    type Kept: Clone + Send + Sync;
    type Step: Send;

    fn empty(b: &B, p: &Self::Params) -> Result<Self::Kept>;
    fn stage(b: &B, p: &Self::Params, kept: &Self::Kept, at: Place) -> Result<Self::Step>;
    /// Those that are kept, or may be.
    fn buffers(step: &Self::Step) -> Vec<&B::Buffer>;
    /// Whether the first `accepted` rows can be kept without the rest. A step may hold points that it can go back to.
    fn can_keep(p: &Self::Params, step: &Self::Step, at: Place, accepted: usize) -> bool;
    /// What is kept then. Can't fail, and changes nothing.
    fn kept(p: &Self::Params, kept: Self::Kept, step: Self::Step, at: Place, accepted: usize) -> Self::Kept;
}

/// A state, as one operation has it.
pub struct Held<'a, B: Backend, S: State<B>> {
    pub params: &'a S::Params, pub kept: &'a S::Kept, pub step: Access<'a, S::Step>, pub at: Place,
}

/// What the stage declared, and no more.
pub enum Access<'a, T> { None, Read(&'a T), Write(&'a mut T) }

pub trait Mixer<B: Backend, Q: QuantFormat>: 'static {
    type State: State<B>;
    type Weights: Send + Sync;
    /// One call for all sequences of a step.
    fn encode(b: &B, batch: &mut B::Batch, weights: &Self::Weights, shape: StepShape, x: &B::Buffer,
              states: &mut [Held<'_, B, Self::State>], out: &mut B::Buffer) -> Result<()>;
}
```

| State | Keeps | Can be cut |
| ---- | ---- | ---- |
| `Rows` | Keys and values of every row, or of the last ones that any reader needs | Yes |
| Delta's, in GLM-5 | A memory | No: it is replayed |
| Somebody's own | | As they say |

- **Write, then read.** A writer fills the step's part, gives up that borrow, and reads it with the kept ones. Others get the step's part to read, or not at all. Commands keep buffers, so nothing queued borrows a state.
- **A state has one writer per step, and any number of readers.** The model lists its states. Each layer names one, and whether it writes it. Lowering asks for a state by its number instead of a layer by its, and gets no more than its stage declared. That is bound where the stage is dispatched.
- **What was staged is what publishes.** A step's buffers have identities. If they were exchanged for others, such as another sequence's, or may still be written, nothing is published. Nor is it if no plan wrote the states.
- **All or nothing.** Every state of a sequence is asked whether it can keep the accepted rows. Only then are new ones made, and put in place together. Nothing accepted: nothing kept. One that can't: all are replayed.
- **A checkpoint** has the model's own identity, the position, and each state once.

### Rows that are dropped

`Rows` knows the *absolute* place of its first row, and the longest window of those that read it (`None`: all of them).

| | |
| ---- | ---- |
| **Kept** | Only when a step is published, and measured from its *accepted* end: what the longest window needs for the next row |
| **In a step** | All kept rows, and all of the step's, until its last reader. So a check of more rows than the window, of which one is accepted, has all it needs |
| **Read** | Which rows a layer may read is its *sources*, not what happens to be kept. A full cache can serve a layer with a window |
| **Memory** | Publishing only picks ranges of buffers, and can't fail. If what this branch keeps is more than twice what it needs, the *next* step also moves the needed rows into a buffer of their own, and publishes that. The state's writer records the copy. The step itself still reads the old buffers |
| **Bounds** | Of the buffers that states hold, without what a backend needs for a copy. *Kept after a step that published:* at most twice the needed rows, and what that step brought. A step that keeps nothing leaves it as it was. *While a step runs:* the old buffers, the new one and the step's rows as well. A checkpoint or a fork keeps what it has on its own account, for as long as it lives. Each is tested, counting every buffer once: undoing again and again, one large cut and then a step of one row that is undone, a move that is cancelled, a live fork |

### States in plans

A stage says what it does with which state: `Writes`, `ReadsStep` (what this step's writer wrote, with the kept rows), or `ReadsKept`.

- `depends_on` follows them.
- The model says which a block of which layer has. `validate` compares each stage with that, so a lost or another cache is found, even one of the same shape. Two writers of one step, and a `ReadsStep` before its writer, are refused.
- A plan uses only states that are there. It writes all of them, or none: then it advances nothing.
- A rewrite gives each effect to the one new stage that has it. Copying it to several makes several writers, and is refused.
- The whole plan is checked before any segment is committed.

## Attention in steps

Attention with keys and values is put together from steps. Each says where it rounds to the activation type `T`.

| Step | Native | Their code in `bf16` |
| ---- | ---- | ---- |
| **Project,** queries, keys, values, output; with a bias or not | `T(x · Mᵀ + b)`, once | The same |
| **Norm** per head, or nothing | Llama's kind: `T(T(v / rms) · w)`, as built. Gemma's kind: `T(v / rms · w)`, or without weight. A type | The same |
| **Rotate** by position, or nothing | `T(q · cos + half(q) · sin)`, all in `f32` | `cos`, `sin`, each product and the sum rounded. The original code does it in `f32` |
| **Attend** | Scores in `f32`. The softmax's sum and that of values keep more digits, as in a long text many small weights count beside a large one. Then once | The product, the scaled score, weights and the sum rounded |

A plain `Linear` rounds before a bias could be added, so a product with a bias is a step of its own, with today's as the one without. Llama may have biases on all of its products, also in the feed-forward layer.

`Attention<K, A, C, N, R>` is the ready-made mixer: its *keys*, *sources*, *combine*, norms and rotation are choices. The last three have defaults. Its state is what its keys are kept in.

| Choice | Built now | Whoever wants another |
| ---- | ---- | ---- |
| **Keys** | Grouped: keys and values of heads, where several query heads share one. Their number must divide | A type: how queries, keys and values are made, in which order they are normed and rotated, and what is kept |
| **Positions and frequencies** | A row's place in its sequence, also when sequences of different lengths share a step: a list of spans. Frequencies are a table, made from settings: plain, and Llama 3's. A layer has its own table | Another table needs no kernel, also one that changes between steps |
| **Sources** | Through the row itself: all, the last `n`, or those of its block of `n` | A type: which rows of a state row `r` reads |
| **Combine** | Steps of scores, then a softmax, with a sink or not. A step is a function of each score, or a head's own value, alone or times the distance | Other steps, in any order. A backend sees them all, so it can make one kernel of them. Anything else is a mixer of one's own |
| **Scale** | A number: `head^-1/2`, or 1 | |

- **A recurrent mixer** uses none of this.
- **Independence.** A row's softmax is over its own keys, in their order, whatever else is in the step, and however the cache is cut into pieces. That order is fixed: from the oldest, one by one on the CPU. Seeing the same keys isn't enough for the same bytes.
- **On Metal** the steps become pieces of one kernel. This plan has none.

| Preset | Which layers | Norms | Sources |
| ---- | ---- | ---- | ---- |
| Llama | All alike | None | All |
| Qwen3 | By its config: full or sliding | Queries, keys | By layer |
| Mistral | All alike | None | A window, or all if its config has none |
| Gemma 3n's attention | By its config, with a table of frequencies for each kind | Queries, keys, values | By layer. The last layers read what the last writer *of their own kind* wrote |

A preset follows its config. It has no choice of its own where the config has one.

## Ready-made mixers

The mixers of the [catalog of ready-made parts](../design/ready-made.md), which has the other slots too. This plan makes these ready: full, sliding and chunked attention; shared, grouped, latent and recurrent states; rotation, plain and Llama 3's, and none; three kinds of norms; tied ends; and GLM-5's two mixers, as parts.

| Name | Is | Found in | When |
| ---- | ---- | ---- | ---- |
| `FullAttention` | `Attention<Grouped, All>` | Llama, Qwen | Here |
| `SlidingAttention` | `Attention<Grouped, Window>` | Mistral, Gemma, gpt-oss | Here |
| `ChunkedAttention` | `Attention<Grouped, Chunk>`: only its own block of rows | Llama 4 | Here: the formula, without the model |
| `SparseAttention<K, I>` | `Sparse<K, I>`: keys `K`, and an index `I` that chooses what is read | See below | The contract, and GLM-5's index, here |
| `LinearAttention<T>` | `Linear<T>`: a memory, and a transition `T` | GLM-5, Kimi Linear | The contract, and delta's transition, here |
| `StateSpace` | A selective scan | Mamba, Nemotron-H | Later. A made-up recurrent mixer stands in |
| One's own | Any type that is a `Mixer` | | Here |

### Sparse is one architecture

The authors' code says so: GLM-5's index is a subclass of DeepSeek-V3.2's. An index scores candidates for a row and picks some of them. Then attention reads those. Families differ in [how it decides](../design/ready-made.md#reading-the-past):

```rust
/// Chooses what a row reads. Its parts are tied together by their types.
pub trait Index<B: Backend>: 'static {
    /// What a row asks with.
    type Query: Query<B>;
    /// What survives a step, and which candidates it has. A row may see only some of them.
    type Memory: State<B> + Candidates;
    /// Scores of those candidates for that query.
    type Score: Score<B, Self::Query, Self::Memory>;
    /// Scores to what is read.
    type Select: Select<B, <Self::Memory as Candidates>::Entry>;
}

/// What each row reads: a value of the step, which a later layer may read, too.
pub struct Chosen<E> { /* for each row and group of heads: entries of kind E, in order, and how many count */ }
```

- **What several families use** is in `layers-attn`, named for what it does. **What one family does** is in its `arch-*` crate: GLM-5's gated pooling, with Replay's rounding, is `arch-glm5`'s `Memory`. Nobody else knows it.
- **A kernel for the whole.** GLM-5's kernel does all of its index and its attention at once, with its own order and rounding. It is the backend's `Own` way for *that* composition, and refuses others. Other compositions run by parts, once the parts are there.
- **Built here:** the traits; the main query, weighed scores, the best `k` with and without an unfinished block, all heads; GLM-5's memory. By parts on the CPU, against its kernel in `Native`, at `k - 1`, `k` and `k + 1` rows, and where a block is completed over two steps. Up to `k` rows, all that may be read are, in order: without the unfinished block if its config leaves it out, which shows with fewer rows than a block. What the index keeps is updated then, too. Replay stays the kernel's.
- **Later, each with its model:** rows as candidates, and rotation in the index; blocks whose score depends on which of their rows can be seen; choices by group of heads; picks of an earlier layer, which rheon refuses today; compressed entries, which may stand for rows that are read as well and come in a fixed order after them.

The same rule holds for `Linear`: delta's transition is a behavior. Whether gated delta and lightning share its projections is found out with the second.

**Three ways to put them together:**

| | Means | Example |
| ---- | ---- | ---- |
| **Between layers** | `Either` or `Same`, and a list of which layer has which | GLM-5: `Either<LinearAttention<Delta>, SparseAttention<Latent, GlmIndex>>` |
| **In one layer** | Two parts side by side in the plan, and a *join* that says how they come together, with its scales. Each has its state | Falcon-H1: a state space beside attention |
| **In one attention** | Its choices; `Both` for sources | A window and what an index chose |

**What is valid is checked when compiling,** by what each choice needs of the others. Marks alone aren't enough: a preset that can run has the backend's operations for its choices, and the join for its sides.

| Choice | Needs |
| ---- | ---- |
| A source | Keys that it can read: it is implemented for those |
| Any source | Keys, kept as rows. A memory has none, so a recurrent mixer has no sources to choose |
| `Same` | Two that keep the same |
| `Both` | Both, of the same keys. Which is which, and their order, are part of it |
| Sides | A join for the two |
| Everything | The steps on the backend |

A refused one says what is missing, also deep inside another. Sizes that don't fit each other are data, so they are refused at load: heads that don't divide, a layer that reads a cache of other sizes. Nothing is refused for being unusual.

**GLM-5's two mixers** are these architectures with GLM-5's behaviors. Today's kernels run them, with the same bytes. They are told the step's shape, as a check and a prompt of the same rows round differently in Replay. A made-up model of linear and sparse layers runs on the shell, against GLM-5's own layers. Only its router and its preset come later.

## Ends and shortcuts

- **Ends:** the embedding and the head are one matrix or two. Tied ones are one buffer, loaded once, which a test counts, as equal scores can't show it. A scale of the embedding and a squash of the scores are numbers, `1` and none by default, with Gemma's values later.
- **Shortcuts:** `Plain`, as built. A norm after a part comes with the first model that has it. It is a `ResidualKind` of its own.

## Settings

As [planned](15-composable-models.md#settings), in `rheon-settings`: layers, then strictly into structs, with the unread ones listed. `rheon-bench` uses it, too, instead of its own.

- A model's crate has only structs. Nothing in it reads files.
- **Llama's** come in two spellings of the rotation (`rope_theta` and `rope_scaling`, or `rope_parameters`). Both are read, and if both are there, what wins is what wins in the authors' code.
- `generate.py` writes down every setting that the authors' code knows, with its default. Each is *read*, *refused* (with what it would change: a dropout isn't, as it's for training), or *doesn't matter*. A test fails if one is on no list.
- Refused only if it can't be calculated: an activation or a formula of frequencies that isn't there.

## Families, held against it

| | Fits | Doesn't, and why that is all right |
| ---- | ---- | ---- |
| **Llama** | All of it | |
| **Gemma 3n** | Shared caches, windows, norms, scale, tables by kind of layer | Inputs for every layer, norms after parts, sparse activations. The slots are there, the choices come with the model |
| **Mamba** | A mixer with a state of its own, one part per layer | Its scan is a kernel of its own. A made-up recurrent mixer stands in for it in the tests |
| **GLM-5** | Its mixers, wrapped here, with their states. Its shortcut is one | Its router needs a stop in the middle of a step. The shell has none yet: the piece that moves GLM-5 adds it |

## Tests

| | Shows |
| ---- | ---- |
| `frequencies`, products with biases, norms, `Rotate`, `Attend` alone, against the authors' code, `f32` and `bf16`: weights of norms that aren't one, biases that aren't zero, positions far on | Formulas |
| In `bf16`: against their eager code *and* a more exact answer on the same inputs, with limits that were set on others | That `Native` is at least as right |
| A made-up Llama (one with all biases, tied and not), a Qwen3 with both kinds of layers, a Mistral with and without a window: every layer, and a run with nothing forced | Whole models |
| `Sparse` by parts against its kernel (`Native`), and with another `Score` and another `Select` that a test brings | Behaviors are replaceable |
| Linear and sparse layers on the shell, against GLM-5's own, byte for byte; a check and a prompt at the same place | Wrapped mixers, and unlike kinds in one model |
| Rows of blocks (`Chunk`), alone and against their mask, also in the middle of a step | Chunked attention |
| Each name compiles, alone and with the others; each invalid one is refused with its reason (compile-fail) | Valid compositions |
| Gemma 3n's attention layers, with two writers of the same shape and readers of each | Shared caches |
| A prompt in pieces, decoded, several sequences of different lengths in a step, verified rows, undone rows, a checkpoint and a fork: the same bytes | Independence, and states |
| A window in the middle of a chunk, at its edge, longer than the prompt; a check of more rows than it, with one accepted, and the next row; what stays allocated | Windows |
| A window and a state that can't be cut, undone; then a checkpoint and a fork go on | All or nothing |
| A wrong cache of the same shape, a lost read, a reader moved before its writer, two writers, one effect on two stages, a segment that fails between writer and reader | Plans |
| `examples/foreign-mixer`, outside the workspace, in CI: a mixer, with a state that can't be cut, beside attention in one model | Nothing in rheon is changed for it |
| Settings: every one, in both spellings, alone and together | Read, refused or known not to matter |

Planted mistakes: a head off by one, keys of the wrong group, positions from zero in each chunk, positions of another sequence, a half that is rotated the other way, a window one too short or too long, a reader that misses the step's rows, rows kept that weren't accepted, a tied head loaded apart, a bias after rounding, the other kind of norm.

## Order

**Steps 1 to 4 are done,** on the CPU. 5 and 6 are open.

| | What | Shown by |
| ---- | ---- | ---- |
| 1 | `rheon-settings`; Llama's config | Their settings |
| 2 | `Rotate`, `Attend`, biases on the CPU | Their formulas |
| 3 | `State`, `Rows`, what is dropped; states in plans | Invented mixers |
| 4 | `Decoder`, `Attention`, Llama | Their whole model |
| 5 | Qwen3, Mistral, Gemma 3n's layers, blocks; the foreign mixer | The tests above |
| 6 | `Sparse` and `Linear` with GLM-5's behaviors, run by its kernels; `Sparse` by parts; the names; what is valid | GLM-5's own layers |

**Later, each on its own:** GLM-5 on the shell, Metal (as [composed kernels](15-composable-models.md#kernels-composed-too)), a real checkpoint and its speed against MLX, routed branches in the shell, a contiguous cache, the rest of Gemma.

## Tried out

A throwaway program of two crates, with an invented backend:

| Works | Not tried |
| ---- | ---- |
| Which choices go together: valid names compile, alone and nested, and three kinds of invalid ones don't. Two unlike mixers share one state. A mixer and a state from another crate beside attention, as `Either`. A layer that reads what an earlier one wrote in the same step. A window. A state that can't be cut, so that nothing is. Checkpoints, and one of another model refused | Plans, several sequences, quantized weights, devices |

## Not decided

| | Choices |
| ---- | ---- |
| Whether `Either` and `Same` are enough, or a sum of any number | Nested, until a preset has four kinds |
| A stage that uses two states at once | Not until a model needs it. Each is asked for on its own |
| States that don't all advance together, as a draft head's | With the first such model. Until then a sequence has one position |
| Who turns a sequence's place into positions, if a model has its own | `Positions`, with one choice for now |
| Whether biases are part of a matrix or beside it | Beside it: `Linear` stays as it is |
