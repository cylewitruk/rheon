# Composable models

A model is a list of choices, and a ready-made model is a named list. What goes together is checked by types. Anyone can replace one
choice, or add their own, from their own crate. What isn't chosen costs nothing, and a new choice is fast without a kernel of its own
wherever that is possible.

**Built:**

| | Described in |
| ---- | ---- |
| The slots, their rules and the ready-made choices of each | [Ready-made parts](../design/ready-made.md) |
| A decoder made of parts, any list of them a layer; states that one part writes and others read; a replaced expert or route kept through a split over hosts; experts of one layer stored in different layouts | [Crates](../design/crates.md), [execution](../design/execution.md#step-ir), [experts](../design/experts.md#catalog-and-records) |
| Settings in layers, taken strictly, with what nobody read listed; which model a folder is; the builder | [Composition](../design/composition.md#builder) |
| Trained adapters, as terms beside a logical product | [Training](../design/training.md) |

What follows is open. Each part can be taken alone; the [order](#order) is at the end.

## Experts of one model, stored differently

An expert of a layer may have a layout of its own (bits, group size), and Metal runs a layer's unlike layouts. Not built:

| | Today | Then |
| ---- | ---- | ---- |
| **Format** (MLX's, GGUF's, …) | One per model | A sum of formats, as a type: `OneOf<(Affine, Mine)>`. An expert says which it has |
| **Shape** (other widths, a pruned expert) | One per layer | Per expert, if it keeps the branch's input and output. A launch takes experts of one shape, scratch is sized per group, and each output returns to its pick's place |
| **Slots of a store** | All as large as the largest record that the rank holds, so a 2-bit expert takes an 8-bit one's place | Classes of sizes, each with slots, or one region that is divided ([blocks](../design/backends.md#what-every-backend-provides); an arena in the tests does it, rheon's stores don't). Measured against each other. Taking the smallest slot that fits can strand a request, as a small expert may sit in the only large one: assign before pinning, or finish small ones in a wave of their own |
| **Rules of a cache** | Count experts | Count bytes, and the time to read them |
| **Who has which layout** | What a checkpoint or a copy stores | Also a list that a converter writes |

**Several versions of one expert,** say 8 bits in memory and 2 on disk. A rule picks one: by its place in the route, by layer, or
by what happens to be loaded. The last makes answers depend on timing, so such an engine isn't labelled
[*Repeatable*](../design/numbers.md#promises), and a replay of it needs the recorded decisions.

A version is chosen **per pick, once:** two rows may want different versions of one expert in the same step. Routing keeps the expert's
id. The chosen version goes with the pick: through the reader, the lease, a request to another host and its retry. Today's requests are
grouped by id alone; a key would be the expert and its version, while routes, masks, ties and ownership keep the original id. A rule
that depends on what is loaded gets a view of the store, which says what is ready and what is still being read.

## Presets and overrides

```rust
/// Somebody else's: one choice inside one of its choices is another, the rest is the preset's.
type Mine = WithExpert<Glm53Flash, MyExpert>;

let engine = Engine::for_model::<Glm53Flash>()
    // …
    .expert::<MyExpert>()                     // as `WithExpert`
    .config(|c| …)                            // the last word over what the file says
    .hook(AfterMixer, Steering::new(/* … */))
    .adapter(Lora::load(&path)?)
    .build()?;
```

- **A wrapper replaces one slot and forwards the others,** so a model with several kinds of layers keeps them. `Model` names a type per
  slot, and GLM-5's `Parts` can be replaced from outside; no wrapper is built, nor any of these steps of the builder.
- **A model's config can be overridden,** by layers given on purpose and by code. If a config asks for something else than the
  type has, loading says so and stops today; the caller's value then counts. What is merely unusual isn't refused.
- **Model identity** covers every choice, changed setting, adapter (its contents, targets and order) and hook that can change answers.
  Saved states and caches of another are refused. Today ranks compare configs, and a sequence of another model is refused.
- **GLM-5 is an architecture of its own,** not a list of these choices ([reduce](45-reduce.md#after-this-plan)). Its bytes don't change
  when it becomes one: today's tests, with Replay, decide.
- **Every setting of the authors is on one of three lists:** read, refused, or doesn't matter here. `generate.py` writes theirs
  down, with the default values, and a test compares them with ours, so that a new one is noticed when the version of their code
  changes. Llama has that test; the other families don't.
- **No `untagged` enum around a whole document,** as it hides which setting was wrong, and what nobody read. GLM-5's and Qwen3.5's
  configs have one.

## Kernels: composed, too

A GPU is fast when several steps happen in one kernel, with no waiting and no scratch memory in between. Composing only in Rust loses
that. So kernels are composed as well.

| | What a new choice is | What its author writes | Speed |
| ---- | ---- | ---- | ---- |
| **1** | A setting of an existing kernel: a window, other heads, another layer's cache | Nothing | As the kernel |
| **2** | A formula where the kernel already has what it needs: its inputs, its place among the lanes, a sum or a wait in between, a rounding | A few lines of the GPU's language, as a piece | One launch, as before. *Equal speed is to be measured* |
| **3** | Another loop, or other memory: a new scan, a new cache | A kernel, with the recording interface | What they make of it |
| **4** | Anything, for now | Nothing but the steps' order | More launches and scratch. Good enough to be right, and to compare with |

Built: row 1; row 4 for experts (`ByParts`) on the CPU and CUDA, not on Metal; and steps from scores to weights, which Metal's
attention interprets from a list of its own. The CPU does all of it with generic Rust.

- **Where the line is:**

  | Choice | Row |
  | ---- | ---- |
  | Gemma's GELU in a gated expert | 2: the end of an existing kernel |
  | Llama's rotation | 2, if the template has both channels of a pair (built as a launch of its own) |
  | gpt-oss's sink | 2, if it enters the softmax's maximum and sum exactly once, also when keys are cut into tiles (built in the kernel) |
  | DeepSeek-V4's compression, Mamba's scan | 3 |

- **How.** New formulas are put into the *text* of a template, with named holes. Choices that the text already has are *function
  constants*. Function tables aren't used: they call indirectly.
- **A piece is trusted code,** as a kernel is. Types say nothing about its effects, so it declares what it reads, writes and waits
  for, and is compiled with the same rules for roundings and joined operations. Anyone can run one. It gets labels once it was
  compared with "by parts". It is part of the arithmetic profile, as the order of operations can change with it.
- **What is cached.** Pipelines are kept in memory, per backend. Then also on disk, in the GPU's own archive, and made anew if it
  doesn't fit. The key is what changes code: the text and its headers, options, entry point, constants, pipeline settings. Sizes
  and weights aren't in it. Reported: how many pipelines, and the start, cold and warm.
- **Measured** against a hand-written kernel of the *same* formula, for decoding and prompts apart.

```rust
/// A way to run part `P` on backend `B`. A type of its own, so that anyone can write one.
pub trait Runs<B: Backend, P: Part> { /* … */ }
```

| Way | What |
| ---- | ---- |
| `Own<P>` | The backend's kernels, with the choices' pieces in them |
| `By<ByParts, P>` | Built of small steps that every backend has |
| `By<MyKernels, P>` | Somebody's own |

- The way is named in the type, never picked silently. Experts have this today (`RunsExperts`: `Own`, `ByParts`), and nothing else.
- A kernel is `Self`, because Rust refuses `impl Fused<Part<Mine>> for Metal` in a third crate.
- **Somebody's own kernel on Metal needs a public way to record.** It names each buffer and whether it is read or written, as ours
  do. A kernel could still write where it said it reads, or past the end, so recording one is `unsafe` in the backend's crate: its
  author promises what it does. Ours stay behind safe calls, and core and the layers stay without `unsafe`. That interface is
  private today.

## Plans

1. **One open role,** `Part`. Its owner is resolved once, when the plan is made, and not by asking lowerers in turn. It declares
   operand kinds and types, the states it reads and writes, and where it may run. Today a role is a block of core's enum.
2. **Reads beyond activations.** A route and a token part read tokens today. Open: positions, and what the model adds (inputs for every
   layer). A role names which of them it reads.
3. **Parts side by side.** A layer is a list of parts, one after another; a layout has no place for two on the same row, with a join.

## Hooks

A hook sits at a *logical* point, before stages are fused or split over hosts, and those rewrites keep it. None is built but `Observe`,
which is told of whole steps.

| Kind | What it may do | Example | Changes answers? |
| ---- | ---- | ---- | ---- |
| **Watch on the device** | Read a value, write its own buffers | Counts, captures, calibration | Never |
| **Deliver to the host** | Get a value after its step completed. Also told if it was cancelled | Profiles, logs | Never, and no GPU wait is added for it |
| **Change** | Replace a value | Steering, masks, a filter of scores | Yes |

| Point | Values |
| ---- | ---- |
| Before and after the embedding, each mixer, each feed-forward, each routed branch, and the head | Activations, scores |
| Before ranking; after routing | Scores of experts; the route |
| Before and after experts | Picks; outputs per pick |
| Rows that join a state | Rows |
| Before a token is chosen | Scores |

- **Order** at one point is the order in which hooks were added. (Tried in a throwaway program, on the compiler alone; not in
  plans, nor with composed kernels.)
- **No hook, no code,** and the same plan, launches and scratch as without hooks: that is a test.
- **A hook needs its value to exist,** also one that only watches: it may have to be written out, and kept longer. So a kernel can't go
  across it, unless the hook is itself a piece (row 2). Others still fuse. The engine lists what isn't fused, and why.
- **Several hosts:** a hook says whether it runs where the value is, or on each part of it.

## An interface for odd ideas

Someone with an idea nobody thought of must be able to build it on rheon *without forking it*. That is a requirement of the interface,
as much as speed is. What still needs a fork:

| To change | Without a fork |
| ---- | ---- |
| How something is calculated, on a GPU | A piece, or a kernel of one's own, with the same recording interface as ours |
| What happens between steps | Drive the engine oneself: run a range of layers, look at states and values, accept or take back, choose the token. A range of layers keeps its pending step and its leases until it ends or is cancelled |
| What stages hand to each other, and what the CPU runs | A model's own enum of extra values and commands, beside the built-in ones. A part can pass buffers on to later parts; core's kinds of values and the CPU's commands are closed |
| Numbers and lists | Some are data already; also a function of layer, expert, tensor name or step |

- **No private shortcuts.** A crate outside the workspace replaces each slot in CI, so a slot that closes is noticed. Today it
  ([`examples/foreign-expert`](../../examples/foreign-expert)) brings an expert and a way to pick. Left: a mixer with a state of
  its own, and the other slots. `rheon`'s own tests bring a store, a reader, a guesser, a placement and a format.
- **Promises are labels, not locks.** Something that changes answers, depends on timing or has no tests *runs*. It loses the
  [promises](../design/numbers.md#promises) it can't keep, and the engine can say which and why. An `Exact` mode is the one that
  refuses, and it is asked for. Neither is built.
- **Unstable is better than closed.** What isn't settled is behind a feature named `unstable`, not private.

## What it costs

| Cost | To do |
| ---- | ---- |
| Compile time, size of the program | Measured: two presets, before and after each step. Not done for any step yet |
| Compiling kernels when loading | Kept on disk. Measured |
| Combinations nobody tests | Presets are tested. Each choice is tested alone against public code |
| Too general, too early | Macros for wrappers come when the families show what repeats |

## Order

| | What | Shown by |
| ---- | ---- | ---- |
| 1 | **What the first slice left, on the CPU:** two versions of one expert in one step, across a split. Two hooks that don't commute, and one at experts across the split | Today's tests, a crate outside the workspace in CI |
| 2 | **What the second slice left:** Llama on Metal; a real Llama checkpoint and its speed ([step 2b](../roadmap.md#order)); a mixer with a state of its own from a crate outside the workspace | A test on Metal against public code; the checkpoint against MLX on the same files |
| 3 | **Composed kernels, on Metal:** one template, three pieces, against the hand-written kernel | Bytes and speed, when the GPU is free. *If pieces are slower, this plan changes* |
| 4 | **The rest of the slots:** Nemotron-H's experts, Gemma's norms, parts side by side, a made-up Mamba layer; and, each with its model, the [indexes](../design/ready-made.md#reading-the-past) that aren't there: rows as candidates, blocks scored by the rows that can be seen, choices by group of heads, another layer's picks in GLM-5 (refused today). Others are in [Model families](../design/families.md#what-families-need) | Public code |
| 5 | **The recording interface,** and adapters as a piece of the product's kernel, experts' products split over hosts too | The same bytes as the separate products, added where it was declared |

## Not decided

| Question | For now |
| ---- | ---- |
| Are `Either` and `Same`, nested, enough, or a sum of any number of mixers? | Nested, until a preset has four kinds |
| How are pieces written: the GPU's language, or a small language of ours that also makes the CPU's? | The GPU's, until two backends need the same piece |
