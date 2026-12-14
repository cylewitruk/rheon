# Composable models

The engine is already composed: stores, policies, parallelism, guessing. A *model* isn't. GLM-5 is one crate that wires its own attention, router and experts together, and the layer families have its shapes. This plan takes models apart, before more is built on them.

**Goal:** a model is a list of choices. A ready-made model is a named list. Every slot has [ready-made choices](../design/ready-made.md), and what goes together is checked by types. Anyone can replace one choice, or add their own, from their own crate. What isn't chosen costs nothing, and a new choice is fast without a kernel of its own wherever that is possible.

## Two kinds of choices

| | Decided by | Replacing it | Examples |
| ---- | ---- | ---- | ---- |
| **What the model is** | The weights | Makes another model, with another identity, even if the shapes fit (another activation, say). Shapes that don't fit can't be loaded | Attention, word order, experts, shortcuts |
| **How it is run** | The user | Keeps the answers, or says that it doesn't | Weight format, activation type, where sums are kept, caches, guessing, hosts, kernels |

They are separate lists, so that nobody changes a model by tuning its speed.

## What a model is

| Slot | Choices |
| ---- | ---- |
| **Mixer** | See below |
| **Feed-forward** | Dense, or a routed branch with or without a shared one beside it |
| **Shortcut** | One stream, several; norms before, after or both |
| **Ends** | Embedding, its scale; head, tied or not; squashed scores |
| **Layers** | Which kinds there are: an enum, checked when the model is loaded. *Which layer has which* is data from the config |

**A type or a number?** A type if it needs other code or other state. A number if only a size changes: heads, widths, epsilons, thresholds, a window's length.

### Mixers

Three contracts, as "what is read" alone isn't enough: a window may have dropped rows, some entries exist only once a group is complete, and a layer may read what another one keeps.

| Contract | Says | Examples |
| ---- | ---- | ---- |
| **State** | What a step adds, and when it becomes visible. One writer and one commit per step; other layers are named as readers. Whether it can be cut, or must be replayed | Keys and values, shared by heads, latent; a window; compressed groups; a recurrent state |
| **Sources** | Which rows of which state a row may read | All, a window, blocks, the choice of an index, recent rows *and* compressed ones |
| **Combine** | Scores, how they become weights, the sum | Softmax, with a learned sink or not; norms of queries and keys; rotation, on the projections that have positions |

Recurrent mixers (delta, gated, selective scan) are a state transition, without sources.

### Routed branches

| Part | Choices |
| ---- | ---- |
| Around the branch | Nothing, or one projection into a smaller space before and one back *after* combining. Routing and the shared branch keep the original input |
| `Score`, `Pick`, `Weigh` | Sigmoid, softmax; best few, in groups, by a table of tokens; normalized over the picks or not. A hook may mask experts *before* they are ranked |
| `Expert` | Its matrices, biases and packing, and its formula |
| `Combine` | The order and the roundings |

**The `Expert` type goes everywhere an expert goes:** into the catalog, the check of its record, local runs, and the host that serves it to another. A pass gets it with the catalog, so a replaced expert can't turn back into the preset's when experts are split over hosts.

### Mixed experts

Experts of one layer may be stored in different ways: 8 bits for some, 2 for others, unquantized, or in a format of somebody's own.

| | Today | Then |
| ---- | ---- | ---- |
| **Layout** (bits, group size, type of the scales) | Per matrix, but every expert of a layer needs the same | Per expert. The catalog holds a layout for each, and a record's check uses its own |
| **Format** (MLX's, GGUF's, …) | One per model | A sum of formats, as a type: `OneOf<(Affine, Mine)>`. An expert says which it has |
| **Shape** (other widths, a pruned expert) | One per layer | Per expert, if it keeps the branch's input and output |
| **Slots of a store** | All as large as the largest record, so a 2-bit expert would take an 8-bit one's place | Classes of sizes, each with slots, or one region that is divided. Measured against each other. Taking the smallest slot that fits can strand a request, as a small expert may sit in the only large one: assign before pinning, or finish small ones in a wave of their own. A store of one's own can divide a region today ([blocks](../design/backends.md#what-every-backend-provides)); none of rheon's does |
| **Rules of a cache** | Count experts | Count bytes, and the time to read them |
| **Kernels** | Already a product per expert, but one shape, scratch size and arithmetic for a whole call | Grouped by what a launch can do: shapes, the layout of *each* matrix, arithmetic. Scratch is sized per group, and each output returns to its pick's place |
| **Order of adding up** | The route's | The same: it doesn't depend on layouts |
| **Room** | Any free slot fits | The next record must fit on the host that owns it. Enough free bytes in all isn't enough |

**Which expert has which layout** is data: a checkpoint's own, or a list that a converter writes. It is part of the model's identity.

**Several versions of one expert,** say 8 bits in memory and 2 on disk, are possible as well. A rule picks one: by its place in the route, by layer, or by what happens to be loaded. The last makes answers depend on timing, so such an engine isn't labelled *Repeatable*. A replay of it needs the recorded decisions.

A version is chosen **per pick, once:** two rows may want different versions of one expert in the same step. Routing keeps the expert's id. The version that was chosen goes with the pick: through the reader, the lease, a request to another host and its retry. Today's requests are grouped by id alone; a key would be the expert and its version, while routes, masks, ties and ownership keep the original id. A rule that depends on what is loaded gets a view of the store, which says what is ready and what is still being read.

## Presets and overrides

```rust
/// A model's choices.
pub trait Model<B: Backend> {
    type Layers;   // an enum of layer kinds
    type Shortcut;
    type Ends;
    // …
}

/// Ready-made, and a way to run it. `Bits` is checked when weights are loaded: every quantized matrix has them, or is listed.
pub struct Glm53Flash;
pub type Glm53Flash4Bit = Run<Glm53Flash, Affine<Bits<4>>, Bf16>;

/// Somebody else's: one choice inside one of its choices is another, the rest is the preset's.
type Mine = WithExpert<Glm53Flash, MyExpert>;

let engine = Engine::builder()
    .with_backend(metal::Backend::new()?)
    .with_model::<Glm53Flash4Bit>()
    .expert::<MyExpert>()                     // as `WithExpert`
    .hook(AfterMixer, Steering::new(/* … */))
    .adapter(Lora::load(&path)?)
    .load(&dir)?                              // everything is decided before weights are read
    .build()?;
```

- **One trait with a named type per slot,** because an alias with a dozen parameters can't be read. A wrapper replaces one slot and forwards the others, so a model with several kinds of layers keeps them.
- **One public type runs all of them,** `Composed<M>`. A model crate is a config, names of tensors and a preset.
- **Config.** Each choice reads its own part. If a config asks for something else than the type has, loading says so, with both named, and stops, unless the caller overrides the value.
- **Model identity** covers every choice, adapter (its contents, targets and order) and hook that can change answers. Saved states and caches of another are refused.
- **A program that doesn't know its model in advance** picks among the presets that were compiled in. That is a `match` on the config, in one place, or the later `rheon-dyn`.

## Settings

All settings are read in one way, with the `config` crate: a model's `config.json`, and rheon's own.

| Step | What happens |
| ---- | ---- |
| 1 | **Layers:** defaults, files (JSON, TOML), the environment, code. A later one wins |
| 2 | **Nothing is converted.** The result is taken as it is, as a `serde_json::Value`. `config` by itself would turn 2.7 experts into 3 |
| 3 | **Strictly into structs,** with `serde`. A wrong value is an error that names the setting (`serde_path_to_error`) |
| 4 | **What nobody read** is listed (`serde_ignored`). It isn't refused: a model's file has many settings that don't matter here |

| Rule | Why |
| ---- | ---- |
| A model's crate has only structs. Reading is the facade's, behind a feature | Anyone can bring settings from elsewhere, and a program without files needs no `config` |
| Layers for a model are given on purpose: `.config_layer(…)`. The environment is read only if the program asks for it, under a prefix of its own | A stray variable shouldn't change a model |
| Names in the environment are in lower case, so a setting with a capital letter can't be set there. It shows in the list of what nobody read | That is how `config` reads them |
| Changed settings are part of the model's identity | They make another model |
| A setting that is there twice in one file: the last one counts | As in Python, which wrote most of these files |
| No `untagged` enum around a whole document, as GLM-5's has today | It hides which setting was wrong, and what nobody read |

**Names and defaults of a model's settings** come from the authors' code, as there is no official schema that we found. `generate.py` writes theirs down, with the default values, and a test compares them with ours. Each is on one of three lists: read, refused, or doesn't matter here. So a new one is noticed when the version of their code changes.

## Kernels: composed, too

A GPU is fast when several steps happen in one kernel, with no waiting and no scratch memory in between. Composing only in Rust would lose that. So kernels are composed as well.

| | What a new choice is | What its author writes | Speed |
| ---- | ---- | ---- | ---- |
| **1** | A setting of an existing kernel: a window, other heads, another layer's cache | Nothing | As the kernel |
| **2** | A formula where the kernel already has what it needs: its inputs, its place among the lanes, a sum or a wait in between, a rounding | A few lines of the GPU's language, as a piece | One launch, as before. *Equal speed is to be measured* |
| **3** | Another loop, or other memory: a new scan, a new cache | A kernel, with the recording interface | What they make of it |
| **4** | Anything, for now | Nothing but the steps' order | More launches and scratch. Good enough to be right, and to compare with |

- **Where the line is:**

  | Choice | Row |
  | ---- | ---- |
  | Gemma's GELU in a gated expert | 2: the end of an existing kernel |
  | Llama's rotation | 2, if the template has both channels of a pair |
  | gpt-oss's sink | 2, if it enters the softmax's maximum and sum exactly once, also when keys are cut into tiles |
  | Gemma 3n's shared cache | 1 for the kernel. The plan binds another state |
  | DeepSeek-V4's compression, Mamba's scan | 3 |

- **How.** New formulas are put into the *text* of a template, with named holes. Choices that the text already has are *function constants*. Function tables aren't used: they call indirectly. rheon compiles its kernels from text on first use already.
- **A piece is trusted code,** as a kernel is. Types say nothing about its effects, so it declares what it reads, writes and waits for, and is compiled with the same rules for roundings and joined operations. Anyone can run one. It gets labels once it was compared with "by parts".
- **What is cached.** Today pipelines are kept in memory, per device. Then also on disk, in the GPU's own archive, and made anew if it doesn't fit. The key is what changes code: the text and its headers, options, entry point, constants, pipeline settings. Sizes and weights aren't in it. Reported: how many pipelines, and the start, cold and warm.
- **Measured** against a hand-written kernel of the *same* formula, for decoding and prompts apart.
- **The CPU** does the same with generic Rust, inlined.
- **A piece is part of the arithmetic profile,** as the order of operations can change with it.

```rust
/// A way to run part `P` on backend `B`. A type of its own, so that anyone can write one.
pub trait Runs<B: Backend, P: Part> { /* … */ }
```

| Way | What |
| ---- | ---- |
| `Own<P>` | The backend's kernels, with the choices' pieces in them |
| `By<ByParts, P>` | Built of small steps that every backend has |
| `By<MyKernels, P>` | Somebody's own |

- The way is named in the type, never picked silently.
- A kernel is `Self`, because Rust refuses `impl Fused<Part<Mine>> for Metal` in a third crate.
- **Somebody's own kernel on Metal needs a public way to record.** It names each buffer and whether it is read or written, as ours do. A kernel could still write where it said it reads, or past the end, so recording one is `unsafe` in the backend's crate: its author promises what it does. Ours stay behind safe calls, and core and the layers stay without `unsafe`. That interface is private today.

## Plans

1. **One open role,** `Part`. Its owner is resolved once, when the plan is made, and not by asking lowerers in turn. It declares operand kinds and types, the states it reads and writes, and where it may run.
2. **Reads beyond activations.** A step's inputs are tokens, positions and what the model adds (inputs for every layer). A role names which of them it reads as well, so a route may depend on a token.
3. **No fixed pair of sublayers.** A layer is a list of parts, one after another or side by side.

## Hooks

A hook sits at a *logical* point, before stages are fused or split over hosts, and those rewrites keep it.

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

- **Order** at one point is the order in which hooks were added.
- **No hook, no code,** and the same plan, launches and scratch as without hooks: that is a test.
- **A hook needs its value to exist,** also one that only watches: it may have to be written out, and kept longer. So a kernel can't go across it, unless the hook is itself a piece (row 2). Others still fuse. The engine lists what isn't fused, and why.
- **Several hosts:** a hook says whether it runs where the value is, or on each part of it.

**Trained adapters aren't hooks, and not a weight format.** The base weights stay in their format. An adapter belongs to a *logical product*, named by its matrix: which inputs and outputs, transposed or not, where its term is added and rounded. It is there as a composed form, and as a piece of the product's kernel. Experts' products take theirs when split over hosts, too.

## An interface for odd ideas

Someone with an idea nobody thought of must be able to build it on rheon *without forking it*. That is a requirement of the interface, as much as speed is.

| To change | Without a fork |
| ---- | ---- |
| Numbers and lists | Data: layouts per expert, masks, windows, thresholds, who owns what. Given as values, or as a function of layer, expert, tensor name or step |
| A part, or a part of a part | A type of one's own in its slot |
| How something is calculated | A piece, or a kernel of one's own, with the same recording interface as ours |
| Where weights come from and live | A reader, a format, a store, a tier, a policy of one's own |
| What is kept of the past | A state of one's own |
| A step's order and lanes | A pass over the plan, also one that replaces stages |
| What happens between steps | Drive the engine oneself: plan, stage, run one step or a range of layers, look at states and values, accept or take back, choose the token. A range of layers keeps its pending step and its leases until it ends or is cancelled |
| What stages hand to each other, and what the CPU runs | A model's own enum of extra values and commands, beside the built-in ones. Both are closed today |
| All of it | The crates below the builder are public, documented, and used by our own presets in the same way |

**Rules for our own code, so that this stays true:**

0. **Ready-made first.** [Every slot has the common choices](../design/ready-made.md), under names. One's own is the last of them, not the first. A name is an architecture. What differs between families is a behavior it asks for, and a family's own behaviors are in its crate.
1. **No private shortcuts.** A preset uses only what anyone can use. A crate outside the workspace replaces each slot in CI, so a slot that closes is noticed.
2. **Promises are labels, not locks.** Something that changes answers, depends on timing or has no tests *runs*. It loses the [labels](00-numbers-and-speed.md#promises) it can't keep (Right, Repeatable, Independent, …), and the engine can say which and why. `Exact` mode is the one that refuses, and it is asked for.
3. **Refused is only what can't be calculated:** shapes that don't fit, a missing kernel, memory that isn't there. A config's value that is merely unusual can be overridden: `.config(|c| …)` is the last word.
4. **Defaults, never limits.** Counts, sizes and widths come from data. A limit of ours is a type's or a device's, and says so.
5. **Data before types, where it can be.** New lists and numbers need no new build. A new function does.
6. **Unstable is better than closed.** What isn't settled is behind a feature named `unstable`, not private.

## What stays promised

- A preset's bytes don't change when GLM-5 becomes one: today's tests, with Replay, decide.
- Promises are made per composition. A new one has none until its tests pass. "By parts" on the CPU is the slow, simple version to compare with.
- What can't work (cutting a state that has to be replayed, an index without keys) doesn't compile where types show it, and is refused at load where only data does.

## What it costs

| Cost | What is done |
| ---- | ---- |
| Compile time, size of the program | Thin generic shells, shallow named compositions. Measured: two presets, before and after each step |
| Compiling kernels when loading | Kept on disk. Measured |
| Long types in messages | Named presets and slots, own messages for what is missing |
| Combinations nobody tests | Presets are tested. Each choice is tested alone against public code |
| Too general, too early | Two slices first, below. The full list of slots, and macros for wrappers, come when the slices show what repeats |

## Order

| | What | Shown by |
| ---- | ---- | ---- |
| 0 | [Roadmap step 1](../roadmap.md#order), the baseline, beside this | |
| 1 | **First slice, on the CPU, end to end.** *Built, but for two versions of one expert and the hooks.* GLM-5 as a preset, bytes unchanged, with its settings read in layers. A token table that picks, with weights from activations. An expert from another crate, local and on an emulated second host. Experts of two layouts and sizes in one layer, and two versions of one expert in one step, across the split. Two hooks that don't commute, and one at experts across the split | Public code (DeepSeek-V4's table), today's tests, a crate outside the workspace in CI |
| 2 | **Second slice: state.** A window, a cache shared by layers, shared key heads, rotation. A small Llama, which is [step 2b](../roadmap.md#order). *Built on the CPU. Left: Llama on Metal shown by a test; a real checkpoint and its speed against MLX; a mixer with a state of its own from a crate outside the workspace; made-up Qwen3, Mistral and Gemma 3n attention layers (norms of heads, full and sliding by the config, a cache read by later layers of its kind)* | Llama's and Gemma 3n's ways, against public code. Guesses taken back |
| 3 | **Composed kernels, on Metal:** one template, three pieces, against the hand-written kernel | Bytes and speed, when the GPU is free. *If pieces are slower, this plan changes* |
| 4 | **The rest of the slots,** as the slices showed: gpt-oss's and Nemotron-H's experts, Gemma's norms, parts side by side, a made-up Mamba layer; and, each with its model, the [indexes](../design/ready-made.md#reading-the-past) that aren't there: rows as candidates, blocks scored by the rows that can be seen, choices by group of heads, another layer's picks in GLM-5 (refused today) | Public code |
| 5 | **Adapters, and the recording interface** (adapters: [plan 35](35-backward.md), step 3) | Against the separate products, added where it was declared. An adapter merged into its weights, unquantized in `f32`, is only a check within limits, as merging rounds differently |

Roadmap step 2's builder isn't fixed before slice 1 is done.

## Tried out

Throwaway programs. Two of them, each of two crates, on the compiler alone:

| Works | Not tried |
| ---- | ---- |
| Presets, overrides, a foreign strategy and kernel, a readable error for a missing one | Real weights, plans, devices |
| A foreign kernel that borrows a layer's state for one call; a step that is taken back | Views of several sequences |
| A foreign expert that keeps its type when experts are split over emulated hosts, with the same results; wrong records are refused | A real pass, leases, packed weights |
| Hooks that run in the order they were added | Hooks in plans; composed kernels |
| Settings in layers (`config` 0.15.27), taken strictly: wrong values are refused and named, unread ones listed, a file and the environment change one | A whole model's file |

## Not decided

| Question | For now |
| ---- | ---- |
| How fine are the steps of "by parts"? | Found in slices 1 and 2 |
| Are `Either` and `Same`, nested, enough, or a sum of any number of mixers? | Nested, until a preset has four kinds |
| How are pieces written: the GPU's language, or a small language of ours that also makes the CPU's? | The GPU's, until two backends need the same piece |
