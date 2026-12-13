# The builder's steps

The builder is where an engine's parts are put together. Today it takes a backend, a model's folder and one struct of settings,
and everything else a routed engine is made of (its store of experts, what reads them, what it keeps, who runs which expert, the
form its weights are stored in) is fixed inside the builder or a family's wiring, and reachable only as numbers in that struct.
This plan makes each of those a step that takes a type, so that a new cache, reader or placement is a crate to add and a line at
the call, and a model's type says only what that model is. It builds no capability and changes no output byte.

## Decided

By the maintainer, on 2026-12-13:

- **The builder composes.** Each part of an engine that can be another implementation is a step of the builder that takes a type.
- **A model's type fixes what is absolute for that model** and can't be changed. It prescribes no quantization, no tensor format,
  no reader's or cache's settings, no tuning for a host.
- **A model is one type.** No model or family is two types because it has two forms.
- **A call names its model by type and gives its tensors in a step of their own,** so that nothing at the call is inferred and
  left as `_`.

## What is so today

At `8967880`, [plan 46](46-families-depend-up.md)'s step 2. The builder's state has four parts: a backend, a model with its folder
and settings, a role (alone, routing or serving over a link) and text. A serving rank takes no text and ends in `serve_experts()`,
not `build()`.

| Part | What the builder fixes | The trait it is one of | Others that exist |
| ---- | ---- | ---- | ---- |
| The store of experts | `OnDemand<B, Disks<X>, Faded>` (`builder/parts.rs`) | `ExpertStore<B>` | `Resident`, in tests and one of `bench`'s programs |
| What reads experts | `Disks<X>` | `Reader` | `SourceReader`, `MemoryReader`, `Hosted<R>` |
| What it keeps | `Faded` | `Keep` | `Recent`, `Popular<K>` |
| Guesses ahead | `Lookahead` over that store, or none | `Guesses` | Wrappers and observers; none other that guesses |
| Who runs which expert | A `Placement` filled by a closure. Over a link: from the catalog, what this rank's disks hold and one number, `placement.helper_share`. Alone: everything here. The other rank checks what it is given against its own disks, in the link's hello | None; tests fill other placements | |
| The stored form of weights | Pinned by each family's wiring: `Affine` for GLM-5 and Qwen4, `BlockFloat` for DeepSeek-V4.1, `Dense` for Llama and the made-up family | `QuantFormat` | The four families' model code is generic over it already |
| Where weights are read | A `Folder` the caller opens, and for experts `store.sources`, paths the store opens again. A source's kind (safetensors, a contiguous copy) is found when it is opened; the format reads a matrix's encoding from which tensors are there; a copy is checked against the catalog | `TensorSource` | |
| A model's form | `Family::Kind`, so Qwen4 is two types, `Qwen4` and `Qwen4Dense` | | |
| Settings | Each section is a type already (`engine`, `store`, `load`, `guesses`, `tables`, `link`, `placement`, `host`, `migrate`), but each family has its own root that holds them, and the builder reaches a section through an accessor on the family. `model` and `tables` are read by the family alone | | |
| A preset | A constant of the family's type: `Glm5` carries GLM-5.3-Flash's tuning for two hosts. It is what a caller who gives no settings gets. GLM-5's and routed Qwen4's don't build without a host's `store.gib` | | |
| A backend's settings | `HostSettings`, three fields, all Metal's; and `store.keep_freed_mib`, which Metal's and CUDA's preparation read | `Prepare` | |
| Ranks | Two, written in: owners 0 or 1, one connector, the serving rank is rank 1. `Placement` and the pass take more | | |

So the engine's crates compose, and the builder exposes one composition of them. The store's type is in the family's contract too:
`ExpertParts`, `LoadRouted::load` and each family's implementation name `Store<B, X>`, though the models are generic over their
store.

## The shape

Names are the maintainer's where they gave one, and for review otherwise.

```rust
Engine::for_model::<Glm53Flash>()
    .with_tensors(tensors)                   // where the weights are, and the form they are stored in
    .using_backend(backend)
    .with_expert_cache(cache)                // what holds experts: its reader and what it keeps
    .using_expert_placement(placement)       // who runs which expert
    .with_guesses(guesses)
    .routing(connect)                        // or .serving(connect); alone without either
    .with_text()
    .with_settings(settings)                 // the numbers
    .build()
```

`for_model`, `with_tensors` and `using_backend` are needed. A step that is left out takes today's implementation; what today's
settings must say (a routed model's store's size) must still be said. The steps for experts exist only for a model that
routes to them. A step that needs the backend or the model's loaders comes after them, as `routing` and `serving` do today; this
plan doesn't promise any order of steps.

| Step | Takes | What it must promise |
| ---- | ---- | ---- |
| `for_model::<M>()` | A model's type | `Model` |
| `with_tensors` | The model's tensors, opened by the caller; the folders its experts are read from; and what makes the stored form | Below |
| `using_backend` | A backend, with that backend's own settings | `Prepare` |
| `with_expert_cache` | What makes a store | Below |
| `using_expert_placement` | What assigns experts to ranks | Below |
| `with_guesses` | What makes a guesser over the store | Below |
| `routing`, `serving` | A link's connector | As today |
| `with_text`, `with_tokenizer` | | As today |

**A step takes what makes a part, not the part,** and `build()` makes the parts in the order each path has today:

| Path | Order, after settings |
| ---- | ---- |
| Dense | Text, backend, config and model, end ids, engine |
| Routed, alone | The folder prepared, text, backend, catalog and sources, placement and its checks, the store, experts that stay and are loaded first, guesses, model and engine |
| Routing | Backend, link, then the folder and text, agreement and the other rank's descriptions, catalog and sources, placement and checks, the store, staying and loading, guesses, model and engine, the placement told |
| Serving | The folder, backend, catalog and sources, queue, link, agreement and descriptions answered, the placement heard, checks, the store, staying and loading, guesses, the hello answered, serving |

A routing rank lets the other go on any failure after it is linked, as today. The store comes after the placement in each, which
it doesn't today: see below.

### What makes a store

`ExpertStore<B>` is enough to run a model, the pass, a serving rank's requests and a guesser. It isn't what the builder manages a
store by. What makes a store is generic over the backend and the experts, names its `Store: ExpertStore<B> + 'static`, and gives
with it the three things the builder does to a store today, kept out of core's trait:

- **What this rank has,** by expert: the placement and the checks of ownership ask it (`Disks::has` today, which `Reader` lacks).
- **Preparing what a rank owns:** its capacity, experts that stay, loading them first, and whether that worked.
- **Its record:** the recording and its saving, room, and counts by source, for the report.

It works in two phases. First the sources are opened, which is enough to say what a rank has. Then, once the placement is known,
the store is made for what the rank owns, so that a store that must be told its experts up front, as `Resident`, can be made at
all. A serving rank hears its placement inside the link's hello, and today its store exists before that: it will make its store
there, after the placement is heard and before the hello is answered.

`LoadRouted` becomes generic over the store, a family's experts being known before the store for them is chosen, and the store's
type is carried through the routed engine's types. A reader that borrows the caller's tensors can't be a store's in a thread: what
makes a store says what it owns.

### What makes the stored form

The type `Q` is known at the call; its value is finished in `build()`. `QuantFormat` describes matrices and their encodings, and
has no way to be made from a config or from what another rank says. What the tensors' step takes makes the format in three places
the loaders have today: when a folder is prepared, when two ranks agree, and when the catalog is completed.

- GLM-5 reads its format's values from `config.json`'s `quantization`, and the ranks agree on them.
- Qwen4's routing rank asks with a provisional format and catalogs with a final one: the other rank says whether experts this rank
  lacks are quantized, and `bits` and `group_size` are local settings the ranks must agree on. A group size that would be refused
  is fine when the other rank's experts are plain, and a test holds that. `Affine` is also the form of weights that aren't
  quantized, dense Qwen4's among them.
- DeepSeek-V4.1's block floats, its scaled table rows, its token map and its profile are four choices, one of them the form.

That a model is generic over `Q` doesn't say a backend runs every encoding of it: the bound that a backend reads the experts'
layout, and the check of each owned record's arithmetic, stay.

### What assigns experts

A trait whose first implementor is today's share. It is given the catalog, the ranks there are, and what this rank has; it knows
nothing of another rank's disks, which that rank checks in the hello. It gives an owner for every expert of the catalog: a
placement that leaves some out would skip their checks and their loading without a word. Today's closure can't name a rank that
isn't there, or give this rank an expert its disks lack; a strategy can, so the builder refuses both when the engine is built.

### What makes a guesser

It names its `G: Guesses + 'static`. Counts and accuracy are `Lookahead`'s own, so the report asks what made the guesser. Today's
is kept as it is: routers loaded when first needed, none when `guesses.ahead` is empty, none where experts stay.

### A model and its family

A family is an architecture: its config, its blocks, its loaders, generic over the backend, the stored form and the store. A model
is a type that names its family and says what a checkpoint of it can't be without: the tags its config carries, whether a config
fits, that it routes to experts or doesn't, and what text and arithmetic it has. Sizes, layers, end ids and a tokenizer's contents
stay the checkpoint's.

- **A model's type names a loading contract the code can tell apart, and claims no more.** Nothing in a GLM-5 config says
  "5.3-Flash": `Glm53Flash` would name the line rheon has run, and what it checks is GLM-5's tags. Qwen4's configs are of three
  kinds by tag, two of them with experts, which differ in defaults; the name `qwen4` that a caller may give stays one for all.
- **The form is the model's,** so it isn't a step: `for_model::<Glm53Flash>()` routes, and the steps for experts are there. What
  today is `Qwen4` and `Qwen4Dense` are models of one family.
- **`detect` and its visitor are over models,** with what they do today: a name given skips the tags and still parses and asks
  whether a config fits; a folder two models claim is reported before any is visited; a parser's error is kept only if none fits.
- **What a caller may choose about running a model** (GLM-5's rounding profile and whether its extra layer guesses, Qwen4's
  `guessing`) is the family's options, a typed value, not part of the model's type. They reach more than loading: the ranks agree
  on them, and Qwen4's migration writes the guessing layer's experts whether or not it is used.
- **Whether a model's experts may be read from a folder of their own** is the model's: routed Qwen4 takes one and dense Qwen4
  refuses it, so `OWN_EXPERTS` moves from the family to the model.
- **How a family's experts are routed and run** is fixed in each family's model code today (GLM-5's fused route, Qwen4's packed
  route and lists that stay on the device, DeepSeek-V4.1's on the host), and the made-up family takes it as a type parameter,
  `Lands` or `Stays`. It is a choice and not a model's identity, but it changes a loader's bounds, so it can't be a setting. In
  this plan it stays where it is, and the made-up family's routed models differ in it. Whether it becomes a step is weighed once
  the store is one.

### Settings

One schema stays at the program's edge: layers read once, in today's order, strictly, with what wasn't read listed, replaced names
refused by name, the report written and files counted, as now. What changes is who owns a section: the part that reads it, and no
family's root.

| Setting | Read by | Its owner |
| ---- | ---- | ---- |
| `store.keep_freed_mib` | A backend's preparation, before there is a store | The backend's settings |
| `host.*` | Metal's preparation | Metal's settings |
| `store.sources`, `store.record`, `host.gpu_times` | Their part, and the program's count of files read and written | Their part; the program asks it |
| `load.stay` and the store's size | What stays, what is loaded first, and whether there are guesses | What makes the store; what makes a guesser asks it |
| GLM-5's `profile` and `drafts`; Qwen4's `guessing` | Loading, arithmetic, agreement, migration | The family's options |
| Qwen4's `bits` and `group_size` | The format, agreement, migration | What makes the stored form |
| `tables.on_disk` | Opening tables, and the model's plan | The family's options |

A step chooses which implementation; its numbers are its section of the settings, which the builder hands to what the step gave.
A caller who wants other numbers changes the settings, with a layer of its own. So nothing is said in two places, and what wasn't
read keeps today's meaning: a name that no part knows.

A preset is a file in the family's crate: tuning for one model, on one class of host, reading one kind of copy. No type carries
one. What offers a model says which it layers first, as the program does for each model it lists. A caller who gives no settings
gets each part's own defaults and the family's options' defaults, and must still say what has none.

## Held against the families

| | Llama | GLM-5 | Qwen4 | DeepSeek-V4.1 |
| ---- | ---- | ---- | ---- | ---- |
| Models | One, dense | One, routed | Dense, and routed in two kinds of config | One, routed |
| Stored form today | `Dense`; it looks at a weight's name for its type and for tied weights | `Affine`, its values in `config.json` | `Affine`, quantized or not, for experts in a folder of their own, described by settings and by the other rank | `BlockFloat`, from `quantization_config` |
| What makes the form must | Nothing more | Read the config, and agree | Be provisional, then final | Be told apart from the tables' rows and the profile |
| Expert steps | None exist | All | All, for the routed models | All. It takes ids only today; [plan 37](37-deepseek-v41.md) gives it chat before it migrates, which the program's list can't say yet |
| Its options | None | Profile, the extra layer | `guessing`, tables | Tables; its profile is fixed in code |

## Order

Each step is a change that leaves every gate passing, every byte as it was and the program behaving the same.

| | What | Waits for |
| ---- | ---- | ---- |
| 1 | `Model`, apart from its family and holding the form; `detect` and the program's list over models; `for_model` and `with_tensors`, over today's folder and formats. Every caller moves once, here. `Qwen4Dense` as a type for a form goes | [Plan 46](46-families-depend-up.md)'s step 2 |
| 2 | Who owns each setting: a backend's preparation and its settings, the family's options, presets chosen by what offers a model. The program's schema, its order and its reports stay | 1 |
| 3 | What makes the stored form: loaders generic over `Q`, with agreement and migration | 2 |
| 4 | What makes a store: the loaders and the routed engine's types generic over it, a rank's preparation and the record through it, today's guesser over any store | 3 |
| 5 | What assigns experts, and what makes a guesser | 4 |
| 6 | The design documents ([composition](../design/composition.md), [ready-made parts](../design/ready-made.md), [crates](../design/crates.md), [cluster](../design/cluster.md)), [status](../status.md), the agent guide, the port-model and new-capability skills, with each step | |

With each step go what uses the builder: the program's `run`, `serve`, `migrate`, `verify` and reports; `bench`'s programs that
build a store or read settings, and GLM-5's `stored()`; the facade's and the families' tests, the compile checks on each backend,
and the compile-fail examples, where "no model" becomes "no tensors" and the text and role exclusions stay; the made-up family.
DeepSeek-V4.1's wiring changes by the lines each contract forces, until [plan 46](46-families-depend-up.md) moves it.

## To be settled in review

| Question | Proposed | The other way |
| ---- | ---- | ---- |
| Is a model's form a step (`.routed()`) or its type's | Its type's: it is absolute for a model, dense and routed have different loaders and bounds, and no state of the builder is then without a form | A step, for building from a family when no model's type fits a checkpoint |
| What a family's crate names as models | The loading contracts its code tells apart, named for the checkpoints rheon has run where that is one line | One type a family, and a step for the form |
| Where presets are | Files in the family's crate, chosen by what offers the model | With the program |
| A second implementor for each new slot, in this plan | Ones that exist, in tests: a store keeping by `Popular`, and one over another reader or `Resident`; a placement written out; no guesser, and one that only observes | Only the default, until an experiment brings another |
| What a caller who gives no settings gets | Each part's defaults, and no model's tuning: a test or a program that means a preset names it. Today that caller gets the family's preset | The family's preset stays the default, as a value the family gives and not a constant of a model's type |
| More than two ranks | Not here. What assigns experts is given the ranks there are; the builder still writes two in | |

## Not in this plan

- **New stores, readers, keep rules or placements.** This plan makes the place for them.
- **More than two ranks,** and the rest of [`Topology`](45-reduce.md#after-this-plan).
- **Anything that could change an answer.**
