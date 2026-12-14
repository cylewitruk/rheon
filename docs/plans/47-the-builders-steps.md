# The builder's steps

The builder is where an engine's parts are put together. Today it takes a backend, a model's folder and one struct of settings,
and everything else a routed engine is made of (its store of experts, what reads them, what it keeps, who runs which expert, the
form its weights are stored in) is fixed inside the builder or a family's wiring, and reachable only as numbers in that struct.
This plan makes each of those a step that takes a type, so that a new cache, reader or placement is a crate to add and a line at
the call, and a model's type says only what that model is. It builds no capability, but for a contract for groups of ranks that
nothing but its test uses yet, and changes no output byte.

## Decided

By the maintainer, on 2026-12-13 and 14:

- **The builder composes.** Each part of an engine that can be another implementation is a step of the builder that takes a
  type.
- **A model's type fixes what is absolute for that model** and can't be changed. It prescribes no quantization, no tensor
  format, no reader's or cache's settings, no tuning for a host.
- **A model is one type.** No model or family is two types because it has two forms.
- **A call names its model by type and gives its tensors in a step of their own,** so that nothing at the call is inferred and
  left as `_`.
- **Any model is read from any file layout, encoding and quantization** that rheon has, and not only from those its family was
  first run with.
- **Only a migration quantizes.** An engine opens what its files hold, and never converts weights to another quantization as it
  reads them.
- **A transport is a value given to the builder,** from the transport's own crate. A rank alone says nothing of ranks or links,
  and no step is named for a kind of transport.
- **A quantization is said by the call or by the folder.** What neither says is an error, not a default, and so is a folder that
  contradicts the call or itself.
- **An engine with nothing said about hosts or tuning runs alone, by each part's defaults.** A preset is named by who wants it.
- **The builder takes more than two ranks,** tested in one process, and there is a contract for ranks that work as a group,
  which ring and mesh are ways to connect, with a test over three ranks on the CPU.
- **A store may lay out its own memory:** an expert may be part of a block that the store divides, as an arena does, and needn't
  have a buffer of its own.

## What is so today

At `62a7d5b`, [plan 46](46-families-depend-up.md)'s step 2. The builder's state has four parts: a backend, a model with its folder
and settings, a role (alone, routing or serving over a link) and text. A serving rank takes no text and ends in `serve_experts()`,
not `build()`.

| Part | What the builder fixes | The trait it is one of | Others that exist |
| ---- | ---- | ---- | ---- |
| The store of experts | `OnDemand<B, Disks<X>, Faded>` (`builder/parts.rs`) | `ExpertStore<B>` | `Resident`, in tests and one of `bench`'s programs |
| What reads experts | `Disks<X>` | `Reader` | `SourceReader`, `MemoryReader`, `Hosted<R>` |
| What it keeps | `Faded` | `Keep` | `Recent`, `Popular<K>` |
| Guesses ahead | `Lookahead` over that store, or none | `Guesses` | Wrappers and observers; none other that guesses |
| Who runs which expert | A `Placement` filled by a closure. Over a link: from the catalog, what this rank's disks hold and one number, `placement.helper_share`. Alone: everything here. The other rank checks what it is given against its own disks, in the link's hello | None; tests fill other placements | |
| The stored form of weights | Pinned by each family's wiring: `Affine` for GLM-5 and Qwen4, `BlockFloat` for DeepSeek-V4.1, `Dense` for Llama and the made-up family | `QuantFormat` | The four families' model code is generic over it already, and so are the layers a backend has |
| A quantization's numbers | Read by the family: GLM-5 from `config.json`'s `quantization`, DeepSeek-V4.1 from its `quantization_config`. Routed Qwen4's, for experts in a folder of their own, are settings (`model.bits`, `model.group_size`); `qwen4-quantize` writes both into its files' metadata, which nothing reads | | |
| Tensors' names | Written in each family. Qwen4 reads MLX's names for experts in a folder of their own, and its authors' otherwise | `Stacks` | |
| Where weights are read | A `Folder` the caller opens, and for experts `store.sources`, paths the store opens again. A source's kind (safetensors, a contiguous copy) is found when it is opened; the format reads a matrix's encoding from which tensors are there; a copy is checked against the catalog | `TensorSource` | |
| A model's form | `Family::Kind`, so Qwen4 is two types, `Qwen4` and `Qwen4Dense` | | |
| Settings | Each section is a type already (`engine`, `store`, `load`, `guesses`, `tables`, `link`, `placement`, `host`, `migrate`), but each family has its own root that holds them, and the builder reaches a section through an accessor on the family. `model` and `tables` are read by the family alone | | |
| A preset | A constant of the family's type: `Glm5` carries GLM-5.3-Flash's tuning for two hosts. It is what a caller who gives no settings gets. GLM-5's and routed Qwen4's don't build without a host's `store.gib` | | |
| A backend's settings | `HostSettings`, three fields, all Metal's; and `store.keep_freed_mib`, which Metal's and CUDA's preparation read | `Prepare` | |
| Ranks | Two, written in: owners 0 or 1, one connector, the serving rank is rank 1. `Placement` and the pass take more | | |
| The link | What a closure makes of the backend and `LinkSettings`. Over RDMA it reads who connects to whom from JACCL's environment variables | `Requesting<B>` and `ServingLink<B>`, the builder's own over `rheon-transport`'s `Requests` and `Serves` | `inproc`'s two ends; the link over RDMA, whose implementations are in `rheon` (`builder/metal.rs`), behind `transport-apple-rdma`, for Metal's backend by name |

So the engine's crates compose, and the builder exposes one composition of them. The store's type is in the family's contract too:
`ExpertParts`, `LoadRouted::load` and each family's implementation name `Store<B, X>`, though the models are generic over their
store.

## The shape

Names are the maintainer's where they gave one, and for review otherwise.

```rust
Engine::for_model::<Glm53Flash>()
    .with_tensors(Tensors::open(&folder)?.stored_as::<Affine>())
    .using_backend(backend)
    .with_experts(|experts| {
        experts
            .cached_in(OnDemand::keeping(Faded))     // what holds them, with its reader and what it keeps
            .guessed_by(Lookahead)                   // or .without_guesses()
    })
    .routing_over(AppleRdma::direct(device, address), |ranks| ranks.placed_by(HelperShare))
    .with_text()
    .with_settings(settings)                         // the numbers
    .build()
```

A rank alone leaves `routing_over` out, a model without experts has no `with_experts`, and a serving rank ends otherwise:

```rust
Engine::for_model::<Llama3>()
    .with_tensors(Tensors::open(&folder)?.stored_as::<Dense>())
    .using_backend(backend)
    .with_tokenizer()                                // Llama has no chat format
    .build()

Engine::for_model::<Glm53Flash>()
    .with_tensors(Tensors::open(&folder)?.stored_as::<Affine>())
    .using_backend(backend)
    .serving_over(AppleRdma::direct(device, address))
    .with_settings(settings)
    .serve_experts()
```

`for_model`, `with_tensors` and `using_backend` are needed. A step that is left out takes today's implementation; what today's
settings must say (a routed model's store's size) must still be said. A step that needs the backend or the model's loaders comes
after them, as `routing` and `serving` do today; this plan doesn't promise any order of steps.

| Step | Takes | What it must promise |
| ---- | ---- | ---- |
| `for_model::<M>()` | A model's type | `Model` |
| `with_tensors` | The model's tensors, opened by the caller; the folders its experts are read from; and the type of the form they are stored in | Below |
| `using_backend` | A backend, with that backend's own settings | `Prepare` |
| `with_experts` | A closure over what can be chosen about experts on any rank: what makes the store, and what makes a guesser | Below |
| `routing_over` | What makes a link to the other rank, and a closure over what only the routing rank chooses: what assigns experts | Below |
| `serving_over` | What makes a link to the rank that routes | Below |
| `with_text`, `with_tokenizer` | | As today |

**Why closures.** `with_experts` is one method bounded by `M` having experts, so a model without them lacks one step, with one
message, and not three. The model's type flows into the closure, which a value made outside it would have to name again. The
closure takes the choices in their default state and gives them back in another, so their types are inferred from what it gives
back, and it holds no reference to the builder. Nothing in it can fail: each choice is what makes a part. Whether a backend can
run a choice is known once both are, so those bounds are `build()`'s and `serve_experts()`'s, with a message of their own, and
leave `routing` and `serving`, which ask for `LoadRouted<B>` today.

**Why the placement is `routing_over`'s.** Alone, a rank runs every expert; a serving rank hears its placement. A step for
experts would let both choose one that is then ignored.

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

### Memory that a store divides

A store decides what it loads, when, and what goes. Where an expert lies it can't: `Slot::new` allocates, and a `Lease` is a
slot's, so every expert has a buffer of its own. Nobody can pack records of unlike sizes into one block, or clear neighbours for
a larger one, rheon included. What is below would let them: kernels read each matrix at its place in the expert's buffer, and
every backend keeps count of the live handles of a memory (`Reach`), each from when it is made until its last use has ended.

```rust
let block = backend.block(bytes)?;                 // a capability of its own, `Blocks`
let part = B::take(&block, at..at + len)?;         // a buffer; refused while a live handle has any of those bytes
let slot = Slot::over(index, part)?;               // beside `Slot::new`, which allocates
```

- **A part is a buffer** as any other: filled, leased, read by work, its id never used before. Its bytes are taken until the
  last handle, writer, recorded command or work on the device that has them is gone, and then they are free, without a word from
  the store. Where things go, what is cleared and how gaps are dealt with is the store's.
- **It is safe to use,** from any crate, and needs no unsafe contract: `Reach` counts where handles end today, and comes to
  count their ranges, so that a backend itself refuses bytes that are in use. What is made of a part, as by `freeze` or
  `alloc_after`, is counted the same way. `Pins` stays as it is: it lends memory to another device, which may have the same
  bytes twice.
- **`take` says why it refuses:** `Pinned` for bytes in use, which callers try again, and another error for a range that can't
  be. A record of any length fits: its range is claimed to the next multiple of `RECORD_ALIGN`, where the next may start, and
  the buffer is as long as was asked.
- **`Slot::over` takes a buffer that nothing uses,** and refuses one that a writer or a command still has, so that a fill is the
  only way to write a slot, as now.
- **Loading one part waits for no work on another,** nor for the loading of another piece of the same. Metal and CUDA order uses
  by their bytes. The CPU doesn't: one lock holds a whole memory, and pinned memory is written by copying a part out and back,
  which would lose one of two pieces written at once. Its blocks order uses by range, by what the other two have.
- **Kept ready is the block's,** as Metal keeps whole buffers ready: each buffer holds its own wish, the block is ready while
  any has one, and a buffer's goes with it. So a store that keeps part of a block ready keeps all of it, and chooses its blocks'
  sizes by that.
- **A backend says how large a block may be,** so that a large store can have several. A block starts where a copy's blocks may
  (`COPY_BLOCK`), and a store that puts records there reads them straight from disk, as today's does.
- **What a store promises of its room** is said for experts of unlike sizes: after `kept(layer, need)`, any `need` experts of
  the layer can each be placed, each in one piece, as a caller tries once more for room and then fails.

**Measured before it is built on:** uses of one memory are a list that every launch compares with, and a layer's table holds a
use for each of its experts, so a block of many experts may need them sorted by range. A test times that with as many as a large
store has.

**Shown by** a store in the tests that is an arena: records of unlike sizes, first fit, neighbours cleared for a larger one;
alone and over ranks, on the CPU and on Metal, with the tokens of the builder's own store. And by each backend alone: two
threads filling one part while others are read; bytes refused while a writer, a lease, a frozen handle or work has them, and
given after; a part that was kept ready let go. Whether it is faster isn't claimed: what it saves depends on how much records'
sizes differ, and is measured on a real checkpoint first. No such store is added to rheon here.

### The form tensors are stored in

Three things about a folder that aren't the model's:

| | For example | Known from | At the call |
| ---- | ---- | ---- | ---- |
| **Layout:** how tensors lie in files | Safetensors, a contiguous copy | The folder, when it is opened, as today | Nothing |
| **Encoding:** the same values packed otherwise | Plain, paletted, escaped | Which tensors a matrix has, as today. A quantization has its own encodings: MLX's affine has all three, unquantized weights plain and escaped, block floats plain alone | Nothing |
| **Quantization:** other values | None, MLX's affine at some bits and group size, FP8 and FP4 in blocks | Its numbers from the files; its type from the caller | `stored_as::<Q>()` |

The compiler chooses kernels by `Q`, so a call in code always names it, and may give its numbers too. It tunes nothing: it says
what the files are.

**The files are the evidence,** those an engine would read: experts in a folder of their own stand in for the model folder's,
and what a family reads as tables, as DeepSeek-V4.1's scaled rows, isn't a matrix. With the rows and columns that the config
gives each matrix:

| A matrix has | It is | Its numbers |
| ---- | ---- | ---- |
| Packed words, scales and biases | `Affine` | Bits from the words of a row, the group size from its scales |
| Packed words, a palette and indices | `Affine` | Bits likewise. The indices are padded, so the group size is `config.json`'s or the files' metadata's |
| Values and scales of small floats, by their raw types | `BlockFloat` | The block's columns from the scales. FP8's block also has rows, which are in `quantization_config` alone, as is whether inputs are rounded |
| Plain floats, nothing beside them | Unquantized, which every form holds | |
| Escaped floats | Unquantized, which `Dense` and `Affine` hold | |

A folder whose matrices are all unquantized is `Dense`; one with any of another kind is that kind's. A number that neither the
tensors, the config, the metadata nor the call gives is an error, and one that two of them give differently is too.

- **The program finds `Q`** this way before it makes a builder, since the builder's types hold it, among the forms its list
  gives the model. A folder that doesn't tell, as one for experts that holds none, is an error that names the setting to give,
  and so is a form the program isn't built with for that model.
- **A contradiction is an error,** found before a weight is read: a call or a setting against the tensors, two matrices that a
  form can't both hold, or `config.json` against the tensors, where it describes a quantization that they aren't in. Step 3
  begins by holding the folders rheon runs against this rule, as a conversion may have kept a setting of what it converted. The
  conversion of GLM-5.3-Flash that rheon runs has one quantization in both its sections, 4 bits in groups of 64 for every
  quantized matrix; its tensors are to be held against it. Another public one, the MLX community's, rheon can't read yet: its
  experts are stacked under MLX's names, which this step's namings are for, and its config gives 175 modules 5 or 6 bits, which
  [plan 27](27-affine-widths.md) adds.
- **Qwen4's `bf16` becomes `Dense`,** where the program reads it as `Affine` with nothing quantized today. Its bytes must stay,
  which a test shows on each backend before the program changes.

**A format is made from its files by the format,** not by a family, so that a family doesn't know which formats there are.
`QuantFormat` describes matrices and their encodings, and has no way to be made today. It is made from `config.json` and the
files' metadata, which `Tensors` keeps beside the tensors, and is given each matrix's rows and columns, which a loader has
already. It is made in three places the loaders have today: when a folder is prepared, when two ranks agree, and when the
catalog is completed.

- **Another rank's experts** are told by the descriptions it sends. `Described` has names and shapes; it gains what those don't
  tell, raw tensors' types and the numbers of a matrix with a palette.
- **A migration writes the numbers** into a copy of experts alone, whose metadata is dropped today, so that a paletted copy can
  be read by itself.
- **GLM-5:** what `quantization` says must be what its tensors are, and the ranks agree on it.
- **Qwen4:** the routing rank asks with a provisional format and catalogs with a final one, as today, its numbers now from its
  own files or the other rank's descriptions. The settings `bits` and `group_size` go, and with them a refusal: two ranks of
  plain experts whose `model.bits` differ don't start today. Ranks of unlike experts are refused as today. A routing rank whose
  folder of experts holds none still takes how they are stored from the other rank, which a test holds and goes on holding
  without the setting; in the program it has to name its form.
- **DeepSeek-V4.1:** its block floats, its scaled table rows, its token map and its profile are four choices, one of them the
  form.

**Names are a checkpoint's too.** A conversion renames and stacks: MLX's Qwen4 experts are `switch_mlp.{gate,up,down}_proj`, the
authors' `experts.{gate_up,down}_proj`, and each has prefixes of its own for the text model. A family lists the namings it
reads. A naming is a prefix, how experts are stacked, and the family's own name for each tensor, so that the rest of the family
knows one set of names, a format's settings for one matrix among them. Which naming a folder has is found from its tensors, for
the experts' folder and the model's apart, as `Stacks` alone keeps the prefix it is given. Whether a matrix is there is asked of
the form, not for `{name}.weight`, which an escaped one doesn't have: Qwen4 and Llama look for their embedding so today.

**So is the type of its activations,** where the config doesn't say. Qwen4 takes it from its embedding's `.weight`, which an
escaped one lacks and an affine one has as packed words. The form says what a matrix's values are once read: an unquantized
one's own type, an escaped one's `bf16`, an affine one's as `Affine` reads it (its scales' type, but `f32` for `f16` scales).
What a catalog is given of the embedding is then all its tensors, where today it is the `.weight` alone.

**What a new pair of model and form claims.** That a model is generic over `Q` and a backend's layers are too says that a pair
should compile. The bound that a backend reads the experts' layout, and the check of each owned record's arithmetic, stay. A
pair is listed as running once a made-up folder of it has run to logits within the limits, and as running a real checkpoint once
one has. Two things to look at:

- **A form may carry arithmetic.** `BlockFloat` rounds a product's input where `quantization_config` says `dynamic`. Read as
  `Affine`, DeepSeek-V4.1 loses that rounding and keeps those its own code makes (cached rows, entries, index keys), so its
  answers differ by more than its weights' rounding. Right stays what [numbers](../design/numbers.md) says: the authors' code on
  the same weights, unpacked, here with its inputs' rounding left out, which its record says.
- **Every pair is code.** The program's list says which pairs it is built with, so that a backend's build doesn't grow by every
  model times every form. It also turns on the formats' features: a family that reads any form names none, where GLM-5's and
  Qwen4's crates turn on `quant-mlx` themselves today, as [plan 46](46-families-depend-up.md) left it.

### What makes a link

A transport's crate gives a value, and the builder makes the link from it once the backend is prepared, as today's closure does:
a link that lands replies needs the backend's memory. There is a trait for each end, what asks and what serves, generic over the
backend, each naming its link (`Requesting<B>`, `ServingLink<B>`) and its settings. `AppleRdma` is both; `inproc`'s two ends are
one each, and make themselves. A backend that a transport can't land on is refused by the bound, when compiled.

- **A transport makes one link, and the step says how many there are.** Expert parallelism asks each serving rank from the one
  that routes, so its layouts are numbers of links. `routing_over` takes one, or a list of one type, whose ranks are numbered in
  its order from 1.
- **How many links a transport can make is its own limit.** Apple's RDMA allows a process three queue pairs, as jaccl-rs says,
  and a link with its small channel takes two. So a rank reaches one other with both channels, or three with the large one
  alone, and a group's connections count too. The links in one process have no such limit. What to do about it belongs to the
  work on that transport.
- **Who connects to whom is in the value.** `AppleRdma::direct` takes the device that reaches the other host and the routing
  end's `host:port`, and the step says which end this is. That is all a pair needs: the routing end is JACCL's rank 0 and the
  other its rank 1, in that link alone, and each names its own device both ways, as it opens only its own. The small channel
  takes the next port, as today, so each link has two of its own. `AppleRdma::from_env` reads JACCL's environment variables, as
  the program goes on doing.
- **No step is named for RDMA.** What the engine asks of a link is whether replies can land where the device reads them, which
  `Lands` says, whatever carries them. A step for each kind of transport would repeat the roles and the placement, and two
  crates that each added a method of one name to the builder would clash where both are imported.
- **A transport depends on `rheon`, as a family does.** `AppleRdma` and the link's implementations move from `rheon` into
  `rheon-transport-jaccl`, over any backend that pins memory and combines replies where they landed, and `transport-apple-rdma`
  goes; the program then turns on `backend-metal` itself, which that feature did for it. `inproc`'s stay in `rheon`, which
  depends on `rheon-transport`. The backends' tests use GLM-5, whose tests use the link, so a cycle is left through
  dev-dependencies alone, which Cargo allows. The move waits for the work on the transport over RDMA, which
  [plan 45](45-reduce.md#not-in-this-plan) leaves alone until it lands; until then `AppleRdma` is where the link's
  implementations are.

### More than two ranks

The pass, the placement and the cluster's tests take any number of ranks; the builder writes two in. With a list of links:

- **Every serving rank says what its disks hold,** all of it. Today's hello asks one rank, for the experts the routing rank
  lacks, and the answer comes from its catalog, which isn't what its disks have. What is described and what is held are then two
  answers.
- **A serving rank may hold some experts only.** It makes a whole catalog before it connects today; it may leave out what it
  lacks, and the routing rank merges what all describe and checks that nothing is missing after. Experts keep their own numbers
  in a catalog with gaps, where their place in a list is their number today, and whether an optional layer is there is decided
  once all are merged, not by its first expert here. An expert that several describe must have the same quantization, while its
  encoding may differ, as a paletted copy and a plain one do.
- **What assigns experts is told which ranks hold which experts,** its own among them. Today's share, over several serving
  ranks, spreads what the routing rank gives away over those that hold it. With one serving rank it gives the placement of
  today.
- **A serving rank hears its number** with its placement, where it is rank 1 by the builder's word today.
- **A failure lets every rank go,** by `give_up` over every link made so far: while connecting, agreeing, placing or loading.
- **One limit stays in the pass:** of a layer's replies, one rank's lands where the device reads it, and the others' are copied.

Tested with three and four ranks in one process on the CPU, of uneven budgets, against one rank's tokens.

### What makes a group

Links are for ranks that ask and ranks that answer. Splitting a product itself over ranks, tensor parallelism, needs every rank
to take part in the same operation, and that is what a ring or a mesh connects. It is another contract, beside `Requests` and
`Serves` in `rheon-transport`: a rank of a group, which knows its number and how many there are.

- **It gathers.** Each rank gives its bytes and every rank's length, which may differ, and gets all of them in the ranks' order.
- **A sum is made of that:** every rank gathers the parts, adds them in `f32` in the ranks' order and rounds once, so it is the
  same each time and on every rank. A transport's own reduction can take its place only where it gives those bytes: jaccl-rs's
  adds in the order of the ring, or as parts arrive.
- **As links do,** it takes a message and gives a ticket to wait for by a deadline, so that a step's plan can go on meanwhile.
  Each gather has a tag that every rank gives alike, so that two under way at once can't be mixed up, in whatever order ranks
  submit them. The bytes given are copied before it returns, and those gathered are written where the waiter says. Memory that a
  device reads is added later as `Lands` adds it to `Requests`.
- **It fails as one:** when a rank fails or runs out of time, every ticket not yet waited for fails on every rank, and the group
  is done. A rank that leaves fails only the gathers that lack a part, so that one that is finished first doesn't take the
  others' last answer with it.
- **How ranks are connected is the transport's** and not the contract's, so `AppleRdma::ring` and `AppleRdma::mesh` would each
  be a group; they wait for the work on that transport.

**Built here:** the contract, and a group in one process beside `inproc`'s link. **Its test** splits one product over three
ranks on the CPU, of uneven shares, both ways. By the matrix's rows, each rank makes some values of every output row, all gather
them and put them in place: the same bytes as one rank's. By its columns, each makes a partial sum of every value, kept in
`f32`, and the ranks sum: within a limit that its step sets first, judged as [numbers](../design/numbers.md) judges a product's
error, and the same each time, but its bytes may differ from one rank's. So a pass that splits by rows can keep [composition
invariance](../design/composition.md), and one that splits by columns can't promise it.

**Not built here:** a step of the builder for a group, as no pass would use it, and tensor parallelism. Where that could pay is
weighed first: a decoded row's request and reply take 14.5 µs between two Apple hosts without copies
([plan 3](03-expert-parallel.md#a-lean-exchange)), while reading one of GLM-5.3-Flash's experts in 4 bits, about 14 MB, should take
some 30 µs (an estimate, from an Apple M4 Max's memory bandwidth), of which a second host could save half. So large dense
products are the first candidates, and for experts that several ranks hold, [copies](11-more-hosts.md#2-copies-17-18).

### What assigns experts

A trait whose first implementor is today's share, chosen in `routing_over`'s closure. It is given the catalog and, for each rank
there is, which experts its disks hold. It gives an owner for every expert of the catalog: a placement that leaves some out
would skip their checks and their loading without a word. Today's closure can't name a rank that isn't there, or give this rank
an expert its disks lack; a strategy can, so the builder refuses both when the engine is built, and a serving rank goes on
checking what it is given.

### What makes a guesser

It names its `G: Guesses + 'static`. Counts and accuracy are `Lookahead`'s own, so the report asks what made the guesser. Today's
is kept as it is: routers loaded when first needed, none when `guesses.ahead` is empty, none where experts stay.

### A model and its family

A family is an architecture: its config, its blocks, its loaders, generic over the backend, the stored form and the store. A model
is a type that names its family and says what a checkpoint of it can't be without: the tags its config carries, whether a config
fits, that it routes to experts or doesn't, and what text and arithmetic it has. Sizes, layers, end ids and a tokenizer's contents
stay the checkpoint's.

- **A model's type names a loading contract the code can tell apart.** GLM-5's is told by its tags. Qwen4's configs are of three
  kinds by tag, two of them with experts, which differ in defaults; the name `qwen4` that a caller may give stays one for all.
- **Whether it has experts is the model's,** so it isn't a step: `for_model::<Glm53Flash>()` routes, and `with_experts` is
  there. No caller can choose otherwise, so `.routed()` and `.dense()` would only repeat the model's name. What today is `Qwen4`
  and `Qwen4Dense` are models of one family, named as the authors' settings name them: `Qwen4Moe` (`qwen4_moe`, `qwen4_exp`) and
  `Qwen4` (`qwen4`).
- **A release's type is a model's with its sizes.** `Qwen4_35B_A3B` names `Qwen4Moe` and what a config of that release says
  (layers, widths, experts and picks), and a folder that says otherwise is refused when the engine is built. `Glm53Flash` does
  the same of GLM-5's. `Qwen4Moe` opens any size, and is what the program lists, as it opens sizes nobody named. Two releases of
  the same settings can't be told apart, as DeepSeek-V4.1-Flash and its 1017.
- **`detect` and its visitor are over models,** with what they do today: a name given skips the tags and still parses and asks
  whether a config fits; a folder two models claim is reported before any is visited; a parser's error is kept only if none
  fits.
- **What a caller may choose about running a model** (GLM-5's rounding profile and whether its extra layer guesses, Qwen4's
  `guessing`) is the family's options, a typed value, not part of the model's type. They reach more than loading: the ranks
  agree on them, and Qwen4's migration writes the guessing layer's experts whether or not it is used.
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
| Qwen4's `bits` and `group_size` | The format, agreement, migration | None: the files say |
| `tables.on_disk` | Opening tables, and the model's plan | The family's options |
| `link.*` | Making a link: frames of JACCL's slots | The transport's settings. The program reads settings before it knows a rank's role, so its schema has the section of the transport its backend is offered with; a rank alone uses none of it, as today. With no transport to offer, the section stays known, so that one preset serves every backend |
| `placement.helper_share` | The placement | What assigns experts; the same |

A step chooses which implementation; its numbers are its section of the settings, which the builder hands to what the step gave.
A caller who wants other numbers changes the settings, with a layer of its own. So nothing is said in two places, and what wasn't
read keeps today's meaning: a name that no part knows.

A preset is a file in the family's crate: tuning for one model, on one class of host, reading one kind of copy. No type carries
one. What offers a model says which it layers first, as the program does for each model it lists. A caller who gives no settings
gets each part's own defaults and the family's options' defaults, alone, and must still say what has none.

## Held against the families

| | Llama | GLM-5 | Qwen4 | DeepSeek-V4.1 |
| ---- | ---- | ---- | ---- | ---- |
| Models | One, dense | One, routed | Dense, and routed in two kinds of config | One, routed |
| Form today, of those it should read | `Dense`; it looks at a weight's name for its type and for tied weights | `Affine`, its values in `config.json` | `Affine`, quantized or not, for experts in a folder of their own, described by settings and by the other rank | `BlockFloat`, from `quantization_config` |
| What makes the form must | Nothing more | Agree with the config | Be provisional, then final, from either rank's tensors | Be told apart from the tables' rows and the profile |
| The first other form to try | `Affine`: nothing but products and the embedding | `Dense`, made up. Its authors' FP8 isn't a form rheon reads yet: blocks of 128 × 128 without a `scale_fmt`, which `BlockFloat` refuses, and Metal takes blocks of 32 alone | `Dense`, for `bf16` without `Affine` around it | `Affine`, without the inputs' rounding |
| `with_experts` | Not there | There | There, for the routed models | There. It takes ids only today; [plan 37](37-deepseek-v41.md) gives it chat before it migrates, which the program's list can't say yet |
| Its options | None | Profile, the extra layer | `guessing`, tables | Tables; its profile is fixed in code |

## Order

Each step is a change that leaves every gate passing, every byte as it was and the program behaving the same, but for what is
decided above: a folder that contradicts itself is refused, `model.bits` and `model.group_size` are gone, the program asks for a
form where an experts' folder holds none, and a caller in code who gives no settings no longer gets a preset.

| | What | Waits for |
| ---- | ---- | ---- |
| 1 | `Model`, apart from its family and saying whether it has experts; `detect` and the program's list over models; `for_model` and `with_tensors`, over today's folder and formats. Every caller moves to `for_model` here; step 3 adds `stored_as` to them, and step 5 changes those over a link. `Qwen4Dense` as a type for a form goes | [Plan 46](46-families-depend-up.md)'s step 2 |
| 2 | Who owns each setting: a backend's preparation and its settings, the family's options, presets chosen by what offers a model. The program's schema, its order and its reports stay | 1 |
| 3 | The form tensors are stored in: `stored_as`, loaders generic over `Q`, a format made from its files and held against them, raw types in the hello; namings found from the tensors; the program finding its form, and the formats' features with its list. Each family's first other form, over a made-up folder on the CPU | 2 |
| 4 | `with_experts` and what makes a store: the loaders and the routed engine's types generic over it, a rank's preparation and the record through it, today's guesser over any store. `ranks::serving` makes its store in the hello, beside its guesser, where it borrows one that is there today | 3 |
| 5 | What makes a guesser, `routing_over` and `serving_over` with what makes a link, and what assigns experts | 4 |
| 6 | More than two ranks through the builder, and the contract for a group with its test. The two are independent | 5 |
| 7 | Memory that a store divides: handles counted by range, `Blocks` on each backend, `Slot::over` | 4 |
| 8 | The link over RDMA into its own crate, and `transport-apple-rdma` gone | 5, and the work on that transport |
| 9 | The design documents ([composition](../design/composition.md), [ready-made parts](../design/ready-made.md), [crates](../design/crates.md), [cluster](../design/cluster.md)), [status](../status.md), the agent guide, the port-model and new-capability skills, with each step | |

With each step go what uses the builder: the program's `run`, `serve`, `migrate`, `verify` and reports; `bench`'s programs that
build a store or read settings, and GLM-5's `stored()`; the facade's and the families' tests, the compile checks on each backend,
and the compile-fail examples, where "no model" becomes "no tensors" and the text and role exclusions stay; the made-up family.
DeepSeek-V4.1's wiring changes by the lines each contract forces, until [plan 46](46-families-depend-up.md) moves it.

## To be settled in review

| Question | Proposed | The other way |
| ---- | ---- | ---- |
| Is having experts a step (`.routed(…)`) or the type's | Its type's, with `with_experts` there only if it has them: it is absolute for a model, dense and routed have different loaders and bounds, and `routed` reads like `routing`, which is about ranks | `.routed(\|experts\| …)`, which a dense model answers with a `.dense()` that says nothing |
| What a release's type promises | That the config says that release's sizes | Nothing more than its model's contract: an alias |
| Where presets are | Files in the family's crate, chosen by what offers the model | With the program |
| A second implementor for each new slot, in this plan | Ones that exist, in tests: a store keeping by `Popular`, and one over another reader or `Resident`; a placement written out; no guesser, and one that only observes | Only the default, until an experiment brings another |

## Not in this plan

- **New stores, readers, keep rules, placements or quantizations,** GLM-5.3-Flash's published FP8 among them. This plan makes
  the place for them.
- **Quantizing in `rheon migrate`.** Decided above, and a capability of its own: today a migration keeps a matrix's values and
  changes its layout and encoding, and only `qwen4-quantize` quantizes, Qwen4's experts alone. It comes after step 3, which lets
  every family read what it would write, and it takes that program's place.
- **Tensor parallelism,** and more than two hosts over RDMA.
- **The rest of [`Topology`](45-reduce.md#after-this-plan).**
- **Anything that could change the answer of a model in a form it runs in today.**
