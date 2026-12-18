# Models composed in code

[Plan 15](15-composable-models.md) set the goal: a model is a list of choices, and a model's crate is a config, names of tensors and a
preset. The choices are there, and a dense model of pieces with descriptions is made from its description alone, written in code without
a family's crate, a `config.json` or a folder, and Llama is its spec. The other families still load their weights by hand, so for them a
list of choices says what a model is and can't make one. This plan makes one description of each enough to lay it out, load it and run it.

## Asked for

By the maintainer, on 2026-12-14:

- An engine set up in code alone: no ready-made model's type, and no `config.json`.
- A model composed of its attention, feed-forward and residuals. Whether as type parameters, associated types or types that wrap each
  other was left open.

## What is so today

`rheon_decoder::Model` is a trait with an associated type for each slot: the format of weights, what reads the past (`Mixer`), what else a
layer does (`Feed`), how parts join the stream (`Shortcut`), the ends, parts that read tokens, and how a layer that guesses joins. Routed
experts are the decoder's own parameter (`ExpertPart`). `layout(config)` says which part does what, in order. Inside a slot, types wrap
each other: `Attention<K, A, C, N, R>` of keys, a reading, a combine, norms and a rotation; `Scaled<Gated>`; `Either<A, C>` where layers
differ.

| Family | Built of these | Its loader |
| ---- | ---- | ---- |
| Llama | Yes | None: it is its spec |
| Qwen3.5 | Yes: two kinds of mixers, routed experts | None: it is its spec, built of its catalog and store, or by the builder, whose loading contract it has of its spec |
| Qwen4 | Yes: streams, n-grams, a layer that guesses; dense or routed | Repeats the layout's order, loading its mixers, streams and feeds by their descriptions, and Qwen3.5's routers, rounded. Tables in shards or on disk, an optional layer with a state of pairs |
| DeepSeek-V4.1 | Yes: a mixer of its own, states and values that layers share | Shares the numbering of states and values with its layout. Outputs in slices, a token map, scaled rows on disk |
| GLM-5 | Yes: two kinds of mixers, routed experts, a layer that guesses with a residual of its own | Repeats the layout's order, by layer kind; the layer that guesses may come from a checkpoint of its own |

A model of the pieces that have descriptions (two kinds of mixers, attention with gated keys, gated delta, a feed scaled by a gate, routed
experts among them), or of pieces of one's own, is written in code and built alone or over ranks today
([composition](../design/composition.md#models-composed-in-code)). What still keeps others from it:

- **Pieces without descriptions:** two kinds of mixers that share a state (`Same`), n-grams, a layer that guesses. Families
  load them by hand.
- **A family's config is given by a file alone:** the builder reads `Family::Config` from `config.json`.

## Held against unlike models

Four models that share least with the families were held against this plan on paper, and in made-up miniatures on the CPU: Ouro-1.4B
(24 layers run 4 times on one set of weights), Mamba-2 (mixers alone, a residual kept in `f32`), Nemotron 3 Super (experts narrower than
the trunk, between a projection down and one up) and Gemma 4 E2B (layers that read another layer's keys, a per-layer input from a table).
Each miniature is a branch with its write-up: [`test/exp-ouro-looped`](https://github.com/cylewitruk/rheon/tree/test/exp-ouro-looped),
[`test/exp-mamba-recurrent-only`](https://github.com/cylewitruk/rheon/tree/test/exp-mamba-recurrent-only),
[`test/exp-latent-moe`](https://github.com/cylewitruk/rheon/tree/test/exp-latent-moe),
[`test/exp-gemma-per-layer`](https://github.com/cylewitruk/rheon/tree/test/exp-gemma-per-layer). What they found is where two of these
were taken to be one:

| Kept apart | Where they are one today | Shown by |
| ---- | ---- | ---- |
| What runs, and the file | Families other than Llama load weights by names a part's place gives | Ouro, tied ends, models without a checkpoint |
| What a part reads, and what persists | Passed values are mixers' alone, and carry no gradient | Gemma: a per-layer input made of a token's table and a learned projection, read by later parts. Its miniature passed one between two mixers; a token part can't write one, nor a feed read one |
| What routes, and what experts read | The router and the experts read one row; the guesser is shown the experts' input as what the router saw | Latent experts: the decoder refuses them, and over ranks the guesser guesses nothing while every output stays right |
| The stream, and the rows a part reads | One type for both | Mamba-2's `f32` residual |
| How a part leaves the stream | Every ready-made residual kind adds | Ouro's norm between passes replaces the stream; its miniature did it through a residual kind of its own and an empty mix |

Not found missing: proportional rotation (the full `Rotary` with a table zeroed past the rotated share gives the reference's numbers, at 4×
the rotation's work), a model with no feed (an empty one, `NoFeed`), and expert-parallel passes over narrower experts (unchanged,
equal over 1, 2 and 3 ranks).

## Which way to compose

| Way | Good at | Not at |
| ---- | ---- | ---- |
| Type parameters, `Composed<Attention, Gated>` | A short line at the call, with defaults for the rest | A dozen of them can't be read, and their order matters |
| Associated types, as `Model` has | Each choice has a name | A type has to be declared, and a new slot changes every one |
| Types that wrap each other | Parts of a part | A whole model: its layers differ, and each would be in the type |

**All three, each where it is good.** A trait of named choices stays the contract. A ready-made type with parameters implements it, so that
a simple model needs no declaration. Wrapping stays inside a slot. **Which layer does what is data,** as a plan is a list that passes
rewrite, and as configs have it.

## The shape

```rust
/// What it is made of. The slots not named are the plain ones.
type Mine = Composed<Attention, Gated>;

let spec = Spec::<Mine>::new(hidden)
    .rows(DType::BF16)
    .ends(TableSpec {
        vocab,
        logits: None,
        embedding: Name::under("embed_tokens"),
        head: Name::under("embed_tokens"),
        tied: true,
    })
    .joins(PlainSpec { eps: 1e-6, rounding: NormRounding::Twice })
    // Each piece named in a layer declares weights of its own, a residual's norm among them.
    .layers(24, |layer| {
        layer.mixer(attention.clone(), "self_attn").after("input_layernorm");
        layer.feed(feed.clone(), "mlp").after("post_attention_layernorm");
    })
    .last("norm")
    .within("model");

let mut ready = Engine::composed(spec)
    .with_tensors(Tensors::of(&source).stored_as::<Dense>())
    .using_backend(backend)
    .build()?;
```

Sharing is said, and only sharing. A model that runs its layers' weights again, as Ouro does in four passes, declares them once and
runs the declarations in each pass:

```rust
let mut spec = Spec::<Mine>::new(hidden).rows(DType::BF16).ends(ends).joins(joins);
// Declarations: each owns its pieces' weights and its residuals', named here.
let layers = spec.declare_layers(24, |layer| {
    layer.mixer(attention.clone(), "self_attn").after("input_layernorm");
    layer.feed(feed.clone(), "mlp").after("post_attention_layernorm");
});
let between = spec.declare(RmsNormSpec { eps }, "norm");
// After each of the first three passes the shared norm replaces the stream; after the fourth it is the final norm. Four in all.
let spec = spec
    .passes(4, |pass, last| {
        let pass = pass.run(&layers);
        if last { pass } else { pass.replace_with(between) }
    })
    .last(between);
```

How a part that replaces the stream is said waits for the spike on leaving the stream, below; Ouro's miniature does it through a
residual kind of its own. `passes` is shorthand only: it expands to the same flat list of parts that referencing declarations by hand
gives, so a shared middle with layers of their own at either end, two sets of weights in turn, or weights shared by otherwise unlike
layers need nothing more of the decoder.

Names of methods are for review. What isn't is how the types meet:

1. **Choices know no format and no backend.** `Composed<…>`, and any type that implements the trait of choices, names pieces
   alone: the slots there are, and one for routed experts, none by default, which says before anything is loaded whether the
   model is dense. With the format that `stored_as` gives it makes a `rheon_decoder::Model`, whose `Quant` it is. Families'
   types, generic over `Q` by hand today, become such choices when they move.
2. **A piece has a description of its own,** by a trait without `B` or `Q`: a type with sizes, the names of its tensors under
   its own, whether its products have biases, and what its running settings lack (attention's: the rotation's frequencies). It
   is plain data, so a spec can hold it. A piece of pieces has theirs: `Or` of two for `Either`, a feed's and a gate's for
   `Scaled`.
3. **A piece makes itself of its description,** by a second trait, over `B` and `Q`, that asks for the first and for the running
   one (`Mixer<B, Q>`). Each slot has its own, as they make unlike things: a mixer its states' settings (one, or several in an
   order), its running settings and weights; attention's reading a state of its keys' (an index adds its pooled rows); a
   residual the weights of each part and those of the end. They are handed the loader, the model's row type once it is known,
   and what layers share, such as a rotation's table. The pieces' running traits don't change, and a piece without a description
   runs as today. A description implements its loading itself, for the running piece it makes, as `LoadMixer<B, Q, M>` with
   `M: Mixer<B, Q> + Describe<Description = Self>`, with no factory or builder types beside it; a new trait is one only for a
   capability that is wanted alone.
4. **A spec is a list of one enum** over descriptions: a mixer, a feed, experts with a feed beside them or not, tokens. `Work`
   can't be it, as its experts are a number alone. Layers may have any number of parts of any kind the choices have.
5. **Every learned weight has a declaration, apart from where it runs:** a mixer's and a feed's, and a residual's, the ends', a
   router's, a shared expert's. Naming a piece in a layer declares it, so an ordinary model writes no handle; a declaration that
   runs more than once is made apart and referenced by cheap, copyable handles. A declaration may own several pieces' weights, as
   a layer's does its parts' and their residuals'. Its tensors' names are given where it is declared, and a layer it is declared in
   gives their prefix; one referenced from several places loads once, under those names. The loader resolves each declaration to
   tensors (a name is a detail of the file) or to made weights, and the parts that run one hold its loaded weights by `Arc`, which
   cost no time against weights of their own on Llama's made-up model ([measured](../benchmarks/decoder/shared-weights.md)). What is shared is a declaration's weights whole; sharing one
   product of a piece and not its others, as tied ends do, stays the piece's own. Terms on a declaration's weights, and how they
   train, are [training's](../design/training.md#terms).
6. **What a part reads and writes is every part's description's,** not a mixer's: states, values read and values written, empty by
   default. What a value is (rows that carry a gradient, picks, indices) is said apart from who reads it. The running traits don't
   change for it: a feed that reads passed values, a token part that writes one, and their backward come with the first model that
   needs them, and until then a description that asks for one is refused when the model is built.
7. **A spec is resolved once,** when the model is built, into a form of its own that stays inside the engine: declarations and their
   uses as typed indices, settings with their defaults filled in, which part writes each state and which read it, and what each value
   depends on. It knows no backend. Resolving fails on a reference to another spec, a declaration missing or made twice, a shared
   weight used at two shapes, a state read in the step (`ReadsStep`) or a value read before it is written, and parts that can't
   run together. What earlier steps kept may be read before this step writes (`ReadsKept`), as tables the host gathers do.
8. **A model's running config is apart from the one that is read.** A composed model's is its resolved spec, which holds its layout
   and its draft's, made once: `Architecture::plan` is handed the config, so each step's plan borrows them there, copying neither
   (a test counts the plan's allocations). How this engine runs the model, as whether the host gathers token tables, isn't the
   spec's: it is held beside the resolved spec in the running config, which no user writes; Qwen4's loader writes it into its
   config today. A family's `Model::layout` and `draft` stay as they are, so no family moves for it. Only what is read of a file is
   `DeserializeOwned`; a dense model runs with its own config, as [composition](../design/composition.md#builder) has it, and a routed
   one stops asking for its parsed `Config` with the first routed spec. A config given in code that
   contradicts the tensors (a shape, how weights are quantized) is refused, as one read from a file is; changing a setting the
   pieces support, how the model is run or the whole architecture over tensors that fit it is an override, said explicitly
   (`override_config`), and `with_config` stays strict. Both refuse shapes and quantization that the tensors don't have. A piece's description names its tensors by the most common names
   (`q_proj`, `gate_proj`) unless told others, and a model with more choices than `Composed` has parameters is a type that
   implements the trait of choices.

**Where the traits are:** in `rheon-decoder`, which depends on the pieces of `rheon-mixers` and `rheon-layers` and implements
them for each by name, not for every type of a kind, which would meet one of a piece's own. A family's own piece, or a user's,
implements them in its crate. Who wants another way to load a piece that isn't theirs wraps it in a type.

**One description, several uses.** The layout, the loading and the experts' names come of one walk each over the same list. A spec holds
no buffer, no opened table and no store: what a piece needs beside tensors, as what opens tables on disk, is handed to the loading. It
doesn't list matrices a second time: a folder is held against its format by its tensors, as now. Terms for training keep their slots and
numbers, which are the running pieces' (`parts.N`), or a declaration's (`declared.D`) where several parts run it.

**States.** A part that reads the past writes a state of its own unless it says otherwise: one that reads another part's names it, and so
for values passed on. `Decoder` checks these as today. A state is a part's that runs, not a parameter's: two passes over one set of
weights write two.

**Entering and leaving the stream.** A part says how it enters the stream and how it leaves it, which today is the residual kind's alone;
every ready-made kind adds. Whether that is a residual that holds its entry, exit and the mix between them together (`Part<Body, Residual>`, with a
residual that replaces as one kind), or an entry and an exit chosen apart, is settled by a spike, apart from the steps, against `Plain`,
hyper-connections and Qwen4's gated streams; the way that leaves fewer special cases across the families wins. It is done when it
shows how a part that leaves by replacing says so both through the fused step, which names the next part (`ResidualStep`), and through
an exit alone, which names the part it leaves (`ResidualExit`), with mixes carried on as today. Replacing is built with the first model that needs
it; Ouro's norm between passes is then a part like any other.

**The stream's type** is a setting of the residual's description, the rows' type by default.

**What is stored oddly** is in a piece's description where several families have it, and in a family's own piece where one does: rows of
two products in one matrix, a norm kept less one, tables in shards.

### Routed experts

The choice of experts, their numbers in the store and guessing in the order a step runs them are
[composition](../design/composition.md#models-composed-in-code)'s. Experts run in several passes are refused: when a looped model of
them comes, where a layer of experts runs gets a number of its own beside its key, in the order a step runs them, carried with the
step's own identity, named by a request to a peer and counting their use (picks, guesses, loads). Experts narrower
than the trunk are held, not built: a part of experts may later say their width and projections, which are stages of the plan before and
after `Moe`, with the router and a shared feed reading the trunk, and the shared feed added after the projection up. A guesser is shown
the rows a router reads, by what they are, of the type the model says ([composition](../design/composition.md#builder)): a composed
model says it of its resolved spec (`Model::rows`). The builder's loading contract is implemented once, for every composed model, and
ranks compare specs ([composition](../design/composition.md#builder)).

### Without a folder or a file

- **The model isn't read from a `config.json`.** What one in the folder says of how weights are quantized still is, as a format may need it
  and it may contradict the call.
- **Tensors need no folder** unless something reads files: experts or tables from disk, text. Experts come from the tensors given
  through `Given` ([composition](../design/composition.md#builder)).
- **The tokens that end a reply** are the spec's. Text comes from a folder that the call names.

## Held against the families

| | Llama | Qwen4 | DeepSeek-V4.1 | Mamba (none here) |
| ---- | ---- | ---- | ---- | ---- |
| Parts a layer | Two, alike in every layer | Two, of two kinds of mixers; n-grams before some | Two; n-grams before some | One; `NoFeed` |
| States | One a layer | One a layer, one of two parts; n-grams'; a layer of pairs and a waiting row | A window a layer; entries written by one and read by others, several to a part | One a layer, replaced by each step |
| Joins | A norm | Streams with gates, mixed at the end | Hyper-connections that carry a mix on, to the end too | A norm |
| What its descriptions must say | Ends under either name; a type for rows if none is said | Rows of two products, shards, a shifted guess, experts that run but aren't guessed | Slices of an output, a bias to pick by alone, a shared expert in the sum | A mixer that isn't built |

GLM-5 isn't in the table: it is built of these choices, its sparse attention of
[shared parts](../design/ready-made.md#reading-the-past) too, and is the hardest test of this one.

## Order

The public types first, proven small, and then one family at a time. Each step leaves every byte as it was: logits and the state a
sequence goes on from are compared, and not tokens alone.

| | What | Shown by |
| ---- | ---- | ---- |
| 3 | **Routed experts:** what the record didn't time | Run on a device and measured the same way: speed and memory against `main` before the step (`72fbc49`) of Qwen3.5 and of the dense paths the step touched (Llama's spec, the made-up dense model), made-up, and why Qwen4's peak footprint grew by 3 to 20 MB, added to [routed experts by spec](../benchmarks/decoder/routed-experts-by-spec.md); Qwen3.5's checkpoint with [#165](https://github.com/cylewitruk/rheon/issues/165) |
| 4 | N-grams, a layer that guesses. Both Qwen4s are specs ([below](#step-4-both-qwen4s-are-specs)) | Its tests, with tables on disk, a migration and guesses; its real checkpoint |
| 5 | States and values by name, hyper-connections. DeepSeek-V4.1 is its spec | The same |
| 6 | A family's model given its config in code, `with_config`, a typed value; `override_config` | The same config from a file and from code; a config in code that contradicts the files in a setting the tensors allow refused by `with_config` and taken by `override_config`; one whose shapes or quantization the tensors don't have refused by both |

The design documents and the port-model and new-capability skills change with each step. After step 3, what says whether 4 and 5 go
on is [routed experts by spec](../benchmarks/decoder/routed-experts-by-spec.md): what a family's crate lost in lines, how much a next
family would write, and that no model runs slower or holds more memory than on `main` before the step, beyond the spread of repeated
runs and the bytes of its resolved spec.

What the design holds and what a step builds differ. What a value is, leaving by replacing, new ways to pass values, a stream of
another type and latent experts are held by the design and built with the first model that needs each.

### Step 4: both Qwen4s are specs

In three pull requests, each merged before the next opens, each holding the made-up models' bytes that the hand loader recorded
(`rheon-arch-qwen4/tests/baselines.rs`) on the CPU and Metal.

| Pull request | What | Shown by |
| ---- | ---- | ---- |
| Token parts and tables handed to loading | `Declaration::Tokens`; a token choice that names its running part for the rows its tables come in (`TokensChoice`); `LoadTokens`, a token part's state of the model's (`Holds::of`); what opens tables (`OpenTables`); the running config (`Running`: the resolved spec, and the token parts whose rows the host gathers); `NGramsSpec`, with the hash's buffers a checkpoint may keep, checked where held; the builder's `tables` section, `Reads::Table` and shards for composed models, table statistics; `Engine::composed` with token parts. Qwen4's loader loads its n-grams by `NGramsSpec` | The `moe` baselines, tables in memory and from the host; a composed made-up model with n-grams equal to one made by hand; the settings below, a partial `[tables]`, and nothing new unread in the program's report; resolving's refusals |
| A layer that guesses in a spec, and dense specs through the builder | `Spec::draft`: declarations of its own, under a name from the root or the prefix; `LoadJoin`, the join and its residual as `DraftJoin::Shortcut` has it; `StreamJoinSpec`; `Model::draft_ref`, borrowed as `layout_ref` is. Three walks of experts: every declared part's records (a migration's), the routers of the parts that run (loading's), the trunk's alone (a guesser's); `Resolved::layer_names` before the rows' type; experts named by `Name`; the run order, the layer that guesses' last. Dense `Specced`, Llama onto it; `examples/composed` with every new piece | The baselines, the dense model with a layer that guesses among them, the join loaded by `StreamJoinSpec`; the allocation test with a guessing plan; each walk, names from the root under a prefix, the order; the example alone and over two ranks; Llama's tests unchanged |
| Qwen4's models are its spec | Its spec of its config and `Home`, a choice of its own for what differs (token parts, and a gated feed or experts beside a scaled one); `Specced` for both; its family cut to names, reads, options, tag, release, migration and chat; the hand loader and what only it calls gone | The baselines through the spec; `builder.rs`, `ready.rs` and `engine.rs` as they hold; migrations through `cataloged` take every expert, the layer that guesses' too, with guessing off and where that layer is of a kind rheon doesn't run; the checkpoint's capture (`tests/checkpoint.rs`) bitwise equal to its capture with `main`'s loader, and its speed and peak memory by `rheon run --greedy` |

Decided by the maintainer on 2026-12-18:

- **The builder owns the `tables` settings,** read for a model whose type may have tables before its config is read, so that the
  program reports them. Qwen4's and DeepSeek-V4.1's options lose them; the key stays `tables`; DeepSeek-V4.1 still refuses tables in
  memory.
- **`on_disk` unsaid,** in a whole or partial section, reads rows from the folder's files where there are any and into memory where
  there are none; `true` without files is refused; `false` is memory.
- **The checkpoint is compared by an ignored test** (`tests/checkpoint.rs`), run with `main`'s loader and after the last pull
  request, not by an option of `rheon run`.

## Not in this plan

- **Choosing pieces while running.** A model's pieces are types, so that kernels are chosen when it is built. A program that opens models
  it doesn't know picks among those it was built with, as now.
- **New pieces:** GELU, a norm before and after, a norm after a gate (Mamba-2's), `relu²` experts, scaled embeddings, selective scans.
- **Replacing one slot of a family's model** by a wrapper, and hooks: [plan 15](15-composable-models.md#presets-and-overrides)'s, once a
  family is a spec.
- **How an MLX conversion of Qwen4 keeps its norms.** Nobody has checked one, so the names of its tensors don't say it.
