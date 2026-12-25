# rheon-decoder

A decoder made of choices: what reads the past, what else a layer does, how a part joins the stream, parts that read tokens, the
ends and a layer that guesses, with the order of parts as data. Use it to make a model from ready-made parts and one's own,
without writing an architecture.

## Where it fits

A `Model` lists the choices as associated types and gives a `Layout`; `Decoder<M, B, E, T>` runs any such model on backend `B`,
with routed experts `E` if it has them and LoRA terms `T` on its products. `Decoder` implements `rheon-core`'s `Architecture` and
`Drive`, so the engine runs it as it runs any model. It depends on `rheon-core`, `rheon-layers`,
[`rheon-mixers`](../rheon-mixers/README.md) and [`rheon-states`](../rheon-states/README.md); Llama, Qwen3.5, Qwen4,
DeepSeek-V4.1 and GLM-5 are decoders. The facade re-exports it as `rheon::decoder`.
[Ready-made parts](../../docs/design/ready-made.md) owns the subject.

| Slot of `Model` | Ready-made choices |
| ---- | ---- |
| `TokenMixer` | A [`rheon-mixers`](../rheon-mixers/README.md) mixer |
| `Feed` | `NoFeed` (a model of mixers alone), `Gated` (SwiGLU), `Scaled<F>` (a feed scaled per row by a sigmoid gate) |
| `Tokens` | `NoTokens`, `NGrams` (n-gram embeddings, from tables in memory or rows the host gathers) |
| `Shortcut` | A residual kind of `rheon-layers`: `Plain`, `HyperConnections`, `GatedStreams` |
| `Ends` | `Table`: a matrix with a row for each token at either end, which may be one. `Apart`: an embedding (`Embeds`) and a head (`Scores`) apart |
| `Join` | `NoDraft`, `StreamJoin` (Qwen4's), `ConcatJoin` (GLM-5's, its own residual plain): how a layer that guesses joins what it's fed of the trunk's rows and the next tokens, and how its parts join its streams |
| Experts, beside the model | `NoExperts`, `Routed` |

## How it is used

As Llama is one (`rheon-arch-llama/src/spec.rs`), described in code and built of its spec:

```rust,ignore
pub type LlamaChoices = Composed<Attention>;
pub type Llama<B, Q> = Decoder<Described<LlamaChoices, Q>, B>;

let resolved = spec(&config)?.resolve()?;
let llama: Llama<B, Q> = spec::build(resolved, backend, &format, &source)?;
```

A family that isn't described so implements `Model` itself: its choices as associated types, and `layout(config)`, its parts in
order. A family's loader reads the weights into a `Loaded`, each part made by `Part::token_mixer`, `Part::feed`, `Part::experts` or
`Part::tokens`, and calls `Decoder::new(backend, config, loaded)`. A part holds its weights and its entry into the streams, if it
has one, by `Arc`, so parts may share them.

## State

- **Built:** every slot above; states and values of the step that one part writes and later parts read; routed experts, also split
  over hosts by a pass; a layer that guesses; the head's statistics and training with LoRA terms.
- **Tested** on the CPU with made-up models (`tests/`): Qwen3.5's experts and shared expert and Qwen4's n-grams against their
  authors' public code; prompts in pieces, checks kept in part, branches and sequences together giving the same bytes; experts
  split over two ranks. Its families' made-up models run whole on the CPU; Qwen3.5, Qwen4 and DeepSeek-V4.1 on Metal too (Llama is
  built there, not shown by a test); on CUDA, Llama, Qwen3.5 and DeepSeek-V4.1 with the CPU in the device's place only.
- **Measured:** through the families built on it ([Qwen4](../rheon-arch-qwen4/README.md#measured),
  [DeepSeek-V4.1](../rheon-arch-deepseek4/README.md#measured)).
- **Described in code** (`spec`): pieces' descriptions apart from backend and format (`Describe`), a model's choices
  (`Choices`, `Composed`), and a `Spec` of declarations, each a part's weights named once, and the parts that run them, a
  declaration as often as asked, each mixer's run with its own state unless its layer names the states it uses and the values it
  passes (`Layer::uses`, `Layer::passes`). A spec resolves once into the decoder's layout, each part naming its declaration and
  each state its writer, names numbered (`Resolved`) and refused where they don't resolve (`tests/spec_load.rs`), and loads each declaration once onto a backend (`load`): two kinds
  of mixers, feeds or token parts (`Either`), grouped attention of plain or gated keys, over all rows or those an index picks, with or without norms of
  heads, turned whole, in part or not, gated delta attention, a gated feed and one scaled by a gate, plain residuals, gated streams,
  hyper-connections (`HyperSpec`, whose `pre` may be carried, the mixes their residual reads worked out once of the description,
  an entry's norm named by pattern or apart: a made-up model of them equals one built by hand, `tests/spec_hyper.rs`), a gated feed's
  gate and up apart, stacked or as the checkpoint lays them out (`GateUp`, `tests/spec_pieces.rs`), n-grams and table ends, norms stored as applied or less one. A layer's token part (`Layer::tokens`) writes a state of its own and
  enters the streams by no weights; what opens its tables is handed to loading (`OpenTables`), which reads them into memory or takes
  rows the host gathers. A model of them equals one built by hand of the same tensors, its tables in memory or the host's
  (`tests/spec_pieces.rs`), and Qwen4's models are built of them, its bytes unchanged. A layer that
  guesses (`Spec::draft`) has declarations of its own, named under a name from the root or the prefix, and is laid out after the
  trunk, joined as its join's description says (`LoadJoin`, `StreamJoinSpec`, `ConcatJoinSpec`); the model borrows its layout
  (`Model::draft_ref`) (`tests/spec_draft.rs`, `tests/spec_load.rs`, `tests/spec_hyper.rs`). Its products' weights are chosen in
  its descriptions, stored by default (`FeedChoice`, `DescribesExpert::arithmetic`, `JoinChoice`): the plan records them as a model
  made by hand does, and a serving rank is told its experts', however their records lay them out (`tests/spec_weights.rs`). `build` makes the
  resolved spec a decoder of `Described` choices, whose settings are the resolved spec and what loading found (`Running`), and whose
  layout each step borrows; the parts that run one declaration
  share its weights by `Arc`, and the engine shares the resolved spec with it. Llama, Qwen3.5, Qwen4 and DeepSeek-V4.1 are their specs, and layers
  run twice give the bytes of their copies. Terms installed by address (`with_term_records`) attach to one part (`parts.N`) or to
  a declaration run more than once (`declared.D`), whose record every part that runs it reads beside its own, and which trains as
  one parameter from all of them. `Resolved::names` lists the tensors a spec reads, which the builder
  (`rheon::Engine::composed`) holds against the format before it builds one, over tensors with or without a folder. A crate outside
  the workspace composes models so, one with a mixer of its own ([`examples/composed`](../../examples/composed/README.md)).
  Routed experts are composed too (`RoutedExperts`, `Spec::routes`, `Layer::experts`), numbered in the store as their layer or
  declaration says; `build_with` makes them of their catalog and store, and the made-up model of them composed so gives the logits
  and kept rows of the one made by hand, built by hand or alone through the builder
  ([`rheon/tests/routed_spec.rs`](../rheon/tests/routed_spec.rs)). What the builder asks of them before loading knows no backend:
  every declared part's records' names, run or not, before the rows' type is known (`Resolved::records`, `layer_names`), experts
  declared for their records alone among them (`Spec::declare_records`), which no part runs and the decoder loads nothing of (a store may still hold them), and a catalog may lack where they
  are optional, or else holds whole (`tests/spec_records.rs`); the
  routers of the trunk's parts on the host, with the bias each picks by if it names one, which a guesser reads (`Resolved::routers`),
  where loading routes every part that runs, the layer that guesses' last (`each_router`, `experts_order`); and what a route ranks and
  picks by (`RouteChoice`). A feed beside experts is in their sum where their description weighs their picks
  (`DescribesExpert::weighs`): the made-up model so, its router picking by a bias, equals the one built by hand, alone and over two
  ranks (`tests/shared_sum.rs`). Experts of a kind of one's own run by parts (`RoutedExperts<K, R, OnHost, ByParts>`): a made-up
  kind with a vector beside its matrices gives the scores of the model made by hand (`tests/spec_by_parts.rs`), and SwiGLU's run so
  through the builder those of its own kernels. A route by a table of tokens its description holds (`Parted<S, Table, W>`,
  `TokenTable`) gives the hand-built route's picks and scores, whole and token by token, for several sequences and a router told other
  tokens (`tests/spec_token_table.rs`); a guesser guesses nothing of it. The fused route with a bias (`Fused`, described as `Parted`'s and
  `Packed`'s routes are, refusing what its kernel doesn't do, and alike them in a spec) gives the hand-built route's bytes whether its experts run from routes on the host, listed on the device or started early (`OnHost`, `Listed`,
  `Early`; `tests/spec_fused_route.rs`), and started early through the builder.
  A model composed in code is exact (`ExactModel`) where each piece it chose claims `ExactPiece`, as rheon's pieces do beside their
  descriptions and a piece of one's own does in its crate; its decoder, dense or routed, is `ExactOn` where its experts' part, `B`'s
  residuals and its terms claim it too: dense and routed made-up
  models hold it on the CPU (`tests/spec_exact.rs`), the fused route's bytes are the same however a prompt is cut whichever way its
  experts run, and a mixer of one's own that claims it gives the same bytes however a prompt is cut (`tests/spec_load.rs`).
  Over ranks, a spec of compared pieces (`Compared`, `ComparedChoices`) is written as a tree of each piece's name and settings, not
  its tensors' names, and `agree` names the first place two ranks' differ.
- **Open:** GLM-5's hand loader, which its tests still hold its spec to, goes.

## To know

- Every family's model is its spec; GLM-5's hand loader, which walks its own layout, stays as the oracle of its spec's tests.
- A model is refused when it is made if its parts don't fit their states, values or the residual's reads.
- [The crate's documentation](src/lib.rs) has each slot's contract.
