# Composition

## Capabilities and composition

A capability is a crate exporting types that plug into a slot of an engine. The plain engine,
`rheon_sched_single::Engine<B, A, P, Q, O, C>`, has six: backend `B`, model `A`, plan passes `P` (parallelism, and the
links and expert stores it uses), queue `Q`, observer `O` and where it chooses tokens `C` (`OnHost` or `OnDevice`). Each capability states its structural requirements as
trait bounds on the others, so a combination that can't work doesn't compile. What depends on the actual model, hardware
or configuration is checked when the engine is made, and numerical promises are proven by fixtures, not by types.

| Capability | Compile time (trait bounds) | Runtime (when made, or before a step) |
| ---- | ---- | ---- |
| Any plan pass | `Pass<B>` names its lowerer (`Pass::Lower`), which must lower the model's state (`Lower<B, A::State>`) and take its experts (`Takes<A::Experts>`); `rheon_core::pass::lowerer` checks both | Before each step, `lower::check` validates the plan and confirms that some lowerer owns every stage and knows the states it uses |
| `ExpertParallel` (`rheon-parallel-expert`): experts run by the target that is given them; activations travel | what provides the other targets' (`P: Provides<B>`, as `Linked` over links that send requests), a store for this rank's experts (`S: ExpertStore<B>`), a backend that combines (`MoeCombine`) and runs the model's experts; its lowerer takes only the experts it was made for | the model has experts; every target that the placement names is the provider's |
| `Lookahead` (`rheon-predict`): guesses later layers' experts | a store (`S: ExpertStore<B>`) | the routers of the layers it guesses |
| Guessing ahead with the model's own layer | the model drives drafts (`Drive<B>`, its `Draft`) | |
| Exact arithmetic | the model is exact on this backend (`A: ExactOn<B>`), which whoever composes it implements where its pieces and the exact forms of `B`'s families it uses claim it | |
| A model's experts | its experts are run by something that runs them on `B` (`RunsExperts<B, X>`); a composed model's parts implement `TokenMixer`, `Feed`, `Ends`, `TokenPart`, `DraftJoin` or `ExpertPart` for `B` and its format | |
| A piece of a model composed in code | its description loads it on `B` in its format (`LoadTokenMixer`, `LoadFeed`, `LoadShortcut`, `LoadEnds`), and it runs there ([below](#models-composed-in-code)) | the spec, when it is resolved; settings, shapes and tensors, when it is loaded |

`rheon_core::capability` also holds bounds for capabilities that aren't built yet, each with a compile-fail doctest:
`MtpHead` (speculative decoding with an MTP head), `Persist` (durable checkpoints, with a versioned format; an
in-memory checkpoint isn't enough) and `Hinted` (a store that accepts prefetch hints).

Rules:

- **Structure is checked by bounds.** Marker and capability traits carry the compile-time column;
  `#[diagnostic::on_unimplemented]` turns a failed bound into a message that names the missing capability. A bound
  only records that a crate claims a property; fixtures prove it.
- **Each documented invalid combination has a compile-fail test** (doctests with `compile_fail`, run by
  `cargo test --doc`): a model without an MTP head, a state without `Persist`, a model without `ExactOn`, a store
  without `Hinted`, a pass that lowers other experts than the model's, routes, picks or pieces that don't claim exactness, and a piece
  of a model composed in code that the backend lacks.
- **Sizes and counts are runtime data.** The number of ranks, expert ownership, pool and cache sizes, storage devices,
  chunk length and the number of saved points come from configuration, validated when the engine is made.
- **A capability keeps results accurate.** Under a fixed model, expert mask and [arithmetic profile](numbers.md), a capability that
  doesn't change the model's arithmetic (streaming, keep policies, prediction, links, expert parallelism, batching, checkpointing) keeps
  each operation, on the same inputs, within its [limit](numbers.md#testing-and-conformance) of the plain engine (one host, one
  sequence, resident or on-demand experts). A whole sequence has no limit: a near tie may change a pick or a token, and everything after
  it. How often that happens is [to be recorded](https://github.com/cylewitruk/rheon/issues/656). Where a capability only moves or stores data or work, on devices
  that run the same kernels, tests compare the bytes of whole sequences. A masked engine is compared with the plain engine under the same mask.

## Dispatch boundaries

Everything is static by default:

| Piece | Mechanism |
| ---- | ---- |
| `Backend` | Generic parameter with associated types. No `dyn Backend` |
| Op families | Trait bounds on the backend, so fused overrides inline |
| Model | Generic parameter that carries its weight format: a composed model's `Decoder<M, B, E>`, every family's among them, through `M::Quant` |
| Expert stores | Generic types: `OnDemand<B, R, K>` over a reader and a keep rule. A model loads over any (`LoadRouted::Model<S>`) |
| Plan passes | A type parameter of the engine; tuples compose them, `()` is none |
| Observer | Generic. `()` is the no-op implementation, so a disabled observer compiles to nothing |

Rules:

- **The plan IR is an `enum`, interpreted by `match`.** That's a runtime branch but not trait-object dispatch, and plan
  passes need the IR to rewrite. Stages name the values they read and write, so dependencies and possible overlap
  follow from def-use. `StepPlan::validate` checks every plan, including each stage's operands against its block's
  signature.
- **Lowering is statically bounded.** A generic lowerer can't recover `B: MoeBlock<K, Q>` from `Block::Moe`, so each
  architecture lowers its own blocks (`Architecture::lower`), with the op-family bounds on its impl. Blocks a pass
  inserts are lowered by that pass's crate. Lowerers implement `Lower<B, S>` (the architecture through `lower::Arch`),
  compose as tuples sharing one `Bindings` table, and each stage is lowered by the first lowerer that owns it. Composed
  models (`rheon-decoder`) have one lowering type, `Decoder<M, B, E>`, generic over the model's list of parts.
- **The CPU reference backend has no trait objects either.** Its queued commands are a closed `enum`.
- **The outward API stays object-safe.** `EngineApi` has no generic methods, so a later `rheon-dyn` crate can be a
  blanket `impl<E: EngineApi> DynEngine for E` plus `Box<dyn DynEngine>`, without changing any core crate. A
  `const _: Option<&dyn EngineApi> = None;` in core fails the build if that breaks.
- **No `dyn` in core, backend or tier traits.** Control-plane code (serving, config, error reporting) may use it.
- **Keep generic code thin.** Cold paths such as loading, validation and config parsing go in non-generic inner
  functions, so they compile once rather than per instantiation. Concrete engines are named with type aliases
  (`rheon::ranks::Split`).

## Models composed in code

A model can be written in code alone (`rheon_decoder::spec`), without a family's crate, a `config.json` or a folder:

- **Choices know no backend or format.** `Choices` names a piece for each slot; `Composed<TokenMixer, Feed = Gated, Shortcut = Plain,
  Ends = Table, …>` is the ready-made one, the other slots empty, so it is dense. The format is the call's (`stored_as`), which makes
  the choices a `rheon_decoder::Model` (`Described<C, Q>`).
- **A piece describes itself** without `B` or `Q` (`Describe`): plain data, its sizes and the names of its tensors under its own,
  which it lists (`Named`). A piece without a description isn't held by a spec.
- **A description loads its piece,** by a trait of its slot over `B` and `Q`: `LoadTokenMixer<B, Q, M>` (its states' settings, its own
  settings and weights), `LoadFeed`, `LoadShortcut`, `LoadEnds` (or `LoadEmbeds` and `LoadScores`, a half each), `LoadTokens` (the settings of a token part's own state,
  and its weights, handed what opens its tables), `LoadJoin` (how a layer that guesses joins the trunk) and `LoadJoinShortcut` (its residual's
  weights, as `JoinKind::Shortcut` has them: by the trunk's description, handed in, or by its own); and attention's pieces, its keys (`LoadKeys<B, Q, K>`), its
  reading (`LoadReading<B, Q, A>`: the state it keeps beside its keys', none for `All`, an index's pooled rows, which its run must
  write), its norms of heads (`LoadHeadNorms<B, Q, N>`) and its rotation (`LoadRotation<B, Q, R>`). It is handed a `LoadCx`: the
  loader, the rows' type and width, and what several parts read, each made once for each backend of a loading context (a model's experts have one of their own): rotation tables by their frequencies
  (`LoadCx::table`), and arrays of ids by the `Arc` that holds them (`LoadCx::ids`). A piece that runs on another device names it
  (`Named::devices`) and is loaded there (`LoadCx::on`), over a way that leads there for every part (`LoadCx::way`;
  [a part on another device](cluster.md#a-part-of-the-model-on-another-device)). A family that loads by hand makes one
  (`LoadCx::new`) to load described pieces among its own. The running traits (`TokenMixer`, `Feed`, …) don't change for it. A shortcut's settings are its
  description's, without a backend (`DescribesShortcut`, which `LoadShortcut` extends), so the mixes a composed model's residual
  reads (`Model::mix_reads`) come of the same arithmetic, worked out once when it is built (`Running`), not each step.
- **A spec chooses its products' weights** in its descriptions, as a model made by hand does in `Model::arithmetic`: it carries no
  profile, so a family's spec builder makes the choice of its config's. A feed's (`FeedChoice`: a gated feed's `GatedSpec::weights`,
  a scaled feed's its inner feed's, its gate stored), an expert's, mapped to the matrices its record lays out, vectors beside them
  stored (`DescribesExpert::arithmetic`), and a join's (`JoinChoice`); every one stored by default. `Resolved::arithmetic` indexes
  them once, by part, key and join: the plan's, and what a serving rank is told (`ExpertArithmetic`). Ranks compare them.
- **Pieces with descriptions:** two kinds of mixers, feeds or token parts, `Either<A, C>`, by `Or` of theirs; attention of plain or gated keys
  (`GatedGrouped`, each head's gates beside its queries in one matrix), over all rows or those an index picks (`Indexed`: its
  queries' and key's rows of one matrix, turned by the attention's frequencies and their table), with or without RMS norms of heads
  (`RmsHeads`), turned whole, in part (`PartialRotary`) or not; gated delta attention (`GatedDelta`), its convolution stored channel
  by channel; a gated feed, its gate and up apart, stacked, or stacked where the checkpoint stores both in exactly one layout, read
  at load (`GateUp`): a logical grouping, the matrices two either way, which can change how Metal groups a product's sums, and so
  its bytes, depending on the product and its shape (stored and fused affine products ignore it, and biased feeds don't run grouped);
  the CPU and CUDA ignore it; routed experts' are apart or stacked, as described, since
  their settings are their part's, not each record's, and as laid out is refused (`DescribesExpert::params`); and one scaled by a gate
  of its own (`Scaled`); plain residuals, and gated streams (`GatedStreams`: an
  entry's mixer injects, the last merge's doesn't; its matrices kept in their type where they share one the backends take, else
  `f32`); hyper-connections (`HyperConnections`: their streams, rounds, epsilons and arithmetic, a carried `pre` among them; an
  entry's norm and mixes named by patterns of the entry's last segment, beside it, `{}_norm` and `hc_{}_fn` by default, or its norm
  named apart by that segment (`norms`: `attn` → `input_layernorm`), the rest by the patterns; the last merge a norm, named as
  given, not beside an entry); n-grams (`NGrams`: their hash, their tables whole or in shards, which loading finds, and the hash's buffers a checkpoint may
  keep, checked where held); a join of the streams and the next token's embedding (`StreamJoin`, whose residual is the trunk's), and
  one of the row and the embedding side by side (`ConcatJoin`, whose residual is its own, plain, rounding as its description says); table
  ends. A norm kept less one (`w`, applied as `1 + w`) is said by the description that reads it
  (`NormWeight::LessOne`); none is by default. The rows' type and width aren't a piece's, so no description holds them. An index,
  the attention it picks for and a layer that guesses share one rotation table (`LoadCx::table`, by frequencies).
- **A spec** (`Spec<C>`) is the model's settings, its declarations and its runs, in order. A declaration is a part's weights, named
  once, and those by which it enters the streams. Naming a piece in a layer declares it; one declared apart is referenced by a
  copyable handle and may run any number of times (routed experts once, as experts run in several passes aren't built), its runs
  sharing its weights by `Arc`, and terms on them if they are given to the
  declaration ([terms](training.md#terms)).
- **Entering and leaving the stream** (held, built with the first model that replaces: Ouro's norm between passes). A part leaves as
  its run says (`Leave`), adding by default. The kind says what replacing means, by one rule (`ResidualKind::replace`), and a kind
  without one is refused when the spec is resolved: for `Plain`, the stream becomes the part's output; for gated streams and
  hyper-connections, every stream does, and `post` and `comb` aren't applied. The fused step (`ResidualStep { next }`), only where
  the two parts are adjacent, writes back the part before `next` by that part's `Leave`; an exit alone (`ResidualExit { sublayer }`),
  the path before a token part, by its own part's, and `TokenStreams` (or `TokenRows`, where the host gathers rows) adds to the
  streams as written back, replaced or not, before `ResidualEnter { previous }`. The mix carried is the replacing part's, made at its
  entry, and passes over token parts as now; the merge by the last `pre` reads the last part's, and a first part's `pre`,
  `[1, 0, …]`, isn't reset by a replacement. The IR doesn't change: blocks keep their operands, and replacing is how the architecture
  lowers them, its backward with it.
- **States and values are named.** A run's state is one of its own (`StateRef::Own`), which it writes, or one named
  (`StateRef::Named`) that one run writes and others read (`UsedState`, with its `Effect`). A mixer's run writes one of its own unless
  it is given others; a value of the step is named, written once by a mixer's run and read by later ones (`Passed`). A layer names
  them for the part declared last (`Layer::uses`, `Layer::passes`), and its `LayerParts` keep them, so `layers`, `run` and a layer
  that guesses run each part with what it was declared with; a part run again writes its named states again, which is refused. Names
  are strings, and values stay untyped. Held: names for each pass; and what a value is (rows that carry a gradient, picks, indices),
  said apart from which parts write and read it, so that a feed that reads passed values, a token part that writes one, and their
  backward change no running trait. They come with the first model that needs them, and until then a description that asks for one is
  refused when the model is built.
- **The stream's type** (held, built with the first model whose residual is kept otherwise, as Mamba-2's in `f32`) is a setting of the
  residual's description, the rows' type by default.
- **Token parts.** A layer may declare a part that reads the step's tokens (`Layer::tokens`). It enters the streams by no weights of its
  own and writes a state of its own kind, so a model's state is its mixers' or either that or its token parts' (`TokenPart::Beside`); parts and states are numbered in the order they run. Its choice names the part that runs for the
  rows its tables come in (`TokensChoice`). Its runs share its weights, each with a state of its own; given states or passing values,
  it is refused. A hash that reads past its tables' rows is refused before that part's tensors are read (`NGramHash::check_rows`).
- **A layer that guesses** (`Spec::draft`): its join, a name its tensors are under (from the root, or under the prefix), its layers,
  each part run once in order, and its last merge. A layer of it named with nothing (`layer("")`) has its tensors under the layer that
  guesses' own name, as a piece named with nothing has the layer's. Its join's description may describe a residual of its own
  (`ConcatJoinSpec`: plain, rounding as it says). Its declarations are its own, apart from the trunk's and the trunk's `declared()`;
  its layers are numbered after the trunk's, as their experts are in the store. Resolving lays it out after the trunk
  (`Resolved::draft`, the decoder's `DraftLayout`), its states after the trunk's and the waiting row's last, refusing one that reads the past other than in its first part, over
  pairs of its own, by the decoder's own rule (`DraftLayout::check`): it names no state and passes no value; the model borrows it
  (`Model::draft_ref`, as `layout_ref` borrows the layout). Held: a layer that guesses of a source of its own.
- **Tables are handed to loading.** A spec opens nothing. Building is given what opens a part's tables (`OpenTables`: of one plane's
  names, its shards in order or its one whole, rows the host gathers, or none, read into memory; `InMemory` opens none); a part need not
  have tables. A table stored as several planes is opened a plane at a time and joined once, by its description: DeepSeek-V4.1's
  values and scales (`ScaledRows`), which refuses a plane left to memory. Which parts read rows the
  host gathers is recorded beside the resolved spec (`Running`), as loading found it.
- **Resolved once** (`Resolved`), knowing no backend: the decoder's layout, each part's declaration, each state's writer, and the
  matrices it loads (`Resolved::names`), the last merge's named apart from an entry's (`NamedShortcut`). It numbers states in the
  order their writers run and values in the order they are written; `Resolved::state`, `value` and `values` give names' numbers. It
  refuses a declaration without its entry; a named state that no part writes, or that two write; a part that uses a state twice, or
  reads its rows of the step (`ReadsStep`) before their writer runs, while what earlier steps kept (`ReadsKept`) may be read anywhere;
  a state of a part's own that it reads; a value read before a part writes it, or written twice; states given to a part that isn't
  a mixer, or a feed that passes values; and more parts than the decoder numbers, by the decoder's own rule.
  A run of another spec's declaration is refused when it is added.
  `load` reads each declaration once, and `build` makes the decoder, `Decoder<Described<C, Q>, B>`, whose settings are the resolved
  spec and what loading found (`Running`); the builder does both (`Engine::composed`, [below](#builder)).
- **A family may be its spec.** Llama's crate is its config, read of a `config.json`, and its spec of it (`rheon_arch_llama::spec`),
  which checks the config and that the decoder numbers its parts before it makes its layers; it writes no loader. Its terms' addresses
  are the spec's parts', as they were its own. Qwen3.5's spec (`rheon_arch_qwen35::spec`) is of its config and of where a checkpoint
  keeps its tensors (`Home`: `within` is its prefix without the last dot, or none for an empty one): its layers' two kinds of mixers, routed experts and the
  shared feed beside them; built by `build_with` of its catalog and store, or by the builder, its loading contract its spec's
  (`Specced`, [below](#builder)). Tied ends name the embedding for both, so that a head stored apart isn't read. Qwen4's two models
  are one spec function of its config, typed and guessing as its options say, and its `Home` (`rheon_arch_qwen4::spec`); a choice of
  its own (`Follows`) says what differs: token parts (none for the dense model), and what follows a mixer (a gated feed, or routed
  experts beside a scaled feed). Where only the experts' records are asked for (`Family::experts`, a migration's catalog), its spec
  declares the layer that guesses' experts without running that layer (`rheon_arch_qwen4::records`), so a layer rheon can't run is
  neither described nor checked, and its experts are still taken; only the model that runs is checked whole. DeepSeek-V4.1's model is
  its spec of its config and its token map, one host map (`rheon_arch_deepseek4::spec`): each layer its n-grams where it has them,
  its attention, whose run uses its window, then its group's entries (`entries.{s}`, written at their source, read in the step
  elsewhere) and passes picks (`picks.{i}`) and candidates by name, then its experts with the shared one beside. Its records' spec
  declares the same layers without n-grams and reads no token map (`records`): its catalog and `Family::experts` read it, as does a
  rank that serves.
- **A piece of one's own** implements `Describe`, `Named` and its slot's loading beside its running trait, in its own crate;
  `examples/composed` composes a mixer of its own so, outside the workspace, and attention with a rotation of its own. DeepSeek-V4.1's
  crate describes its attention (`SparseSpec`: its states its run's uses, its widths and rotation checked before anything is read, its
  output's first products row slices of one matrix, one rotation table a kind of layer) and its n-grams (`NGramsSpec`: their hash, of
  the token map the spec holds, one host map uploaded once, and a gate taken as the product of two vectors), which its spec loads.
  Tensors they read as stored (sinks, the gate's vectors) aren't among their names. Where its
  running trait asks for an op the backend lacks, the model isn't built, which a compile-fail doctest there holds; it composes a model
  of two kinds of mixers, rheon's and its own. GLM-5's crate describes its two attentions (`DeltaSpec`, `LatentSpec`), each with the
  weights its profile chooses in its description and its sizes checked before its own loading reads anything: ranks read off their
  matrices (the delta's two apart; the latent query's, checked against the description's if it has one), each head's key and value
  maps row views of one matrix, and the index's gate read as stored, never quantized, and not among its names. Its spec
  (`spec::spec`) declares them, its hyper-connections' entries (`spec::hyper`: each sublayer's norm named apart) and its dense layers
  and shared experts (`spec::feed`: their gate and up stacked as laid out, as the authors' code stacks them, their products of the
  profile's weights); its routed experts are gated feeds apart, routed by its fused route. Where it doesn't guess, its layers that
  guess have their experts declared for their records alone, which a checkpoint may lack.
- **Routed experts** are one choice for the model (`Choices::Experts`, an `ExpertsChoice`): `NoExperts`, or `RoutedExperts<K, R, W, E>`,
  their kind (`Swiglu`, described as a gated feed is, or one's own: `DescribesExpert`), their route, the way they run where routes
  stay on the device (`MakeRouted`: `OnHost`, `Listed`, which makes `Lists` of the backend, the catalog and the store, or `Early`, which
  makes `Kept`, starting a layer early with the experts its store keeps), and how a
  block of them runs (`RunsExperts`: `Own`, the backend's kernels, by default, or `ByParts`, as their kind's `Formula` says, for a
  kind no backend runs; its routes land on the host, and what its steps can't run is refused when built, by each rank of the experts it runs, `RunsExperts::check`). The catalog and the store hold them as that way runs them (`Set<K, Q, E>`), and
  ranks don't compare it, as it changes nothing they compute. How rows are
  routed is the spec's, for every part (`Spec::routes`: experts in each, how many a row picks, the route's settings, `RouteChoice`). A
  part of them (`ExpertsSpec`) has each expert's description, the names of its records and its router (whose weights may be rounded to
  the rows' type, and which may name a bias it picks by alone, `RouterSpec::pick`, `f32 [experts]` under its name, read on the host),
  and a feed beside it on the same rows if it has one (`Layer::beside`); a layer's experts are numbered in the store as the layer is,
  or as their declaration says (`Spec::declare_experts`), and that number is `ExpertKey`'s layer. Experts may be declared for their
  records alone (`Spec::declare_records`, a declaration of its own kind: Qwen4's layer that guesses where it doesn't run): taken
  wherever experts are asked for, their weights chosen and told as any experts' are, numbered apart from every other part's, while no
  part runs them and the decoder loads nothing of them, no router, no entry into the streams, no feed beside them, and declares no
  layer, run or state; a store may still hold them as experts its rank owns, and `Listed` list them on the device. A
  catalog may lack them whole where they are optional, as it may any optional experts that no part runs; one that has them holds them whole and of their settings, as it holds experts
  that run, which it must have. Resolving refuses experts without
  the spec's routes, routes to none of the experts or to more than there are (or than a `u16` numbers), two parts of one number, or
  one run twice. A route makes its router's weights by `RouteOn`, on the backend as the route keeps them, failing where it does, of its
  settings, its matrix and what its picks depend on, which it makes of its
  description and the bias, if any (`RouteChoice::pick`, by its kind of pick's `PickChoice`), the bias read as stored, not as a matrix:
  the best by score take one, and a packed route, which picks by its scores alone (`RouteChoice::PICKS_BY_BIAS`), refuses one that a
  part that runs names before the decoder's weights are uploaded, as a guesser's gates do. A route that picks by a table of tokens on
  the host (`Parted<S, Table, W>`) is described with its table (`RouteSpec::pick`, a `TokenTable`), whose entries are its owner's,
  made as it chooses; loading shares it among the parts, refusing before the decoder's weights are uploaded one not of whole tokens' picks, of
  fewer tokens than the ends' vocabulary (`DescribesEnds::vocab`) or that names an expert past the last, and a bias. A guesser has no token: it has no gates of such a route and guesses nothing of it, and no table is made for it.
  Ranks compare a table by its length. The fused route (`Fused`: a sigmoid of `f32` logits, the best by score and the bias its router
  names, finished on the device) is a spec route too, as `Parted` can't feed `Listed` or `Early` and `Packed` takes no
  bias to pick by: loading uploads its bias, of zeros where its router names none. It is described as `Parted`'s and `Packed`'s
  routes are (`RouteSpec<OfScoresSpec>`), so that choices routed by any of the three that pick the best by score and weigh by their scores (`Best`, `OfScores`) are alike, and refuses, before the decoder's
  weights are uploaded, what its kernel doesn't do: logits or weights rounded to the rows' type, or an epsilon other than the
  kernel's (`ROUTER_EPSILON`). Ranks compare it as the route it computes, under a name of its own. A feed beside experts is a term of their sum exactly where they weigh their own picks, as the decoder requires: their
  description says so without a rows' type (`DescribesExpert::weighs`, as `Expert::weighs` of its settings), and `Running`'s one
  constructor keeps those keys, so a running config made alone plans as a built one does. What is known of them before anything is
  loaded knows no backend: the rows' type, said or that of the first of the ends' tables a source holds (`Resolved::typed`,
  `DescribesEnds`), and each part's records' names and settings (`Resolved::experts`; the names alone, `Resolved::records`, before the rows'
  type is known), of which a catalog is made, and each part's router and bias on the host (`Resolved::routers`, `HostRouter`), which a
  guesser's gates rank by as the route does. `build_with` makes the decoder of their catalog and store (`ExpertsOn`), refused before
  anything is uploaded unless the catalog holds each part's experts, as many and of the settings described, each part's router read
  and uploaded; `build` is the same for a model without them. A route names what it
  scores and picks by and its logits' type (`RouteChoice`), as a guesser ranks experts. The builder builds them alone and over ranks
  ([below](#builder)).
  Held, not built: experts run in several passes. When a looped model of them comes, each run of a layer of experts gets a number of
  its own beside its declaration's key, in the order a step runs them; it is carried with the step's identity, named by a request to
  a peer, and counts their use (picks, guesses, loads).
  A part of experts is named by a `Name`, under the prefix or from the root, as the ends are (`Spec::declare_experts` takes one), for
  its records and its router alike. Experts are walked three ways: every declared part's records, run or not or declared for their
  records alone, as a migration takes them (`Resolved::experts`, `records`, and `layer_names`, of their width alone, `DescribesExpert::shapes`, before the rows' type is
  known); the routers of every part that runs, the layer that guesses' too, which loading routes by (`each_router`) and the builder holds
  against the format (`Resolved::names`, `runs_experts`); and the trunk's
  routers alone, which a guesser reads (`Resolved::routers`). Their order is the run order, the layer that guesses' last
  (`experts_order`), for step boundaries and leases.
  Held, not built: experts narrower than the trunk. Their part says their width and projections, stages of the plan before and after
  `Moe`; the router and a shared feed read the trunk, and the shared feed is added after the projection up.
- **Exact by its pieces.** A piece claims that it gives each row alone on `B` in `Q` (`ExactPiece<B, Q>`, in `rheon-decoder`), bounded
  by the exact forms of `B`'s families it runs; one claim for every role its type fills, attention's pieces among them, beside its
  description, or in its own crate for a piece of one's own. A model composed in code is exact (`ExactModel`) where its mixer, feed,
  token part, ends and join claim it; its decoder (`ExactOn`), dense or routed, where its experts' part does too (`NoExperts` always;
  routed experts where their way to run claims `ExactExperts`, their route `ExactRoutes` and their runner `ExactRouted`), `B`'s
  residuals of the trunk's kind and the layer that guesses' (`ExactResidual`), and its terms (`ExactTerm`). A model made by hand claims
  `ExactModel` itself, as its arithmetic may round by a step's shape. What the claim excludes: [Numbers](numbers.md#qualification).
- **Ranks compare specs** by a trait of the chosen piece over its description (`Compared`), asked only of a model run over ranks: a
  name the piece gives itself and keeps (`PIECE`), whatever its Rust type is called, so that pieces described alike (`Rotary` and
  `PartialRotary`, or several by `()`) stay apart, and apart from the name its settings and its pieces', recursively, with every
  arithmetic choice, numbers with fractions written so that they reach another rank as they are (`exact`); never its tensors' names,
  nor where a table's rows are or which device a part is on; of two kinds of a piece (`Either`), the one that a layer has; ends of two halves alike (`Apart`), the ends that they are; a gated feed's stacking as described, not as a checkpoint lays it out, which sets only how the rank
  that runs the feed groups it, and serving ranks run routed experts alone, never as laid out. Hyper-connections' arithmetic, a bias to pick by, token parts, the layer that guesses and its join are
  in the tree; a token map by its length. A family's own pieces write their trees by the same helpers (`exact`, `named`,
  `frequencies`, `ngram_hash`, `pooled_index`). A route's scores have no description and are named alone (`ComparedKind`); its picks are pieces, a table compared by its length; routed experts write their expert,
  how their router is read and whether it picks by a bias, not how they run nor whether a checkpoint may lack them; experts declared
  for their records alone by their expert and key alone (`ExpertsChoice::expert`), apart from experts declared to run. A spec of compared
  choices (`ComparedChoices`, every slot's piece and the experts' route) is written whole: its width, its rows' type once typed, joins, ends, stops, routes, each declaration's piece (experts
  with their key, token parts among them) and each part it runs, with its states and values numbered, not named: naming a state
  another way changes no arithmetic. `agree` names the first place two such differ, by its path, a setting that one lacks among
  them, or says the rows' types differ.
  What is compared is what ranks' shared work computes: backends, budgets, stores, how experts are read, links and tensors' names may
  differ. Saving a spec to read it again would be a trait of its own.

## Builder

`rheon::Engine::for_model::<M>()` starts a builder for a model, whose steps collect its tensors, which the caller opens, gives away and says the
format of (`with_tensors`), the device it runs on (`on`), as its host describes it (`rheon::cluster`), what makes the parts of a model with routed experts (`with_experts`), its
text files (`with_text` for its chat format, `with_tokenizer` for raw text; neither, and the engine takes ids), its config if not its folder's
(`with_config`, `override_config`), its family's options (`with_options`) and how the engine runs (below), in any order that no step's bound forbids. A host that serves a model's
experts to another builds no engine: it is a [worker](cluster.md#workers). An engine that uses other hosts' devices says which networks it
connects and where those hosts join it ([`connecting`, `joined_at`](cluster.md#an-engine-over-several-hosts)). `build` does the work, in order:

```rust
let desk = Host::local("desk");
let gpu = desk.device(Metal::new()).host_memory();

let mut ready = Engine::for_model::<Glm53Flash>()
    .with_tensors(Tensors::new(&dir, tensors).stored_as::<Affine>())
    .on(&gpu)
    .with_text()
    .with_options(|glm| glm.with_drafts())
    .with_picks_on_device()
    .with_experts(|experts| experts.cached_in(EqualSlots::with_room(gib(40))))
    .build()?;
```

**The device** is opened when the engine is built, not before. A `Driver` only names what drives a device, so a host can be described
where nothing could drive it. One that `Opens` gives a backend too, ready for what it is opened for (`Purpose`: a model, or experts from
a store). Each backend's crate has its driver, `Cpu`, `Metal`, `Cuda` or `Vulkan`, and so does one of one's own. How a backend is tuned
is said to its driver, by methods that only that driver has: `Metal::new().with_keepalive(Duration::from_micros(50))`. So two devices are
tuned apart by being described apart, and nothing above a backend's crate knows what it can be told. `Devices` (`rheon-devices`) has a
start's open devices, each opened once, for what is done there first, and told from others by its host and itself, never by name; all are
of one host. What a driver keeps while an engine runs (`Hold`) stays there, and ends after the engine, the store and the links.

**Families and models** (`rheon::family`). A `Family` is an architecture: its name, its config and its options. A `Model` is a type
that names its family and says what a checkpoint of it can't be without: whether it routes to experts (`Dense` or `Routed`), the tags
of its config, whether a config fits, and whether its experts may have a folder of their own. `LoadDense` or `LoadRouted` is how it
loads on a backend from tensors in a format, and `HasText` or `HasTokenizer` what its text files hold. A model with routed experts
is an `ExpertSource` first, on no backend: its tensors read once, its experts' catalog and what records run with; a family's model
prepares it of its folder, its config as it runs and its `config.json`, and says what ranks share beside the model they run (`FromFolder`),
and over ranks how the rank that routes tells which model that is (`family::Told`). A rank that
serves experts asks for that alone, and of its backend only what runs experts (`ExpertBackend`); `LoadRouted`, the model on a backend,
and `RoutedBackend`, which also chooses tokens, are the routing rank's and a rank alone's. These are implemented once for every
model composed in code (`Spec<C>`, of `FromSpec`: its catalog of `ExpertCatalog::held`, its routers of `family::gates`, the trunk's
alone, guessed in the order its parts run their experts, the layer that guesses' last; the loaded model shares its resolved spec by `Arc`, `spec::build_shared`, and is handed what opens its tables), and a
family's model that is its spec (`Specced`: its choices, its spec of its config, and what of its options and its folder's `config.json`
changes what the spec computes) has them of its spec, its tensors its folder's, ranks sharing its rows' type and those settings (under a
name of their own) beside the spec they serve: DeepSeek-V4.1's `quantization_config`, compared apart from the experts' arithmetic. Preparation
knows its rank's role: a rank that serves experts prepares the spec it serves by (`FromFolder::prepare_serving`, `Specced::served`, by
default the model's own), DeepSeek-V4.1's records' spec, which reads no tokenizer and opens no table; a rank that routes, or one
alone, prepares the whole spec. Where a spec asks (`Specced::TOKENIZER`), it is handed its folder's tokenizer, whether or not the
engine takes text, and a folder without one is refused. Its experts' records are read by the names its spec gives them; those its family names (`Family::experts`) tell only how a
folder keeps them. A family's dense model that is its spec (`Specced`, `Kind = Dense`) has `LoadDense` of it, implemented once as a
dense model composed in code loads (`DenseSpec`, with a layer that guesses or without): Llama's and Qwen4's; a spec that routes to experts isn't loaded so. A release forwards its
model's order. A `Release` is a model held to the sizes it was released in (`Glm53Flash`, `Qwen4_35B_A3B`): a folder of others is
refused when the engine is built, naming the first that differs.

**The config that is read and the one that runs.** A family's `Config` is what its crate reads of a `config.json`, and only it is
`DeserializeOwned`. A family's model may be given its config in code, a value of its family's `Config`: by `with_config`, which must be
what its folder's `config.json` reads as, where it has one, or is refused; by `override_config`, whatever that says. The config that
runs is that one, or the one read, with what the family takes of its options applied once (`Family::running`), and checked once
(`Family::validate`, its architecture's own, which parsing calls too), before any tensor is opened, on the paths that run it or
serve its experts (DeepSeek-V4.1's pins `Profile::Replay` there); reading a
folder alone (migrations, detection) parses it as before; a release's sizes are checked on it. Neither step changes the tensors: each
the model reads is held to its shape when it is read, and the format to the folder's files and the call before any is, as for a config
read. The folder's `config.json`, if there is one, still says how weights are quantized, and is the document a family shares of. A reply
ends as the folder's files say where the config is the file's (read, or given equal to it), and otherwise at
`generation_config.json`'s end tokens, else the given config's; the chat format's defaults are read by the same rule. A family's model
without a folder is composed in code: `Engine::composed` of its spec. A dense model's loaded model runs with a config of its own (`LoadDense::Model: Drive<B>`): a family's model that is
its spec, as Llama's is, is loaded by the spec of the config it read, and runs with the resolved spec and what loading found
(`Running`, `Loaded::of_decoder`), the model `Engine::composed` builds of that spec; nothing of the read config stays. So does a routed model (`LoadRouted::Model: Drive<B>`): Qwen3.5's, Qwen4's,
DeepSeek-V4.1's and GLM-5's run with their resolved specs.

**A family's choices.** A family's model that is its spec takes its choices as a type parameter, its preset the default
(`Qwen4Moe<C = Qwen4Choices>`, `Qwen4<C = DenseChoices>`, `Qwen35<C>`, `Llama<C>`, `DeepSeek4<C>`, `Glm5<C = Glm5Choices>`), so that one piece can be replaced
and the family's loading, checkpoint reading, settings and detection kept. It takes any choices alike its preset
(`spec::Alike<P>`): each slot described as the preset's is (`Desc`), its experts of the same kind and routed by a route described the
same. The family builds its preset's spec of its config, as it does today, and the builder runs it as the choices asked for
(`Spec::chosen`, which moves each description over unchanged). Alike promises only that: the same descriptions. A piece of one's
own must read the tensors those describe as the preset's piece does, by the same names and shapes, and gives the preset's bytes only
where it computes as that piece does; an experts' runner (`MakeRouted`: `Listed`, the preset's, `OnHost`, `Early`, or a crate's own) does, as each
is exact. Whether a model reads tables is its choices' (`family::has_tables`), and a migration copies the checkpoint's records,
whatever its choices. Ranks compare each piece as it is (`Compared`): choices that run experts otherwise agree, and a route
described the same but of another kind (`Parted` for `Packed`) doesn't. A piece described otherwise isn't alike, and is a model
composed in code (`Engine::composed`) or a family of its own, as `examples/foreign-expert`'s GLM-5 of an expert and a route of its
own is (GLM-5's spec of other pieces, `spec_of`), beside a runner of its own that GLM-5's model takes as a choice alike its preset's.

**A model composed in code** (`rheon::builder::composed`). `Engine::composed(spec)` starts a builder for the model a spec describes
([above](#models-composed-in-code)), token parts and a layer that guesses among them: the slot that holds the model is a value, `OfFamily<M>` for a family's or the `Spec`, dispatched by
its experts' kind (`SpecKind`), and text, which needs a family, is a family's alone; `with_experts`
is a routed spec's too (by its kind, `Kinded`), and so are served experts (`ServedExperts::of_spec`). Its tensors need no folder (`Tensors::of`), which a family's model can't be built without. A
folder's `config.json`, if it has one, is read only for what it says of quantization. The matrices that are held against the format are
exactly those the spec loads (`Resolved::names`, of each description's `Named`), and its experts' records (`Resolved::records`), as the
source holds them (`Opened::described`); its tables aren't (`Reads::Table`, of `Resolved::tables`), whole or in shards; a reply ends at its stops alone, where a family's takes the end tokens its folder gives in their
place. A family holds a folder to what it reads (`Family::reads`), which may be wider than its spec's names: Llama's reads every tensor
under a layer's name. Its experts can be read from the tensors given (`EqualSlots::with_room(gib(8)).read_by(Given)`), as they need no folder.
Over ranks, each rank is given a spec of its own and its own tensors, and builds as a family's rank does, of its spec opened as it is
alone once the others are linked, with no folder's end tokens nor text.

**What ranks agree on** is the routing and serving builds' alone, not the loading contract's (`family::Told`, asked only where ranks
are built): for a family's model that is its spec, the spec a rank that serves runs (`Specced::served` of the config that runs, its
rows' type the routing rank's own) as compared, whether its config was read, given or overridden, so folders that differ only in what
a serving rank doesn't run (DeepSeek-V4.1's n-grams) agree; for a family's model that isn't its spec (none of rheon's families now), the
folder's `config.json` of the rank that routes, which must parse as the config it selected, before options, and is compared with the
config each rank that serves selected;
and what its model shares, options among it (`FromFolder::shared`). For a model composed in code, whose choices are compared
(`ComparedChoices`, which building alone never asks), it is its spec as compared. A spec is sent once by the rank that routes and
checked by each rank that serves against its own, which names the first difference (`agree`); the experts' arithmetic and how they are
quantized are checked beside it. A rank whose tensors hold neither end says its rows' type (`Spec::rows`), which is compared.

**Validation** is the builder's and the tensor loader's, by levels; the engine checks nothing. Of a config, `with_config` is the strict
level and `override_config` the trusting one. Ranks agree as
above unless each is told not to: `without_model_agreement` compares nothing of the model, whoever runs the ranks answering for it. Each rank says its level first, in what both must
share, before what it has and the placement; ranks whose levels differ are refused there, and where both trust, nothing else is compared.
What keeps tensors safe is checked at every level: each tensor held to its shape and the format where it is read, and the experts
another rank describes to the catalog.

**The tensors belong to what uses them** (`rheon::family::Tensors`). A checkpoint is moved into its `Tensors`, and those into the builder: they
go once the engine is built, unless its store reads experts from them (`Given`), which then holds them. A clone shares them, for another
engine, or a worker beside it. They may be borrowed instead (`Tensors::new(&dir, &checkpoint)`), but not where `Given` holds them; and an engine
with routed experts names its tensors' type in its own, so what it borrows has to outlive it, where a dense one's need last only until it is
built.

**The form tensors are stored in** (`rheon::builder::tensors`). A call names the format's type, as kernels are chosen by it:
`stored_as::<Q>()`, with `Dense` for unquantized weights, or `stored_with(numbers)`. The format makes itself from the folder's files
(`FromFiles`): `Affine` from the config's `quantization` or its twin `quantization_config`, or the files' metadata, or a matrix's
shapes and columns where nothing says its numbers; `BlockFloat` from `quantization_config`. How a matrix is encoded (plain, paletted,
escaped) its tensors say. Before a weight is read, every matrix that the model reads is held against the format and the numbers said, by
its descriptors: one that lacks a part, one that another format stores, one of other numbers, two sources that differ, or a config that
describes a quantization no matrix is in is refused, naming the matrix. Bits and group size are told apart by a matrix's columns, which
are known for experts then, and for another matrix once it is loaded. A format says which tensors are parts of its matrices
(`QuantFormat::matrix_of`). A family says what it reads each tensor as (`Family::reads`): a matrix, an expert's, a table of its own, or
nothing, as a vision tower's or those of layers that guess where they aren't loaded, by its options (a migration's say every expert it
takes, `Model::migrating`), which then tell no form, nor how experts are stacked, and aren't refused. A format whose files say how experts are stored apart from other matrices, as DeepSeek-V4.1's do, holds
them against that.

A family lists where a folder may keep its tensors and how it may stack its experts (`Family::names`), and names the experts it loads
(`Family::experts`). Which a folder does is found from its tensors, the experts' folder apart from the model's: the way in which the most
of those experts are whole. One with parts of some and none whole is refused. GLM-5 and Qwen4 are read as their authors name them, or
as MLX's converters do, in `switch_mlp`. Nothing is converted on the way: only a migration writes weights anew, and its copy's metadata says how its experts
are quantized, so that a copy of experts alone is read by itself; a copy with the model's other weights says there only what the model's
own files, which go with it, don't.

**Tables.** A model whose type may have parts that read tables (its choices say, `TokensChoice::TABLES`, or its family's model,
`Model::TABLES`) may be told where they are (`with_tables`), and another's builder doesn't compile with that. Its loading is handed what
opens them (`DiskTables`): their rows read from the files of the model's folder (`Tables::on_disk()`, with how many threads read, how much
around a row, and what is kept in memory), each table counted for the run's report (`family::OpenedTables`), or none, read whole into
memory (`Tables::in_memory()`). Untold, rows are read from the files where there is a folder, and into memory where there is none; on disk
without a folder is refused. A family may ask for disk, as DeepSeek-V4.1 does.

**Parts are chosen by what makes them.** A step takes a value that makes a part, not the part, and it holds the part's numbers, given by methods
of its own. So two devices' stores are told apart by being described apart. Nothing in a choice fails, and whether the backend and the model
can run it is the bounds of `build` and of a worker's `run_over`, `run_once` or `start`, whose errors name the choice. A dense model has none
of these steps.

```rust
// the rank that routes
    .with_experts(|experts| experts
        .cached_in(EqualSlots::with_room(gib(40)).loaded_by(OnDemand::new().with_preload()))
        .guessed_by(Lookahead::ahead([8, 6, 4, 2]))
        .provided_by(LinkedExperts::over(ThunderboltRdma::from_env()).placed_by(HelperShare::of(0.5))))
// the rank that serves
Worker::on(&shelf)
    .serving(&gpu, ServedExperts::of_model::<M>(tensors).cached_in(EqualSlots::with_room(gib(30))))
    .run_over(ThunderboltRdma::direct("rdma_en5", "10.0.0.1:4000"))
```

| Part | Contract (`rheon::builder`) | Unless told otherwise |
| ---- | ---- | ---- |
| The store of experts | `store::MakeStore<B, X, T>`, of experts `X` among tensors `T` | None: a routed model without one doesn't build. `EqualSlots`, `Arena` and `SizedSlots` are [caches](experts.md#a-caches-parts) that evict by `Faded`, read `Disks` and load `OnDemand`, each of them replaceable |
| What guesses experts | `guesser::MakeGuesser<B, S, M, Q>`, over any store, for a model `M` it bounds by what it reads of it; what it observes is its guesser's (below) | `NoGuesses`. `Lookahead::ahead(counts)` is for a model whose routers it reads (`guesser::Routers`) |
| What runs the experts that the model's own device doesn't | `provider::ExpertProvider<B, E>`, of a model's experts `E` as its files have them (`OwnExperts`), on the rank that runs the model | `OwnDevice`: the model's own device runs them all. `LinkedExperts::over(links)` has other ranks run some, of a model that ranks can compare (`SharedExperts`); `LocalExperts::on(&device)` another device of the host, with a store of its own; `ExpertPool` several of these ([cluster](cluster.md#several-devices-of-one-host)) |
| The link to another rank | `link::MakeRequesting<B>` on the rank that routes, one or a list of them (`link::MakeLinks`), `link::MakeServing<B>` on one that serves | A rank alone needs no link. `inproc`'s ends make themselves. In `rheon_transport_jaccl::builder`, `CopiedRdma` and `ThunderboltRdma` make either end from JACCL's environment. The latter supports direct placement and explicit device and address selection. `RoutedRdma` makes links over a routed set |
| Which rank or device runs which expert | `placement::AssignExperts`, of `LinkedExperts` and `ExpertPool` | `HelperShare::of(0.0)`: others run only what the routing rank lacks |

**A provider is made in steps**, as the builder comes to know what each needs, and every engine of a model with routed experts is
built by them. Whatever can't work whatever the model is is refused first (`check`). Once the backend is prepared the provider starts,
before the model's files are read, so that files that can't be read let whoever waits elsewhere go. Then it describes
the experts that this rank's files lack (`describe`), says what each of its targets
[offers](cluster.md#what-a-target-offers) of all that are described (`offers`), and assigns every expert (`assign`). Once the placement is
held to the offers (`can_run`) it says what room each device of this host takes for its part (`rooms`), so that
what doesn't fit is refused before any store is made, and is set to work (`run`); the engine is made over it, and it tells its targets the placement (`Provides::placed`). If a step fails, or
the builder does between two, what was started is ended: links by one deadline.

A store is made in two phases. Its sources are opened first, which says what experts the rank holds. Once the placement is known, the
store is made for the experts the rank runs: those to be loaded first are, and whether they stay is told to the guesser. So a store that
must know its experts up front, such as `Resident`, can be one. What a store reads from is opened of the experts' folder, if they have
one, and of their tensors as the model reads them (`ExpertFiles`): `Disks` reads the folder's files, refused without one, and `Given` the
tensors the builder is given, slices of
stacks among them, which it holds for as long as the store lives; it has an
expert if they hold its record, and its slots are as large as the largest of those. A rank that serves makes its store and its guesser when it hears its
number and the placement, before it answers, and acknowledges what its guesser, as made, observes (below). What assigns experts is given the catalog and what each target
[offers](cluster.md#what-a-target-offers), and gives each expert an owner; the builder refuses a placement that leaves an expert out, names a rank
that isn't there, or gives a rank one it lacks, and of a pool one that a device can't run.

**What a guesser observes** is its own (`Guesses::observing`), as made: none for one that isn't, as when guessing is off or a rank's
experts stay. It may need the rows each layer's router read, and take or need each layer's whole route, which only the rank that
routes has. The rows are shown by what they are: the router's input, of the type its model says (`rheon_decoder::Model::rows`; a composed model's, of its resolved spec), which
the router's lowering holds to what it reads, and not the experts' rows when those differ, as latent experts' do. Where they are the
experts' own, a guesser is shown them with no operand of their own; where they aren't, as a last operand of this rank's experts, which
carries no gradient. A serving rank, sent only its experts' rows, acknowledges with what its guesser observes and, by a bit for each
layer it is placed in, the layers whose rows of its experts its guesser's gates can't score (`Guesses::accepts`). Each plan's layers
are checked against these on the routing rank, first that each guesser can be shown what it needs, then that it can score it; once
when the engine is built, as a step that decodes a token plans its layers, and again as each step is planned. For the decoder's models
a decoded step plans every routed layer that any step does, a draft's included; another architecture's layers that only other steps
plan are checked when those are. One that can't is refused, naming the rank and the layer. A guesser that doesn't guess (`on`) observes
nothing and is shown nothing; one is shown only what it observes, and told of each layer that asks either way.

The builder knows no family: its models live in the family's crate, in its `family` module (`rheon_arch_glm5::family::Glm5`), and
that crate depends on `rheon`. The builder takes any backend that a device's driver opens (`rheon_devices::Opens`, which a driver implements
in its backend's crate: the CPU's, Metal's and CUDA's, each under its feature of `rheon`, as one from another crate would), and a model loads on any that has the ops it is bounded by, written once for all of them: `rheon`'s tests compile
its made-up family's models (`rheon::testing`), dense and with routed experts, through the builder on all three, and each family's
crate its own on those whose ops they ask for (GLM-5's and Llama's on all three, Qwen4's on the CPU's and Metal's, and a rank serving
its experts on CUDA's too, Qwen3.5's on the CPU's), which for CUDA's is all that is checked, as its kernels have run on no device. Engines are still made directly too (`rheon_sched_single::Engine::new`);
`rheon::ranks::{routing, serving}` put a rank together for any architecture, backend, store, provider and link, and the builder over
them.
What a driver keeps while an engine runs (`Opens::Hold`, a `Hold`: nothing on the CPU and CUDA, on Metal the hold that keeps the
GPU awake) is finished where the engine ends, by its `finish`, or by a worker once it has served, after the engine and its store
are let go of; a hold that fails, as when a launch to keep the GPU awake did, fails it after the run's own failure.

**How the engine runs.** What is no part's own is said by steps of the builder: how many tokens of a prompt a step reads at most (`with_prompt_chunk`, 512 unless
told), whether the device picks each row's best token (`with_picks_on_device`) and chooses sampled and penalized ones
(`with_choices_on_device`), where tables are, and whether ranks compare their models. What a model of a family may be told, such as whether
its extra layer guesses, is said by methods of its options (`Family::Options`), which `with_options` is given: each has a default.

**Settings files belong to programs.** Nothing that an engine is made of reads one, `rheon` and the families included. `rheon-settings`
merges layers into one document, of which each section is read strictly, with its defaults, and what nobody read is listed.
The `rheon` program (`crates/rheon-cli`) defines the sections that configure an engine's parts (`[engine]`, `[build]`, `[tables]`,
`[model]`, `[store]`, `[load]`, `[guesses]`, `[placement]`, `[link]`, `[migrate]`, and one for each backend), and has a preset for each
model that needs one. A preset is the first layer; its values for a backend are used only on that backend.

**Which model a folder is,** `rheon::builder::detect` tells of a list of them, a tuple, by its tags or the family's name a caller
gives; what is done with the one found is a visitor of it. The `rheon` program (`crates/rheon-cli`) names its models once, in a list
that says what each has, the formats it is read in and its preset, detects a folder's model and then its format
(`tensors::find_form`: the first of the list that holds every matrix, unless `--stored-as` names one), runs or serves it through the
builder, and migrates or verifies its experts, in place of a program for each family.

What it keeps:

- A missing required part is a compile error, and each `with_*` step carries the bounds of the capability it adds.
- Checks that depend on the model, hardware or configuration (placement against the hosts, memory sized to the
  budget) run once, when it builds.
- The same code runs on one host (no links, or in-process ones from `rheon_transport::inproc`) or many.
