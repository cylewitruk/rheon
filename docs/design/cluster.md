# Cluster

## Placement

- **`Placement`** (`rheon-parallel-expert`) names the rank that routes and, by layer, the rank that runs each expert;
  an unlisted expert runs where the routing is. It is given explicitly (`Placement::new`, or `by_rule` from a function
  of the expert key).
- **What assigns experts is a part** the builder takes (`rheon::builder::placement::AssignExperts`): given the catalog, and who each target is
  and what it [offers](#what-a-target-offers), it names an owner for every expert. `HelperShare::of(share)` keeps on the routing rank what it
  holds but for a share, and spreads the rest over those that hold it, evenly or by weights (`with_weight`). `ByUse::read_from(report)` first
  gives the experts that a recorded run picked, the most picked first, to the first targets that hold them and have room (`with_room_on`, a
  number of experts; without any, the slots that each says it has), and the rest as the `HelperShare` it is given does (`otherwise`).
- **A target is told by its handle** (`Who`): a device of this host or another's, a rank over a link by its number, or what a provider of one's
  own calls it. One that a rule names and that is no target is refused. Once one has a weight, or a room, the others have none unless given one.
- **A placement says who runs an expert,** not that it stays in memory. An expert given to a rank that lacks it is refused on the routing
  rank, and a serving rank checks what it is given too.
- **The builder links any number of ranks.** `LinkedExperts::over` takes what makes one link, or a list of them, whose ranks are numbered
  in its order from 1. It is what [provides the experts](#what-provides-experts) that the routing rank doesn't run. Over a two-host RDMA link a rank reaches one other; over a routed set (`RoutedRdma`), one value per logical peer,
  sharing the rank's set, which the first that the builder makes connects.
- **Nothing assumes two ranks.** Tests run 2, 3 and 4 ranks emulated in one process, with several placement rules, and
  require the single rank's tokens. Each rank has its own store and rule of what to keep: expert-cache budgets are
  what each host has left after its resident share, so they are usually unequal.

## Expert parallelism

- **A plan pass.** `ExpertParallel` rewrites each `Moe` whose experts span targets into `Dispatch` → `MoeLocal` ∥
  `Exchange` per target → `Combine` in the route's order, so model crates know nothing of it. A layer whose experts are
  all local stays one block. The split plan gives the same bytes as the single-rank plan. A target is what experts can be given to:
  0 is the model's own device, and another rank is one each. The rest of this section is of those.
- **Per exchange.** The routing rank sends a request once its route lands on the host. A serving rank (`serve`)
  computes on arrival and replies; one it can't answer gets a failure reply, so the requester never waits into its
  deadline, and the loop goes on. A per-link thread claims each reply. One that is copied it writes straight into the
  rows the step reads, and resolves a host `Signal`; one that lands in pinned memory it claims without copying its
  payload (it checks the reply, keeps its lease, writes where it landed and signals), and the combine reads it there.
  The combine waits on its `Completion`.
- **In what order.** The exchanges are sent first, then the shared expert runs, then this rank's own experts, which may have to be
  loaded. A peer without picks in a step is asked for nothing.
- **Every reply is claimed,** also one whose step failed or went away, and waited for until 60 s after its request was sent.
- **Own wire format.** A request is the layer, the rows, how each matrix's products are calculated (chosen once for the whole
  step, so that every rank calculates alike), each pick's row, expert and weight in expert order, then the rows' values from a
  16-byte boundary; the reply is each pick's output row, in the request's order. A serving rank sees rows of
  numbers only, never tokens or the conversation.
- **Marks** (`Marks`) sum where exchanges spend their time on each end, decoded rows apart from longer ones; a serving rank takes
  them only when asked. The routing rank also keeps its last 65,536 answers one by one (`Answered`: step, layer, peer, rows, request and
  reply bytes, landed or copied, the time from sent to usable, and when), counting those it let go of, and counts how often each
  expert of a split layer was picked. Its report has both.
- **Start-up handshake.** Before any request, the routing rank and each serving rank agree on the model that each runs, as its family tells
  it (a config, or the spec it resolves to) or as a composed model's spec, on shared settings, the arithmetic that the experts' format
  carries (`QuantFormat::arithmetic`, such as rounding a product's input) and how the experts that both have are quantized (`agree`;
  weight bytes aren't compared). Ranks that all [trust each other](composition.md#builder) compare none of these. Each serving rank says which
  experts its folder describes, how they are quantized, and which it holds (`has`), in runs of numbers. The routing rank learns
  the tensors of those it lacks from the first rank that describes them (`described`), with their types and their quantization's
  numbers, and no names, as each rank's folder may have its own; it takes one only if its own config, or its call, doesn't say otherwise
  of it. Last it tells each rank its number and the placement (`tell`, `hear`); the serving ranks make their stores and their guessers
  for what they are given, at the same time, before they answer.
- **No rank needs every expert.** A rank's catalog is of the experts its folder describes, with gaps for the others, so an expert's
  number is the same on each. The routing rank's is of all, and an expert that no rank describes is refused, naming it; a layer that a
  checkpoint may lack is there if any rank has some of it. Two ranks may store an expert in different encodings of one quantization,
  and each runs its own copy.
- **A failure lets every rank go.** Whichever rank fails before the first request, and when, the routing rank stops every link made so
  far and returns that failure, so no serving rank waits out its patience. While ranks make their stores, it waits for all of them at
  once: the first that fails stops the others, though one that is loading ends that first.

## What provides experts

The pass owns a layer's experts: it numbers the picks, gives each to its target, runs target 0's part and adds every result up in the
model's order. What gets the other targets' shares run is a provider at work (`Provides`, in `rheon-parallel-expert`), which knows the
backend and nothing of the model. `Linked`, whose targets are ranks over links, is one; an outside crate can bring its own.

For the builder, a provider is what makes one (`ExpertProvider`):

| Provider | Its targets |
| ---- | ---- |
| `OwnDevice`, the default | The model's own device, target 0: alone it runs every expert, and in a pool it is one of those that do |
| `LinkedExperts::over(links)` | Other ranks |
| `LocalExperts::on(&device)`, with a store and, if wanted, a guesser of its own | Another device of the host. The model's own is refused |
| `ExpertPool::over(a).and(b).placed_by(rule)` | Those of several, in that order: devices, ranks, or one's own |
| A `Vec` of providers of one type | Theirs, in its order, for a program that learns how many there are only as it runs. It may be empty |

| Stage | The pass | The provider |
| ---- | ---- | ---- |
| `Dispatch` | Gives each pick to its target | – |
| `Exchange`, one a target | Makes the share (`Share`), and the buffer of its rows | `land` or `send`: what goes elsewhere leaves |
| `MoeLocal` | Runs target 0's part, with the engine's store and guesser | `run_here`: what a share has for the model's own device |
| `Combine` | One sum | `receive`: what the batch waits for |

- **Every share is sent before the model's device runs an expert** of the layer. A share has one row for each pick, in their order.
- **What was sent is claimed by somebody before `send` returns,** so a step that fails later leaves nothing for the next to find. The
  suites fail a step as a second share is sent, as work here is recorded, as rows are received and, where they land, as they are combined,
  and hold the next step's bytes to one rank's.
- **At most one share's rows land a combine.** The pass says which may, and refuses a second; the others are written into the step's
  rows, which are held to their length. That a row is its pick's, and that the batch waits for all of them, only the provider can keep.
- **The order rests on the pass.** `run_here` fills the buffer that the share's `Exchange` bound, which the plan doesn't say; a combine
  whose shares haven't run here fails.
- **A failure names its target,** by its number, as a rank's does.
- **It ends as links do:** told that nothing more comes (`stop`), or made to fail whoever waits (`abort`), then ended once the engine has
  let go of it (`finish`), all by one deadline.

### What a target offers

Before anything is assigned, each target says what it could run, the model's own device first. An `Offer` (`rheon-parallel-expert`) is plain
data:

| It says | From |
| ---- | ---- |
| The experts that it holds | What its store reads from (`MakeStore::has`) |
| Those of them that the model runs and it can't, each with why | Its backend, for every choice of weights that the model makes, and the experts' way of running |
| Its slots, if they are a fixed number | `MakeStore::slots`: those that any expert may use, whichever it will run |

- **What is unsaid isn't held to.** `StoredExperts::offer` makes the whole of one for a store on any backend. A host over a link tells what it
  holds, and all of its offer if it is asked for that (`parallel_expert::offered`); `LinkedExperts` asks for what it holds.
- **`HelperShare` and `ByUse` give an expert to those that can run it.** Where none can, to one that holds it, which then says why it can't.
- **`can_run`** is one function over offers, a placement and which experts the model runs. Every target has to hold what it is given, to be
  able to run what of it the model runs, and to have the slots for all that it runs of any one layer: one step may ask for them all and hold them
  at once. Over all layers it may be given more, and loads them as it runs.
- **An expert that the model doesn't run,** as of a layer that guesses where the model doesn't, needs a target that holds it, and nothing more.
- **In a pool every device says all of it,** the model's own too if it is in it, so what can't run is refused, with the device's name, before
  any store is made. Without a pool a target says only what it holds: a backend that can't run an expert is refused as its store is made, and
  a step that asks for more than a store has slots fails.
- **As many slots as a layer asks for are enough.** A layer asks once the one before it has run, and a batch lets go of its experts before it
  says that it has.

### Several devices of one host

- **A device beside the model's** has its backend, a queue, a store and a guesser of its own, on a thread that serves as a rank does, over a
  link in the process. Rows go to it and back through the host's memory, in whole steps' rows as to a rank. Its backend needs the experts'
  ops alone (`ExpertBackend`). It is opened beside the model's, once. `LocalExperts::on(&cores)` describes it, with a store and a guesser of its
  own. The model's device in a pool is `OwnDevice`, which has the store and the guesser that the engine is given:

  ```rust
  ExpertPool::over(OwnDevice)
      .and(LocalExperts::on(&cores).cached_in(EqualSlots::with_room(gib(8))))
      .placed_by(HelperShare::of(0.5))
  ```

- **The pool numbers targets** and gives each member its part of the placement in the member's own numbers, two members at a time (`And`), so
  that nothing is dispatched at run time. Members can't be pools, and a device is in one once.
- **The model's device may be left out.** Then it runs no expert, whatever its disks hold, and each needs another target. Who is given no
  expert, a rank too, makes no room for any.
- **The host's memory is counted once,** before any store takes its room (`MakeStore::size`): where the host says `memory_gib`, the stores of
  the devices that work in it, and the rows of a whole chunk, with as many picks as a device can get, on their way there and back, have to
  fit together. A check of more guesses than a chunk has rows isn't counted. Without it each store's own room is all there is.
- **A device's own memory is counted too,** where the device says how much of it may be used (`own_memory_gib`), in a pool or not: its store, the
  rows that it is sent and makes, and on the model's device what the host's others make for it. On a rank that serves over a link it is the
  store. The model itself, its parts elsewhere and what links keep aren't counted, in the host's memory either.
- **What a device beside the model's keeps outlasts the work there.** Its hold ends once nobody has its backend any more, neither its thread nor a
  read still under way: finishing waits for them a while, then fails, and the hold ends when they have (`Devices::outlast`).
- **Each store records in a file of its own,** or the build is refused.
- **Bytes** are those of whichever device ran an expert. On one kind of backend they are one device's; Metal's and the CPU's differ.

### A part of the model on another device

A model runs on one device, and a part of it may run on another beside it: a mixer, a feed, also the one beside routed experts, a token
part, the ends, together or either alone, or the join of a layer that guesses. `attention.on(&cores)` describes one, a value in the model's spec like any other:

```rust
type Mine = Composed<Elsewhere<Cpu, Attention>>;
layer.token_mixer(attention.clone().on(&cores), "self_attn").after("input_layernorm");

// Or in some layers only.
type Mixed = Composed<Either<Attention, Elsewhere<Cpu, Attention>>>;
layer.token_mixer(Or::Second(attention.clone().on(&cores)), "self_attn").after("input_layernorm");

// Feeds and token parts alike.
type Fed = Composed<Attention, Elsewhere<Cpu, Gated>>;
layer.feed(feed.clone().on(&cores), "mlp").after("post_attention_layernorm");

// The embedding in the host's memory, the head with the rest of the model.
type Split = Composed<Attention, Gated, Plain, Apart<Elsewhere<Cpu, Table>, Table>>;
spec.ends(table.clone().on(&cores).with_head(table));
```

**A `Crossing<B, C>`** (`rheon-elsewhere`) is the way from one device to another and back, and knows nothing of a model's parts. A call is told which
rows of which buffers go; what is recorded there on them; into which buffers it comes back; and what goes on here meanwhile. It records
all of that in the model's batch, or nothing.

| When | What happens |
| ---- | ---- |
| Recording | What goes is copied into buffers of the call's own. The work there is recorded in a batch of the crossing's queue on that device, and kept back. The model's batch [hands over](backends.md#what-every-backend-provides), records what goes on meanwhile, waits, and copies what came back to where it belongs |
| The model's batch gets there | The crossing's thread carries the rows over and commits the batch there |
| That batch has ended | The thread carries back what it made, and the model's batch goes on |
| Something before it failed | The batch there is dropped, never committed |
| Something there fails | The model's batch fails with the cause. A device that is lost there faults the engine as the model's own would |

- **It can't lock up.** Only what is ready moves, so steps may be recorded in one order and submitted in another, or never. The thread waits
  for nothing: the end of a batch there is one more job. And the queue there is the crossing's own, also on the model's device, so it is behind
  nobody's wait. A call within another goes by a crossing of its own, which loading sees to; by the same one it would wait for itself, and is refused. Who
  nests crossings by hand has to nest them in one order, as two that are each within the other's calls may wait for each other.
- **What comes back late harms nothing.** Batches behind one that failed may run while a call is still out. It writes only buffers of its
  own, which are copied after the wait: a batch that has failed never gets there.
- **Bytes go through the host's memory** (`ThroughHost`): read from one device, then written to the other. Another way is a `Carry`.
  From an Apple M4 Max's GPU to its cores and back, a row of 8 KiB takes about 0.2 ms and 512 of them about 1 ms
  ([record](../benchmarks/backends/crossings.md)).

**`Elsewhere<D, P>`** has piece `P` run whole on the device that `D` drives, its weights and states there. It is what the piece is:

| Piece | Goes there | Comes back |
| ---- | ---- | ---- |
| `TokenMixer` | Rows, and the values of the step that it reads | Rows, and the values that it writes |
| `Feed` | Rows | Rows |
| `TokenPart` | Streams, tokens, and rows of its tables that the host gathered | Streams |
| `TokenPart`, the ids of those rows | Tokens | Ids |
| `Embeds`, and `Ends`' embedding | Tokens | Rows |
| `Scores`, and `Ends`' head | The rows to score | Scores, a row of the vocabulary each |
| `DraftJoin` | What it is fed of the trunk's rows, and the next tokens' embeddings | The layer that guesses' streams |

The step is cut where it was, and its plan is the one it had. A piece that sends something else, such as a mixer its queries, keys and
values alone, is written over the same crossing (`examples/composed/tests/elsewhere.rs`).

- **Its state stays there** (`StateElsewhere`): checkpoints share it, going back and checks of guesses do what the piece's own state does, and it is
  published with the model's others, all or none. A checkpoint holds no device, so one that somebody still has keeps no engine from ending.
- **Layers that share a state** are on one device. A model where one isn't is refused, naming both layers and where each runs.
- **The builder opens each device that a piece names** (`Named::devices`), beside the model's and before experts are read, once, whoever else uses
  it: the same device may run experts for a pool, and is then opened for those.
- **Rows of tables that the host gathers** go to the model's device first (`TokenPart::finish`), and cross from there with the streams: a
  value of a step is a buffer of the model's device.
- **Two halves of ends** (`Apart<E, H>`) are an `Embeds` and a `Scores`, of one vocabulary, each of which loads its own table alone. Tied ones are
  a copy on each device; whether they are tied is decided as for a `Table`.
- **Rows to score are picked** on the model's device (`Ends::Picking`), before they cross, and tokens there or on the host, from the scores that
  came back. The other device needn't be able to pick.
- **How a part joins the stream** stays on the model's device, with its norm, also in a layer that guesses, whatever residual its join has
  (`JoinKind`, `LoadJoinShortcut`).
- **Ranks compare the piece,** not where it runs.
- **It takes no terms and has no backward,** so a model of it doesn't train, nor does a term file load for it, by types.
- **It ends before the devices do.** `Devices` ends what works on them first (`Works`), once nobody else has it and nothing is out.
- **Memory there isn't counted** against the host's `memory_gib`, as experts' stores are.

## Transport

`rheon-transport` is the portable contract: `Requests` (submit a tagged request with its reply size and an optional
deadline, then wait for the reply into a caller buffer, `stop` by a deadline) and `Serves` (next request, `reply`, `fail`). Both can `abort`, and say
whether the link is `lost`.
Every reply is waited for with a deadline. A link that was stopped still serves what was sent before, and takes no further request.
**`abort` ends a link at once, at both ends,** so that a rank that fails lets every other go without waiting for their deadlines:

- Whatever waits on the link, for a reply, a request or room, fails soon as on a lost link, and nothing more is sent or taken. One that
  shares its fate with others (a routed set's) ends them all, on every rank.
- Each end keeps the first reason that it hears of. The other end is told it where the transport can, which over a network it can't promise.
- A reply that was there already may still be waited for. So a rank that answers why it can't go on, then aborts, may be heard either way: as
  a refusal, or as a lost link.
- `lost` gives the reason without waiting. A link that has stopped in order isn't lost.

`rheon-transport`'s `testing` holds every link to this, whatever it is doing as it ends.

[`TransportError`](../../crates/rheon-core/src/error.rs) distinguishes a peer's rejection from a deadline, a stopped
link and permanent loss. Rejection text is opaque. In one process a late reply goes with its ticket. An idle
JACCL server can also time out without losing its channel. A JACCL reply timeout poisons its channel and ends the
links sharing its fate. A group deadline ends the group for every rank. Both return `DeadlineLost`.
Rank context carries the operation and original local error through upstream waits.

For ranks that all take part in the same operation it has another contract, `Group`: a rank knows its number and how many there
are, gives its bytes to a tagged gather and waits by a deadline for every rank's, in the ranks' order. A sum is made of a gather:
each rank adds the parts in `f32` in that order and rounds once, so every transport gives the same bytes. A group fails as one, for
good; only a gather that had every part outlasts a rank that leaves. How the ranks are connected, as a ring or a mesh, is the
transport's. A part given after its deadline ends the group, as does a wait that gets past its own. `inproc` has a group of any number of ranks; nothing but tests uses one yet.

| Where | Link |
| ---- | ---- |
| `rheon-transport`'s `inproc` module | Both ends in one process, copying bytes. Parallelism tests run on it, on the CPU backend, with any rank count. Dropping the serving end fails waiting requests |
| `rheon-transport-jaccl` | Two ranks on two hosts over `jaccl-rs` channels on Thunderbolt RDMA; rheon owns no verbs code. Either end takes messages of up to 256 MiB. One channel for everything and, if asked for, one with small slots for decoded rows' requests and replies. The channel for everything copies bytes once each way; the small one, connected without copies (`Link::connect_zero_copy`), sends requests from registered memory, lands replies in pinned memory where the device reads them, and reads requests where they landed; the serving rank's replies are still copied into their send slots, as is an exchange that doesn't fit a small slot. If one channel stops, the other is aborted, so a ticket fails rather than waits. Its `fake` feature runs on `jaccl-rs`'s in-process transport, for tests without RDMA. The builder makes direct links with `CopiedRdma` or `ThunderboltRdma`. Over [a routed set](#over-a-routed-set), ranks of a sparse graph of any size, on Apple silicon and Linux |

### Without copies

The small channel of a link made by `Link::connect_zero_copy`, behind contracts that any link and backend may have: `Pins` (a
backend's memory that another device may use too), `Lands` and `ServesInPlace` (a link whose messages stay where they landed), and
`MoeCombinePlaced` (a combine that reads a part from such memory).

- **Where a reply lands isn't known before it does:** a send fills the oldest receive posted. So the combine is encoded ahead and
  reads the reply's place from a word that the host writes once it is in and checked; only then does the batch go on.
- **One reply lands a combine.** Other peers' are copied, and so is what finds no credit or no free part to send from.
- **The small channel carries only requests whose reply lands,** so that every reply in the arena has a credit: 32 receive slots, 30
  credits, one slot left for the stop. A reply of two slots goes on the large channel, copied.
- **A slot is posted again** once every batch that reads it has resolved (`Batch::keep`), also when one fails. A reply to land that
  nobody claims stops the whole link, as it would hold its slot for good.
- **Registered memory is written only through its registered part,** as `jaccl-rs` asks. It doesn't say how a GPU may borrow one, so
  the serving rank's replies are copied into their send slots.

Slots are sized in frames of 4 KiB; the presets have 5 for a request and 9 for a reply, which hold two rows and up to 4 picks of
GLM-5.3-Flash's. An exchange of an 8 KiB request and a 36 KiB reply took 14.5 µs without copies and 20.8 with
([measured](../benchmarks/two-hosts/an-exchange.md)), and decoding on two hosts about 1 ms a token less, within what runs vary by
([measured](../benchmarks/two-hosts/split-over-two-hosts.md#without-copies-against-copied)).

### Over a routed set

`rheon-transport-jaccl`'s `Routed` is one rank's `jaccl-rs` routed channel set: each rank opens queue pairs only to its physical
neighbours (the device matrix), and one polling thread per rank, its router, forwards what passes through. Who talks to whom is given
apart from the graph: a rank's logical peers, in the order the caller numbers them. Every rank of the graph connects, with peers or
none; a rank with none only forwards (`Set::relay`).

- **A link per logical peer** (`Set::link`, once each), behind the same `Requests` and `Serves` as the two-host link and the same
  code: a routed link holds its peer's channel in the shared set rather than its own. It copies, and has one channel: slots of 17
  frames by default hold a decoded row's request and reply in one segment, and every hop keeps 32 slots posted; larger messages are
  segmented.
- **One failure domain.** An abort, a reply's deadline that passes, or a link or set dropped unclosed fails every link of the set on
  every rank. A physical message lost on a forwarded hop fails at its wait's deadline: `jaccl-rs` doesn't detect it there.
- **Closing.** The set closes, collectively, once its handle and every link taken from it are closed, by one deadline.
- **In the builder,** a rank's ends of its routed links share its set; a rank ends by one shutdown deadline (60 s) for stopping its
  links, waiting for their holders and closing them, and a rank that fails aborts its links first, over any link: the routing rank when it
  gives up, when its handshake fails or when its run failed (the program tells `finish` so), and a serving rank whose loop failed. A rank
  that serves then ends with the routing rank's reason. Over a routed set that ends every rank at once. A rank that
  only forwards ends when every rank has closed, or with the first fault.
- **Measured at start,** if every rank asks: each pair of logical peers, in one order on every rank, the lower rank asking first,
  round trips of a small message and the rate of a large one over the path the set chose. They price paths, not edges, and are data
  that nothing reads yet.
- **On hosts,** a routing rank and three serving ranks on four hosts of both platforms, one reached through another, were asked exactly
  as their routes say, both ends agreeing byte for byte, on the CPU or with the Macs on Metal, with ordinary or mapped Linux buffers and
  with ranks renumbered ([record](../benchmarks/routed-hosts/every-byte-on-four-hosts.md)); the CPU backend's experts give different
  bits on Linux and macOS, and Metal's differ from the CPU's.

## Hosts and networks

In `rheon-cluster` each host says what is in it and what its own ports lead to, as values in code or in plain data
([an example of both](../../crates/rheon-cluster/README.md#how-it-is-used)). One function puts hosts together: nobody writes down how
they are cabled as a whole. It says nothing of models or of who does what. An engine is built on one of its
host's devices ([the builder](composition.md#builder)). Hosts [join a leader](#joining-a-leader) and
[connect their networks](#connecting-networks), and an [engine](#an-engine-over-several-hosts) runs over them.

| Term | Meaning |
| ---- | ---- |
| Host | A computer: its memory, devices, controllers, ports and disks |
| Device | What computes: a GPU, or a host's cores. It works in its host's memory or has its own, whatever drives it |
| Leader | The host whose ports are followed first, and whose kinds of network are used |
| Port | Where a cable is plugged in. It says what that leads to, may be on a controller, and offers interfaces, each with what opens it: an RDMA device, an address |
| Cable, switch | Two ports that lead to each other. All ports that lead to one switch are joined |
| Link | Two ports that can talk: a cable's, or any two at a switch, of two hosts |
| Network | Hosts that one transport connects, over cables or, in one machine, without. A host may be on several |
| Lane | What messages queue for: one direction of a port, or what several ports share, such as a controller or a switch |
| Path | From one host to another inside a network: stages in order, each the lanes used at the same time, then a delay |
| Pair | Two hosts that a network leads between, both ways |
| Ways | Directions over the pairs, from one host, for messages of one size |
| Leg | One host asking another over a pair |
| Route | Legs one after another. The hosts between them relay |
| Profile | What any of it costs, by the same names. It may be empty |

- **Each host says what it is and what its ports lead to.** Its description is the same in a file, in what it is to tell another host and
  in a plan for hosts nobody has. Another host is only named. In code things are values: devices and ports are made from their host and
  belong to it, and a port leads to one thing. A host read from a file is a value too (`Host::described`), whose devices are had by what drives
  them (`driven`), which has to be what the file means.
- **Hardware provides its own names in code.** A device is named after its driver, and its GPU if the driver can drive several: `metal`, `cuda0`,
  `vulkan-integrated` (`Driver::label`). A port is named after its first interface: `rdma_en5` (`NetworkInterface::label`). A disk is named after its mount point.
  `named` replaces the name. The types only allow it before a device's memory is chosen and before a port leads anywhere, so a name can't
  change once something uses it. In a file, the names are the keys.
- **Names matter beyond reports.** Another host's program refers to a device by its name, profiles and placement settings refer to hardware by
  name, and hosts and networks are ordered by the names of ports. Two devices of one host with the same name are an error, as are two of its ports or disks. One GPU can be two devices, for
  example to use it through two backends. Each then has its own memory budget.
- **A GPU is chosen by its number, its kind or its UUID** (`GpuChoice` in `rheon-devices`): `Cuda::ordinal(0)`, `Vulkan::integrated()`,
  `Cuda::uuid(uuid)`. Numbers are the driver's own and can change. The UUID is the same in CUDA and Vulkan. The GPU is found when the device is
  opened. If no GPU matches, or several do, that fails with `DevicesError::NotFound` or `DevicesError::Ambiguous`, which contain the GPUs that
  were found. An engine's or a worker's builder returns it as `BuildError::Device`.
- **A cable is two ends that agree.** Ends that name a port (`to = { host = "tower", port = "left" }`) are matched first, and one is
  enough. Then those that name only a host, where one such port is left on each side. All else is refused, naming both: several cables of
  which nothing says which is which, no way back, ends that disagree.
- **Networks are found.** A link gets, for each interface that both its ports offer, the first kind in the leader's order that uses it and
  that both hosts can connect; so one cable may carry several, such as RDMA and TCP beside each other, which share its lanes. A port that
  leads somewhere and gets none is refused. A kind makes a network of each link, or of all that hang together. On one network two hosts
  are joined once: of the links between two hosts, in the order of their ends, the first is for the first round of networks, the second
  for the second, and those of a round that hang together are one.
- **A port may say otherwise,** `network` and `kind` beside what opens an interface, as the other end of the cable does. All links that say
  one network are one. Those are formed before the others are counted.
- **A network is called** as its ports say, or by its kind and the first end of its first link, `jaccl-routed:desk.left`; by both ends
  where several begin there. Kinds without ports join all hosts that can connect them, and are called as the kind is.
- **Order never depends on who comes first.** Hosts: the leader's, then breadth first, from each by its ports' names, at a switch by hosts'
  names, then who is left by name. A network's hosts are in that order. Networks: by their first links, then by kind and name, those
  without ports last.
- **Whom to wait for** is a function of the same data: whom the leader's ports lead to and whom it names itself, then whom those lead to
  that are there. It tells who named each, and who is there that nobody needs. A switch isn't waited for.
- **A network's kind says its paths** (`NetworkKind`), what it uses of a port, and how many requests under way and how large a message a
  leg is held to. A transport's crate gives its kinds: `jaccl-routed` takes the fewest cables, as `jaccl-rs` does whatever their speeds,
  and `jaccl-pair` is the two-host link. After resolving nothing asks what kind a network is.
- **Costs are apart from what they are of.** A profile is to be measured; written by hand it makes hardware up, to plan and to test. An
  hour's measurement changes no description.
- **Ways lead away from who asks.** From one host, others are ordered by how soon a request and a reply as large get there and back,
  each way at its own rate, with what forwarding costs (Dijkstra's algorithm; ties by the hosts' order). A pair
  of hosts that are reached is a leg from the sooner to the later. So no route can loop, and every host that can be reached at all is
  reached, whatever the costs. Any host may be asked for its ways. They hold directions and prices, not connections.
- **Routes come one at a time,** the cheapest first by the same price, as there may be too many to list. Two legs through a host can beat
  the one leg that a transport would take over a slow cable.
- **Without costs there are ways all the same.** If ordering the hosts needs one that is missing, all goes by the number of legs, and the
  missing cost is named. A lane without a rate limits nothing.
- **What this doesn't show:** forwarding for one host's ways can't go round, but that several uses of one host, device or link go on
  beside each other is for whoever combines them to show.
- **Disks** say where they are mounted, so that what is read from a folder is known to be read from one of them.

## Joining a leader

`rheon_cluster::join` brings hosts together over plain TCP, before there is any network between them. It is for telling, not for data, and
knows nothing of what is told.

- **Each host says what it is.** A leader listens, and every other host joins with its description, what else it says of itself, and the port
  where others meet it. Whom the leader waits for is `Topology::gathered`'s: those that its ports lead to, that it names, and that these lead
  to. One that comes early waits. One that never comes is named, with the port that leads there. Once all are there the set is closed: one
  that nobody needs, a second of a name, or one that comes too late is told so.
- **A start has a number,** 64 random bits. It tells what belongs to this start from what belongs to another, never which came first.
- **Two hosts meet by name.** Both ask for a stream by the network, each other and a name, and get the ends of one connection, once each knows
  that the other expects it. The one that comes first among the start's hosts is met where it listens, so the leader has one address, and two
  others need it only to learn where the other is. Somebody from another start, or whom nobody asks for, is refused.
- **Both ends of a joining connection say that they are there,** every second, on a thread of its own each, whatever else a host does: it may
  load a model for minutes. One that has said nothing for ten seconds is lost.
- **A start is lost to all at once.** The first failure that a host sees or hears of stays, ends whatever waits there, and is told on: the
  leader tells every other host. So all hear which host failed and why, as far as they can be reached: two that are cut off from each other
  may have seen different failures first, and one that is held up for half a second as it is told hears only that its connection has
  ended. One that had ended in order before isn't told.
- **It ends in order** once each side of every connection has said that it is done. Until then an end that comes otherwise is a failure.
- **Until a start begins, a leader that goes or gives up is waited for again.** From then on it is up to whoever joined.
- **A host that joins is stopped from another thread** (`Join::start_while`, `Stopping`, `Stopper`): its wait ends, or the start that it is in is
  lost, whose hosts hear that it was stopped. An address that is being dialled, five seconds at most, and a name that is being looked up
  aren't let go of before.

## Connecting networks

`rheon::builder::network` connects the networks between hosts that have joined, and gives each host its links.

- **Which networks** follows from who asks whom (`Wiring::of`): those that some leg goes over, in the order of the resolved hosts. All hosts
  are told the same: each network's kind, its hosts, which ports join them, and who talks to whom. A host opens only its own ports. One that
  talks to nobody over a network passes on what others say, and needs no device if that holds for all of them.
- **A kind connects itself** (`Connects`, and `ConnectsOn<B>` for links of a backend), tuned as its value was told to. It sets up over streams between the network's hosts,
  so nothing but the leader's address is ever given. What its hosts have to have in common, its first host says to the others over such a
  stream, rather than that they compare it: a routed set's coordinator, number and whether it is measured, a pair's slots. Several kinds are
  one, as a tuple, whose links are of a sum of theirs (`Either`).
- **An engine and a worker take these links as they are,** of whichever kinds: `LinkedExperts::over(links)`, `run_over(link)`. Each exchanges as
  its own kind does (`AsItsKind`), so in one engine replies land over a pair and are copied over a routed set.
- **A link is held to the largest message that its network carries** (`Limited`), at both ends, as its kind says it and every host is told. A
  request that is larger, or whose reply is, fails before that is sent, naming the network. It fails its step alone.
- **Networks are connected one after another,** in one order on every host, each before the next begins. So hosts of different networks can't
  wait for each other in a ring. They close in the same order: a link that is closed goes back to its network.
- **A start and its networks have one owner on a host** (`Networks`), and are lost together. A start that is lost aborts every network; a
  network that is lost loses the start, on every host, with its name and why. The first failure that a host sees or hears of is the one it
  gives.
- **A host can give up at any point,** also while it connects, from another thread. A call into a transport that can't be interrupted is
  waited for 5 s after it should have ended. Then it is left behind, and the network is named as one that can't be let go of, as is one
  whose links are still held: such a host can't go on to another start.
- **Hosts reach each other over IP at one address each,** the one at which they met, as for joining. The first host of a routed set is reached
  so too, over IPv4, as `jaccl-rs` reads its address, and reaches itself where the network's second host met it. It listens there alone if
  all of them met it there, else at every address: on macOS another program can then take the set's port at one of them.

## An engine over several hosts

The host that runs the model leads. Others join it, each a [worker](#workers), and a device of theirs provides experts as one of its own does:

```rust
let desk = Host::local("desk").memory_gib(40);
let gpu = desk.device(Metal::new()).host_memory();
let shelf = Host::remote("shelf");
let other = shelf.device("metal");
desk.port(Rdma::device("rdma_en5")).leads_to(&shelf);

let mut ready = Engine::for_model::<M>()
    .with_tensors(tensors.stored_as::<Affine>())
    .on(&gpu)
    .with_experts(|experts| {
        experts
            .cached_in(EqualSlots::with_room(gib(30)))
            .provided_by(ExpertPool::over(OwnDevice).and(&other).placed_by(HelperShare::of(0.5)))
    })
    .connecting(JacclRouted::new())
    .joined_at(Listen::tcp("0.0.0.0:7000"))
    .build()?;
```

| | The leader | A worker |
| ---- | ---- | ---- |
| 1 | Opens its devices, and reads its model's files | Sees that its devices open, and reads what its services keep |
| 2 | Waits for the hosts that its ports lead to and that are asked for something | Joins, and says which services it gives on which devices |
| 3 | Finds the networks, holds each host to what is asked of it, and tells every host which networks it connects, what is asked of whom and how long a step can be | Hears it, and opens the devices that something is asked of |
| 4 | Connects its networks | The same |
| 5 | Agrees with each worker on the model, and hears what it could run | Answers |
| 6 | Assigns the experts, and holds the assignment to what each target can run, its networks carry and its memory has room for | – |
| 7 | Makes its store and the engine, then tells the workers what each runs | Holds that to its memory, and makes its store |

- **What a provider asks of other hosts** it says itself (`ExpertProvider::asks`): a service, by its name, on a device. A provider whose model's
  experts are `JoinedExperts` is given the link to each. A `RemoteDevice` is one such. Others know nothing of a cluster, and run in such an
  engine as they are.
- **The provider that was chosen is wrapped in one that owns the start** (`Leads`), so there is one way to build an engine.
- **A device goes by its host's name and its own,** `shelf.gpu`, in the engine's report, which also says its network and the experts that it
  runs, and in what fails.
- **A device is asked over one network,** the first that has both hosts and can carry the longest step. If several cables connect the two hosts, the
  leader can [choose the port](#choosing-a-port) for each device. Devices of one host on the same network [share a link](#a-link-that-several-share).
  A host between two others in a routed set passes on what they say.
- **A host's memory has to have room** for its stores, the longest step's rows, their copies on the way and what its networks keep, on the
  leader and on each worker. What networks keep is known once they are connected.
- **Workers load at the same time,** and one that fails lets the others go.
- **It ends on every host.** `finish` closes the links, then tells each host that the start ends. Each closes its networks. A worker saves
  what its store recorded and ends its device before it says that it is done, so the leader's `finish` fails if that did. A failure anywhere
  ends the start on every host, and each says the first that it saw.
- **The leader's report has its workers'.** Once its device has ended, a worker that was asked says what its service did (`Service::report`), then
  that it is done. The engine's report has it as `served`, beside what the leader counted of that device. What was counted of a link that devices
  share is of all that went over it, and each of them says so (`link_shared_by`). The leader waits for a worker's report as for the
  end: a host that goes, or is done, without saying it fails `finish`, which names that host.
- **How long it waits:** 5 minutes for hosts to join (`with_join_limit`), and as long for networks (`with_connect_limit`, on a worker too). A worker waits for a leader for as
  long as it takes.
- **A host takes part in one start at a time.**
- **In the program** each host has a [file](../../crates/rheon-cli/README.md#several-devices-and-hosts) that says what it is and does.

## Workers

A host that works for another is a `Worker` (`rheon::builder::worker`), with a `Service` on one of its devices, or [several](#several-services). Its part in one start of a leader's
engine is a **session**, from when that engine is built until it finishes or fails, whatever number of prompts it answers. A worker that is
started goes from one session to the next, so whoever leads can be started again without it:

```rust
let experts = ServedExperts::of_model::<M>(tensors.stored_as::<Affine>())
    .cached_in(EqualSlots::with_room(gib(30)));
let worker = Worker::on(&shelf)
    .connecting(JacclRouted::new())
    .serving(&gpu, experts)
    .on_session_ended(|ended| match ended {
        SessionEnded::Served(did) => println!("{} requests", did.answered),
        SessionEnded::Unasked => println!("nothing was asked of it"),
        SessionEnded::Refused(why) | SessionEnded::Lost(why) => eprintln!("{why}"),
    })
    .start(Join::to("192.168.1.10:7000"))?;
worker.wait()?;
```

`run_once(join)` takes part in one session, on the caller's thread, and gives what the service did: `None` if nothing was asked of it. A worker
without a service needs no device: it is for a host that messages only pass through. Over a link that it is given a worker needs no leader:

```rust
let served = Worker::on(&shelf)
    .serving(&gpu, experts)
    .run_over(link)?;
```

- **`ServedExperts`** runs a model's experts for the host that runs the model: a family's (`of_model`) or one composed in code (`of_spec`), its
  store and its guesser chosen as an engine's are. It hears which experts it runs, and only then makes its store.
- **A service keeps some things and begins the others.** It prepares what it keeps for
  every session: a model's files and their catalog, nothing of the device. What works on the device it begins once it is asked and has its
  link: a store, a guesser, a queue. So what makes a store or a guesser is `Clone`.
- **A service that fails aborts its link first,** also as it begins, so that whoever asks hears it at once. The link closes, then the service lets
  go of what it began (an expert store saves its recording), then the device is ended. The service's own failure is told before any of these.
- **What is wrong on this host fails `start`:** its device, files that don't open, also those that a store will read from. All else is
  a session's end.
- **Between sessions a worker holds no device, store or network.** So no GPU is kept awake for a leader that may come tomorrow, and each session
  loads what it runs anew. A file that is written while it runs, a recording or a device's timings, is the last session's.
- **It goes on after any session,** whoever's failure ended it: a leader that brought another model may be followed by one with the right one. A
  leader that wants nothing of this host is asked again each second, and its refusal told once.
- **It can't go on if something is still held:** a network, or a device that is still used five seconds after its session. That session's own end is
  told, and then `wait` and `stop` fail with what is held. Something may still be at work there, so its program is to be started again.
- **It is stopped** by its handle (`stop`, or as that goes) or from another thread (`stopper`). A session that it is in is lost, and the leader's
  engine fails, naming this host. What goes on between hosts ends soon; what goes on in this one, such as a store that loads, is waited for, without
  a deadline.
- **The device is one of the worker's own host,** not of another by the same name.
- **A service of one's own** implements `Service<B>` for the backends that it runs on, and `report` if its leader's report is to have what it did.

### Several services

A host with two GPUs, of whatever backends, serves from both. `serving` is said for each:

```rust
let worker = Worker::on(&tower)
    .connecting(JacclRouted::new())
    .serving(&nvidia, experts(6))
    .serving(&arc, experts(16))
    .on_session_ended(|ended| {
        if let SessionEnded::Served(did) = ended {
            did.iter().for_each(|did| println!("{}: {}", did.name, did.report));
        }
    })
    .start(Join::to("192.168.1.10:7000"))?;
```

To the leader they are devices like any other: `ExpertPool::over(OwnDevice).and(&nvidia).and(&arc)`. A program that learns as it runs how many there are
gives a list (`serving_each`).

- **Those that a session asks run at the same time,** each on a thread of its own with its device's backend, queue, store and guesser. The
  others' devices stay closed. One that is asked alone over a network has the link to itself, as a worker's only service has.
- **A device may give several services,** of different names. It is opened once.
- **What a session gives is a list,** of what each did (`ServiceDid`), in the order in which they were given. A worker's only service gives what
  its own type says.
- **They are held to the host's memory together:** a service says what it is about to take (`ServiceDevice::holds`), which is added to
  what the others have said. That has room for one request under way for each service. A step that failed half-way can leave another.
- **One that fails, or panics, ends the session for all,** and so the leader's engine. The worker says which it was, by its device and its name.
  The leader hears that too, or that a request was dropped, if that comes first.
- **Each service's backend has to connect the worker's networks,** as any may be asked alone. A link's memory is of the first one's that is asked over it.

### Choosing a port

If several cables connect the leader's host with another, each cable is a network of its own. `through` chooses the port that requests to a device
leave the leader's host by, so that two devices can have a link each:

```rust
let left = desk.port(Rdma::device("rdma_en5")).leads_to(tower.port("tbuc-0-1_1"));
let right = desk.port(Rdma::device("rdma_en6")).leads_to(tower.port("tbuc-0-3_1"));

let nvidia = tower.device("cuda0").through(&left);
let arc = tower.device("vulkan0").through(&right);
```

- **A device with a port** uses the first network that starts at that port, reaches its host and can carry the longest step. If there is none, the
  build fails and names the ports that lead to the device, or the size that the network can carry. The transport chooses the path inside a network: a routed set takes the fewest cables.
- **A device without a port** prefers networks that weren't chosen by port for another device of its host. All such devices use the same one.
- **A port isn't reserved.** Devices on the same network share a link, whether or not a port was chosen. The report shows this (`link_shared_by`).
- **The worker needs no setting.** The leader tells every host over which network each service is asked. Services are numbered on each link in that
  order.
- **A worker connects each network for the backend of the first service on it.** Links for different backends have different types, so the threads
  that use a link own it. They start as soon as its network is connected, and wait until all networks are connected and fit the host's memory
  together.
- **If one network fails, the others are let go of in order:** the cause is recorded, every network is aborted, the waiting threads drop their links,
  and only then are the networks closed. The worker can then start another session.

### A link that several share

- **Whom a request is for is in its tag:** the upper 16 bits are its number on the link, in the order in which the leader asks over it, which it
  tells every host before networks connect. The other 48 are the request's own. So no message grows, a reply lands where it would, and a link
  that one service has alone, whose number is 0, carries what it would if nothing could be shared.
- **At the leader** each device has its own end (`Among`). The link is stopped once all of these have, closed by the last, and lost for all.
- **At the worker** one thread takes requests and hands each to its service's queue (`Shares`). The service copies its rows from where they landed
  and replies over the link itself (`Mine`). Queues have no bound: they hold what the link lets be under way. So a slow service holds up another
  only once it has all the link's room.
- **Nothing waits in a ring.** Whoever sends may wait for room, which comes back as a reply is claimed. Each device's replies are claimed by a
  thread of its own, whatever others wait for, so sending waits only for a service to answer.
- **What a link has to promise for that,** beside being `Sync`: of several threads that send, claim, take and reply at once, none keeps another from
  going on. One that waits for room, or for the next request, holds nothing that claiming or replying needs.

## Not built

Constraints the design leaves room for, not current behaviour:

- **Placement over a cluster by simulated time,** and routes over several networks
  ([#484](https://github.com/cylewitruk/rheon/issues/484)). Until then a rule assigns experts, and each device is asked over the first network that fits, or the one that starts at the port chosen for it.
- **A worker that keeps what it loaded** from one session to the next, for a leader that has it run the same experts.
- **One failure domain per group.** A link fault or an expired deadline aborts every rank's jobs; a local error lets
  in-flight exchanges finish; buffers are freed only once nothing can still write them; recovery is a coordinated restart.
- **Data parallelism by sequence** is a separate pass: each rank runs whole steps for its own sequences, with routed
  experts still expert-parallel where that pass is also present.
