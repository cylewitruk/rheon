# Cluster

## Placement

- **`Placement`** (`rheon-parallel-expert`) names the rank that routes and, by layer, the rank that runs each expert;
  an unlisted expert runs where the routing is. It is given explicitly (`Placement::new`, or `by_rule` from a function
  of the expert key).
- **What assigns experts is a part** the builder takes (`rheon::builder::placement::AssignExperts`): given the catalog and what
  each rank holds, as that rank says, it names an owner for every expert. `HelperShare` keeps on the routing rank what it holds
  but for a share, and spreads the rest over the ranks that hold it, evenly or by `placement.weights`. `ByUse`, which the program
  takes, first gives the experts that a recorded run picked, the most picked first (`placement.uses`, from its report), to the first ranks
  that hold them and have room (`placement.rooms`, a number of experts for each rank), and the rest as `HelperShare` does; without a
  recording it is `HelperShare`. A placement says who runs an expert, not that it stays in memory. An expert given to a rank that lacks it is refused on the routing
  rank, and a serving rank checks what it is given too.
- **The builder links any number of ranks.** `routing_over` takes what makes one link, or a list of them, whose ranks are numbered in
  its order from 1. Over a two-host RDMA link a rank reaches one other; over a routed set (`RoutedRdma`), one value per logical peer,
  sharing the rank's set, which the first that the builder makes connects.
- **Nothing assumes two ranks.** Tests run 2, 3 and 4 ranks emulated in one process, with several placement rules, and
  require the single rank's tokens. Each rank has its own store and rule of what to keep: expert-cache budgets are
  what each host has left after its resident share, so they are usually unequal.

## Expert parallelism

- **A plan pass.** `ExpertParallel` rewrites each `Moe` whose experts span ranks into `Dispatch` → `MoeLocal` ∥
  `Exchange` per peer → `Combine` in the route's order, so model crates know nothing of it. A layer whose experts are
  all local stays one block. The split plan gives the same bytes as the single-rank plan.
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
- **Start-up handshake.** Before any request, the routing rank and each serving rank agree on the parsed model configuration, shared
  settings, the arithmetic that the experts' format carries (`QuantFormat::arithmetic`, such as rounding a product's input) and how the
  experts that both have are quantized (`agree`; weight bytes aren't compared). Each serving rank says which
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

## Transport

`rheon-transport` is the portable contract: `Requests` (submit a tagged request with its reply size and an optional
deadline, then wait for the reply into a caller buffer, `stop` by a deadline, `abort`) and `Serves` (next request, `reply`, `fail`).
Every reply is waited for with a deadline. A link that was stopped still serves what was sent before, and takes no further request.
`abort` ends a link at once: one that shares its fate with others (a routed set's) fails them all, on every rank, so that a rank that
fails can let every other go without waiting for their deadlines.

For ranks that all take part in the same operation it has another contract, `Group`: a rank knows its number and how many there
are, gives its bytes to a tagged gather and waits by a deadline for every rank's, in the ranks' order. A sum is made of a gather:
each rank adds the parts in `f32` in that order and rounds once, so every transport gives the same bytes. A group fails as one, for
good; only a gather that had every part outlasts a rank that leaves. How the ranks are connected, as a ring or a mesh, is the
transport's. A part given after its deadline ends the group, as does a wait that gets past its own. `inproc` has a group of any number of ranks; nothing but tests uses one yet.

| Where | Link |
| ---- | ---- |
| `rheon-transport`'s `inproc` module | Both ends in one process over channels, copying bytes. Parallelism tests run on it, on the CPU backend, with any rank count. Dropping the serving end fails waiting requests |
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
  links, waiting for their holders and closing them, and a rank that fails aborts its links first: the routing rank when it gives up,
  when its handshake fails or when its run failed (the program tells `finish` so), and a serving rank whose loop failed. Over a routed
  set that ends every rank at once. A rank that
  only forwards ends when every rank has closed, or with the first fault.
- **Measured at start,** if every rank asks: each pair of logical peers, in one order on every rank, the lower rank asking first,
  round trips of a small message and the rate of a large one over the path the set chose. They price paths, not edges, and are data
  that nothing reads yet.
- **On hosts,** a routing rank and three serving ranks on four hosts of both platforms, one reached through another, were asked exactly
  as their routes say, both ends agreeing byte for byte, on the CPU or with the Macs on Metal, with ordinary or mapped Linux buffers and
  with ranks renumbered ([record](../benchmarks/routed-hosts/every-byte-on-four-hosts.md)); the CPU backend's experts give different
  bits on Linux and macOS, and Metal's differ from the CPU's.

## A topology

`rheon-topology` describes hosts, the ranks on them, the networks between ranks and who does what, in a file or in code, the same for
every rank ([an example](../../crates/rheon-topology/README.md#how-it-is-used)). Nothing builds an engine from it yet.

| Term | Meaning |
| ---- | ---- |
| Host | Memory, devices, disks, and what forwarding a message costs there |
| Device | What computes: a GPU, or a host's cores. It works in its host's memory or has its own |
| Rank | A process on a host, using one of its devices or several |
| Group | Ranks that act as one. The first receives whole requests for it and sends the group's own |
| Endpoint | A rank or a group. Several may have the same receiving rank |
| Role | What is done, by which endpoints, and which roles ask for it |
| Network | Ranks that reach each other by one transport, of one kind. A rank may be on several |
| Lane | What messages queue for: one direction of a link, a rank's port, or what several links share, such as a controller |
| Path | From one rank to another inside a network: stages in order, each the lanes used at the same time, then a delay |
| Pair | Two ranks that a network leads between, both ways |
| Ways | Directions over the pairs, from one rank, for messages of one size |
| Leg | One rank asking another over a pair |
| Route | Legs one after another. The ranks between them relay |

- **It says who may do what, not who owns what.** A role lists the endpoints that may run experts, or hold keys, or have a stage's
  layers; a placement or a plan says which. All of them are known before anything is assigned, and numbered by their role whoever
  asks, so work can move to another without a new route for its requests.
- **Names of work are passed on.** What a role `runs`, how a group is `split` and which `backend` drives a device are names that whoever
  does it gives. What builds an engine refuses one it doesn't know.
- **A network's kind says its paths** (`Kind`), and how many requests under way and how large a message a leg is held to. A
  transport's crate gives its kinds: `jaccl-routed` takes the fewest cables, as `jaccl-rs` does whatever their speeds, and
  `jaccl-pair` is the two-host link. `direct` never goes through a third rank. A program names the kinds it knows when it resolves
  the file, and nothing after that asks what kind a network is.
- **Ways lead away from who asks.** From one rank, others are ordered by how soon a request and a reply as large get there and back,
  each way at its own rate, with what forwarding costs (Dijkstra's algorithm; ties by the file's order). A pair of ranks that are
  reached is a leg from the sooner to the later. So no route can loop, and every rank that can be reached at all is reached,
  whatever the costs. Any rank may be asked for its ways: each that asks for a role, by the role's `message_kib`, and those of a
  group for what they send each other. Ways hold directions and prices, not connections.
- **Routes come one at a time,** the cheapest first by the same price, as a dense topology has too many to list. Two legs through a
  rank can beat the one leg that a transport would take over a slow cable.
- **What can't wait for itself.** Roles that would ask each other in a ring are refused, and forwarding for one rank's ways can't go
  round. That several uses of one rank, device or link go on beside each other is for whoever combines them to show.
- **Costs may be left out.** If ordering the ranks needs one that is missing, all goes by the number of legs, and the missing cost is
  named.
- **A rank's settings** are in it, as a layer over its model's preset and under the command line's, so that a preset has no host's
  numbers.

What it can say, whether or not anything runs it. Only the first is run today, and not from a topology:

| Split | Issue | Groups | Roles, and who asks (←) |
| ---- | ---- | ---- | ---- |
| Experts on several ranks | today, [#457](https://github.com/cylewitruk/rheon/issues/457) | – | model on b; experts on b, c, d ← model |
| Experts on sub-clusters | composition | cd, ef: tensor | model on b; experts on b, cd, ef ← model |
| Two devices of a host, a job each | [#454](https://github.com/cylewitruk/rheon/issues/454) | – | A rank for each device, in the role it is for |
| Two devices behind one rank | [#456](https://github.com/cylewitruk/rheon/issues/456) | – | experts on p, which uses both. Which runs what is its own business |
| Dense products shared, experts beside them | [#461](https://github.com/cylewitruk/rheon/issues/461), [#462](https://github.com/cylewitruk/rheon/issues/462) | ab: tensor | model on ab; experts on b, c ← model |
| The draft layer elsewhere, experts shared | [#460](https://github.com/cylewitruk/rheon/issues/460) | – | model on a; draft on d ← model; experts on a, b, c ← model, draft |
| Drafts made ahead by another model | [#463](https://github.com/cylewitruk/rheon/issues/463) | – | model on a; drafts on d ← model, the other model in the role's settings |
| Attention over parts of the keys and values | [#464](https://github.com/cylewitruk/rheon/issues/464) | – | model on a; keys on c, d ← model |
| Layers in stages, each a group or not | [#465](https://github.com/cylewitruk/rheon/issues/465) | ab, cd: tensor | model on ab; layers on cd ← model; experts on e, f ← model, layers |
| Copies of such a pipeline | composition | ab, cd, ef, gh | first-1 on ab, last-1 on cd ← first-1; first-2 on ef, last-2 on gh ← first-2 |
| Several conversations' leads | [#162](https://github.com/cylewitruk/rheon/issues/162) | – | model on a, b; experts on a, b, c ← model |
| Prompts read apart | [#162](https://github.com/cylewitruk/rheon/issues/162) | – | model on b; prompts on a ← model |
| Weights from a peer's memory or a cache there | [#455](https://github.com/cylewitruk/rheon/issues/455), [#459](https://github.com/cylewitruk/rheon/issues/459) | – | experts on a, b ← model; records on c ← experts |
| Two cables between two ranks | [#162](https://github.com/cylewitruk/rheon/issues/162) | – | Two networks |

## Not built

Constraints the design leaves room for, not current behaviour:

- **Placement and routes from the topology.** Ranks built from one, with owners and routes chosen by simulated time
  ([#484](https://github.com/cylewitruk/rheon/issues/484)). Until then placement is given, and each link is made by hand.
- **One failure domain per group.** A link fault or an expired deadline aborts every rank's jobs; a local error lets
  in-flight exchanges finish; buffers are freed only once nothing can still write them; recovery is a coordinated restart.
- **Data parallelism by sequence** is a separate pass: each rank runs whole steps for its own sequences, with routed
  experts still expert-parallel where that pass is also present.
