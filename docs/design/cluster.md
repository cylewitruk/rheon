# Cluster

## Placement

- **`Placement`** (`rheon-parallel-expert`) names the rank that routes and, by layer, the rank that runs each expert;
  an unlisted expert runs where the routing is. It is given explicitly (`Placement::new`, or `by_rule` from a function
  of the expert key).
- **What assigns experts is a part** the builder takes (`rheon::builder::placement::AssignExperts`): given the catalog and what
  each rank's disks hold, as that rank says, it names an owner for every expert. `HelperShare` keeps on the routing rank what it holds
  but for a share, and spreads the rest over the ranks that hold it. An expert given to a rank that lacks it is refused on the routing
  rank, and a serving rank checks what it is given too.
- **The builder links any number of ranks.** `routing_over` takes what makes one link, or a list of them, whose ranks are numbered in
  its order from 1. Over RDMA a rank reaches one other.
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
- **Own wire format.** A request is the layer, the rows, how each matrix's products are calculated, each pick's row and
  expert in expert order, then the rows' values from a 16-byte boundary; the reply is each pick's output row, in the
  request's order.
- **Start-up handshake.** Before any request, the routing rank and each serving rank agree on the parsed model configuration, shared
  settings, the arithmetic that the experts' format carries (`QuantFormat::arithmetic`, such as rounding a product's input) and how the
  experts that both have are quantized (`agree`; weight bytes aren't compared). Each serving rank says which
  experts its folder describes, how they are quantized, and which its disks hold (`has`), in runs of numbers. The routing rank learns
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
deadline, then wait for the reply into a caller buffer) and `Serves` (next request, `reply`, `fail`). Every reply is
waited for with a deadline. A link that was stopped still serves what was sent before, and takes no further request.

For ranks that all take part in the same operation it has another contract, `Group`: a rank knows its number and how many there
are, gives its bytes to a tagged gather and waits by a deadline for every rank's, in the ranks' order. A sum is made of a gather:
each rank adds the parts in `f32` in that order and rounds once, so every transport gives the same bytes. A group fails as one, for
good; only a gather that had every part outlasts a rank that leaves. How the ranks are connected, as a ring or a mesh, is the
transport's. A part given after its deadline ends the group, as does a wait that gets past its own. `inproc` has a group of any number of ranks; nothing but tests uses one yet.

| Where | Link |
| ---- | ---- |
| `rheon-transport`'s `inproc` module | Both ends in one process over channels, copying bytes. Parallelism tests run on it, on the CPU backend, with any rank count. Dropping the serving end fails waiting requests |
| `rheon-transport-jaccl` | Two ranks on two hosts over `jaccl-rs` channels on Thunderbolt RDMA; rheon owns no verbs code. One channel for everything and, if asked for, one with small slots for decoded rows' requests and replies. The channel for everything copies bytes once each way; the small one, connected without copies (`Link::connect_zero_copy`), sends requests from registered memory, lands replies in pinned memory where the device reads them, and reads requests where they landed; the serving rank's replies are still copied into their send slots, as is an exchange that doesn't fit a small slot. If one channel stops, the other is aborted, so a ticket fails rather than waits. Its `fake` feature runs on `jaccl-rs`'s in-process transport, for tests without RDMA |

## Not built

Constraints the design leaves room for, not current behaviour:

- **Hardware as data.** A runtime topology (hosts, memory budgets, storage devices, links) from which placement is
  computed, or against which a given one is checked, when the engine is built.
- **One failure domain per group.** A link fault or an expired deadline aborts every rank's jobs; a local error lets
  in-flight exchanges finish; buffers are freed only once nothing can still write them; recovery is a coordinated restart.
- **Data parallelism by sequence** is a separate pass: each rank runs whole steps for its own sequences, with routed
  experts still expert-parallel where that pass is also present.
