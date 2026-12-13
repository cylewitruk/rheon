# Cluster

## Placement

- **`Placement`** (`rheon-parallel-expert`) names the rank that routes and, by layer, the rank that runs each expert;
  an unlisted expert runs where the routing is. It is given explicitly (`Placement::new`, or `by_rule` from a function
  of the expert key).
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
- **Start-up handshake.** Before any request, both ranks agree on the parsed model configuration and shared settings
  (`agree`; weight bytes aren't compared), the routing rank
  learns the tensors of the experts it lacks from the serving rank (`ask`), so it needs only its own experts on disk,
  and the routing rank tells the placement (`tell`, `hear`).

## Transport

`rheon-transport` is the portable contract: `Requests` (submit a tagged request with its reply size and an optional
deadline, then wait for the reply into a caller buffer) and `Serves` (next request, `reply`, `fail`). Every reply is
waited for with a deadline.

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
