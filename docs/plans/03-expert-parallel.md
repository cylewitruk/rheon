# Smallest expert parallelism

Step 3 of the [roadmap](../roadmap.md). When a model's experts don't fit on one host, hosts share them: each expert has one owner,
which keeps and computes it, and one host runs the rest of the model. What travels is the data, not the weights.

**Built,** on any number of ranks in one process and on two hosts over Thunderbolt. How ranks divide a layer, what they send, how
they agree at the start and how the small channel avoids copies is in [Cluster](../design/cluster.md); the builder takes the links
and what assigns experts ([Composition](../design/composition.md#builder)). Measured on two hosts: [an
exchange](../benchmarks/glm5/an-exchange.md), [the split with copies and without](../benchmarks/glm5/split-over-two-hosts.md).

What follows is open. None of it is needed for two hosts to decode. Shares, copies of experts and several links are
[plan 11](11-more-hosts.md)'s, as is moving work.

## Who runs which expert, from a file

Who owns what is a rule (`HelperShare`) or code of a caller's own (`AssignExperts`). Left: reading it from a file, written by hand
at first, checked when the engine is built: every expert has an owner, and every owner is reachable and holds it. A host may own
nothing. With it comes the `Topology` that the [design](../design/cluster.md#not-built) wants as the source of hosts and links,
only as far as this needs.

## Memory

A limit on messages isn't a limit on memory. Each host's [budget](02-plain-engine.md#memory) counts:

| Host | Parts |
| ---- | ---- |
| Routing rank | Link slots; what is queued (two serving ranks may need the same row); all results until they are combined, and the copy that joins them; cancelled work that is still ending |
| Serving rank | Link slots; one request, its wave's scratch, and its reply |

**A message is one request.** A link may cut it into slots, but it has to fit the largest message that an end takes (256 MiB over
`jaccl-rs`). One that doesn't is to be cut by *picks*, even within one expert, as an expert that 2,048 rows pick already has 16
MiB of results; if one pick doesn't fit, the setup is refused.

## Who holds what, until when

Every ticket ends once, and a failed step leaves the conversation as it was. Over `jaccl-rs`, an answer that is late stops its
channel, and a channel that stops stops the link's other one. Left is what a failure means for ranks that aren't on that link, the
*one failure domain* of the [design](../design/cluster.md#not-built):

- A late answer, a broken link or a half-sent message stops the whole group, also hosts without a link to the one that failed. The
  routing rank's clock keeps deadlines, and taking the group down has its own time limit.
- A buffer of a stopped link is kept until the link says it is done with it, or is closed.
- After a stop, the group is started anew before anything is tried again, with tickets that can't be taken for the old group's. If
  the routing rank's process still runs, the conversation is as it was before the step. If that process died, its conversation is
  gone (until [saving](10-saving.md) exists).

## A lean exchange

Slots sized to their messages, work encoded before the reply is in, and messages without copies are
[built](../design/cluster.md#without-copies) and [measured](../benchmarks/glm5/an-exchange.md). What could still be cut is small
next to loading experts:

- **The serving rank's replies** are still copied into their send slots, until `jaccl-rs` says how a GPU may borrow a registered
  part.
- **One read-back of the experts' input** per layer, or each peer's rows packed straight into its send buffer. Today each exchange
  reads the rows back. To measure with more than one peer.
- **A combine committed ahead,** which waits on the GPU and checks a status before it reads the reply, if that pays. An event alone
  can't skip work: setting it lets everything after it run.
- **Splitting the picks on the GPU,** only where a layer's experts are in memory.

### Reply slot size

**Measured, parked.** [The trial's baseline](../benchmarks/glm5/from-the-trial.md#the-baseline) compared 9 and 31 reply frames in
the trial. More replies landed without a copy at similar token time. [Rheon's
comparison](../benchmarks/glm5/split-over-two-hosts.md#without-copies-against-copied) changed copying and was within run
variation. The GLM-5 and Qwen4 presets use 5 request and 9 reply frames. Revisit only if faster storage or a different workload
exposes copy time; the real mix of picks then decides, against 5 and 17 and against one channel. Count requests read in place and
replies landed separately, with size and credit fallbacks, pinned bytes and token latency.

## When a registered range can be reused

**Open qualification.** Extend the CPU and fake-link tests across the whole lifetime. Trace
`librdma-rs` (`mr.rs` and `queue`) through `jaccl-rs`, `rheon-transport-jaccl/src/zero.rs`,
`rheon-core/src/pins.rs` and Metal's pinned allocations and queue. For each range record the owner,
which device may read or write, and the event that ends each use.

| Range | Evidence needed before reuse |
| ---- | ---- |
| Registered send part | Reclaimed after send completion, or known never posted. For a partially accepted batch return only the proven unposted suffix. Keep every possibly posted part tracked when the boundary is unknown |
| Request read in place | Receive complete, then the last lease, buffer view and recorded or submitted reader have let go |
| Reply in the arena | Lease installed and place written before success signals the combine. Repost only after the last hold, including a failed or rolled-back batch |
| Backing allocation | All device uses ended and registrations released. Retain owners on uncertain queue destruction or failed deregistration until safe reclamation is demonstrated |

Test ambiguous batch failures in `librdma-rs` itself. The JACCL RDMA path in 0.3.0 posts individual
sends and receives. Use its fake link and Rheon's `tests/zero_copy.rs` to force failed posts, delayed completion,
cancel before and after submission, an unclaimed ticket, disconnect with a held reply, failed GPU work and
failed teardown. Vary drop order. Assert no early overwrite or release, exactly one terminal result per waiter
and credits returned once when safe. Distinguish intentional retention from a leak on the normal path.
Run Rust-only cases under Miri where supported. On real RDMA and Metal, repeat with held work and a lost peer.
Record provider, device class, revisions and which ordering and visibility assumptions each run exercised.

Tested today, on the CPU over the fake link: an unclaimed ticket, a peer that goes before its reply, a reply held past the link's
end, and credits and parts that run out and come back.

## Queue queries after a stall

**Open comparison.** Rheon locks `jaccl-rs` 0.3.0 and `librdma-rs` 0.1.0.
After the 0.3.0 release, `jaccl-rs` commit `32cb707` moved the wake-up query from the poll returning
completions to the next empty poll. Build the locked version and that commit separately. Record the resolved
source, checksum or full revision and features on both peers. Check that the intended poll path ran.

Drive short and long stalls, continuous completions after a stall, an eventual empty poll and a disconnect.
Check query order and failure delivery on the fake link, then alternate hardware runs at fixed message sizes
and storage load. Compare time to hand off the first completion, p95/p99 exchange latency, fault detection
delay and time per kept token. Keep the dependency decision separate from buffer qualification.

## Do two kinds of GPU agree?

Two hosts gave one host's tokens on GLM-5.3-Flash and Qwen4. Whether they give the *same bytes* for experts' results, at the
layouts and sizes that are used, isn't compared directly: run the expert fixtures on each host. Where results differ, the report
says so, and the run goes on ([qualification](../design/numbers.md#qualification)). For the report, the ranks' check of each other
before the first step would also tell the kind of GPU. It was to agree on the largest message and how many may be on the way, too; nothing
has needed that so far.

## Tests not written yet

Ranks in one process give one rank's tokens with 1 to 4 of them, uneven budgets, owners of everything, some and nothing, late
replies, a refusal, and a link or a rank that fails at any stage before the first request. Left:

- *Same answer:* the sequence's states and caches after a split step, and each pick's bytes through the engine; requests cut in
  parts, in any order, once they can be.
- *Only owners compute:* experts computed, counted by rank. Today's tests count replies and loaded records.
- *Progress:* one message at a time; a reply before the routing rank's own part starts; a serving rank waiting for its GPU when
  a stop comes; the routing rank waiting at the next router; ranks of random speed.
- *Every ending,* at each point of a running step, with another ticket out: a serving rank that is silent but alive, a cut link,
  a serving rank that died, a refusal, a cancel. Then a step that works. And the routing rank's own death: serving ranks stop,
  and nothing claims that the conversation is there.
- *Bad messages:* each field wrong, short, long, repeated, old; random bytes. Requests are checked as they are read, but only
  whole ones are tested.
- *Waves* on any rank, once [they are built](02-plain-engine.md#waves).
- *Memory:* one byte below and at the budget on each host, also while cancelled work ends.

## Order

| | What | Needs |
| ---- | ---- | ---- |
| 1 | The placement from a file | CPU only |
| 2 | The tests above, and the failure domain they need | CPU only |
| 3 | Expert fixtures on each host | Free hosts |
| 4 | On two hosts: the [cases of plan 1](01-baseline.md#cases-smallest-first), a pulled cable, the [workloads](01-baseline.md#workloads) | Free hosts |
| 5 | Memory, with [plan 2's budgets](02-plain-engine.md#memory) | Plan 2 |
| 6 | A registered range's reuse, and the queries after a stall | CPU, then free hosts |
