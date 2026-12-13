# Smallest expert parallelism

Step 3 of the [roadmap](../roadmap.md). The first target's experts (about 160 GiB) don't fit on one host. So hosts share them: each one keeps and computes its own experts. What travels is the data, not the weights.

This is the smallest version: every expert has one owner, and one host runs the rest of the model. Two unequal hosts are tested first. Nothing assumes two.

**Needs first:** the [plain engine](02-plain-engine.md). The [cluster rules](../design/cluster.md) hold here too, and aren't repeated.

## Who does what

| Role | Holds | Does |
| ---- | ---- | ---- |
| **Routing rank** | All other weights, the conversation, its own experts | Attention, routing, its own experts, combining, picking tokens |
| **Serving rank** (one or more) | Its own experts and their settings (sizes, clamp) | Computes what it is asked for |

**Who owns what** is a file, written by hand at first. A host may own nothing. Every owner has to be reachable.

A serving rank never sees tokens or the conversation, only rows of numbers.

## One layer

1. The routing rank reads the route at the router's boundary, and splits the picks by owner.
2. It **queues** the serving ranks' parts, then starts its own. Queuing never waits. (In the prototype, sending later made one setup 15% slower.)
3. A thread per link sends what is queued and takes replies, by itself. It never waits for the GPU or for the routing rank.
4. Everyone loads the experts they miss and computes, in [waves](../design/backends.md) if needed. Nobody computes what someone else owns, in prompts or in writing.
5. When its own part and all checked replies are there, the routing rank combines them in the route's order, and adds the shared
   expert once.

A serving rank has two threads too: one for the link, which always hears a stop, and one that waits for the GPU.

**Why the answer doesn't change:**

- A pick's result doesn't depend on which others are computed with it.
- Serving ranks send *raw* results, one per pick. The routing rank applies weights and order.
- Every host uses the same arithmetic, by name and version. (In Replay, the choice of weights, which can differ for gate, up and down, is made once for the whole step and travels.)
- Each result says which row and which pick of that row it is for. Before combining, every pick has to be there exactly once.

**Measured, not required:** whether the hosts give the *same* bytes for experts' results, at the layouts and sizes that are used. Kinds of GPU may differ; where results do, the report says so, and the run goes on.

## What is sent

| Message | Contains |
| ---- | ---- |
| **Hello** | Must be equal: protocol, model, config, arithmetic, mask, ownership. Agreed for each direction: largest message, how many at once. Told: kind of GPU |
| **Request** | Ticket; who asks; layer; each needed row once; for each expert, its picks by row and place |
| **Reply** | Ticket; one result per pick, in the request's order |
| **Refusal** | Ticket and reason |
| **Stop** | Everyone gives up |

- **A ticket** is a number that is never used twice: the group's start, plus a counter. A retry gets new tickets, so an old reply can't be taken for a new one.
- **Fragments.** A part that is too big is cut by *picks*, even within one expert: an expert that all 2,048 rows pick already has 16 MiB of results. Request, rows and reply each have to fit. If one pick doesn't fit, the setup is refused.
- **One fragment at a time** per serving rank, to begin with.
- **Nothing received is trusted.** Sizes, layer, experts and rows are checked before use.
- Who asks isn't tied to who serves, so that other hosts can route later.

## Who holds what, until when

Buffers are staging buffers of rheon's own. A reply is copied out once it is claimed and checked. (Writing straight into the GPU's memory comes later.)

| Ends with | The ticket | The request's buffer | The reply's buffer |
| ---- | ---- | ---- | ---- |
| **Success** | Reply claimed | Free after sending | Free after its copy |
| **Refusal** | Refusal claimed. The step fails | Free | Free |
| **Cancel** or a failure on the routing rank | What was sent is still claimed, then dropped. What wasn't sent is taken back | Free after sending | Free after the claim |
| **Stop:** a broken link, a late answer, a half-sent message | Failed once, on every host | Kept until the link says it is done with it, or is closed | The same |

- Every ticket ends exactly once, and everyone who waits for it hears how.
- The routing rank's clock keeps deadlines. A late answer stops the whole group, also hosts without a link to the serving rank. Taking it down has its own time limit.
- After a stop, the group is started anew before anything is tried again. If the routing rank's process still runs, the conversation is as it was before the step. If that process died, its conversation is gone (until [saving](../roadmap.md#order) exists).

## A lean exchange

Measured with the trial program, one exchange of a decoded row costs about 100 us beyond the serving rank's work. A raw round trip between the hosts, of an 8 KiB request and a 36 KiB reply sent from and received into registered memory, takes 13. Most of the rest is software, in three parts, each cut in its own step:

| | Today | Step | Measured, an 8 KiB request and a 36 KiB reply |
| ---- | ---- | ---- | ---- |
| 1 | Every message fills a slot of 33 frames of 4 KiB: the hardware wants a send and its receive the same size | Slots sized to the messages: one channel with small slots for decoded rows, one with large ones for prompts | 44 us round trip, 20 with sized slots |
| 2 | The host waits for the part before the reply to finish, then for the reply, then encodes the work that reads it | That work is encoded while the GPU and the network run, and committed as soon as the reply is in, behind the part before it, which may still run; if a failure is known first, it is dropped. Later, if it pays, a guarded Combine committed ahead, which waits on the GPU | Built. From a reply to the work after it being committed: about 4 us an exchange, [measured](#measured-the-lean-exchange-on-two-hosts) |
| 3 | Copies into and out of the channel's staging buffers, on both hosts | Messages sent from, and received into, registered GPU memory | 20.8 us copied, 14.5 without copies; raw 14.3 |

- **Sizes.** A request of two rows (a check) fits 5 frames. A reply of 4 results fits 9; 5 already take two slots. The routing rank knows both sizes before it sends, so it chooses the channel by both. 5 and 9 frames are a start: the real mix of picks decides, against 5 and 17, and one channel.
- **Failures.** An event alone can't skip work: setting it lets everything after it run. So in step 2 the host commits the prepared work only after the reply has succeeded. If the part before it fails meanwhile, the work behind it may run on what that part left: its outputs aren't known, the batch fails, and nothing is published. A guarded Combine committed ahead would check a status before reading the reply. In step 3, a buffer stays reserved until the network card and the GPU are both done with it, also when the exchange fails.
#### Measured: the lean exchange on two hosts

GLM-5.3-Flash on an Apple M4 Max (64 GB) and an Apple M4 Pro (48 GB), after the short prompt, 128 tokens, sized slots for decoded rows (5 frames for requests, 9 for replies), each run twice in turn. All eight runs gave the same tokens.

| | ms a token |
| ---- | ---- |
| Plain decoding, copied | 144.3, 148.3 |
| Guessing (the best so far), copied | 127.3, 127.6 |
| The same without copies on both hosts | 128.1, 126.0 |
| The same, and the GPU picks the best tokens | 127.6, 125.5 |

- Without copies, all of the routing rank's 342 replies landed in the arena, and the serving rank read all 2,259 requests where they landed and sent 342 replies from where its GPU wrote them.
- From a reply to the work after it being committed: about 0.1 ms a token, 4 us an exchange. About 9.5 replies a token were there before the batch reached its wait.
- The rest is loading experts: about 93 ms a token is spent waiting for the later of the host's own experts and the other host's answer, and the serving rank waits about 1.9 ms a request for its experts, against 0.5 ms computing.

- **Where a reply lands.** A send can't choose the receive it lands in: the next send fills the oldest posted receive. So the routing rank's replies land in whichever slot of a pinned Metal buffer, the arena, comes next. The work that reads a reply is encoded before it arrives, so it reads where the reply is from a word that the host writes once it is there, before the work is committed (`moe_combine_placed`). The reply's lease is kept until its step is done. Built on the routing rank, with requests sent from registered memory; the serving rank's side is next.
- **One interface for all three.** An exchange carries its channel, ticket, the checked range of its payload and an owned lease of its slot, kept until the network card and the GPU are done. Registered slots then replace staging buffers without changing the rest.
- **What it doesn't change.** The host still splits the picks and asks for missing experts. That moves to the GPU only where the experts are in memory.

## As built first, in one process ([plan 23](23-from-the-trial.md), step 2)

The split, its messages and a serving rank, with ranks in one process on the CPU and replies copied. The trial's two-host code is the
reference for each part; registered memory and zero copies come with the Thunderbolt link (plan 23, step 3).

| Crate | Holds |
| ---- | ---- |
| `rheon-transport` | The traits of a link to one peer. `Requests`: `submit(tag, request, until)` sends a request and gives a ticket, `wait(ticket, until)` gives its reply, `stop()` tells the peer no more come. `Serves`: `next(until)` gives the next request, or `None` once the peer has stopped; `reply(request, bytes)` answers it, `fail(request, why)` answers with a failure |
| `rheon-transport-inproc` | Both ends of a link in one process, by channels, copying bytes. Ranks in one process, for tests on the CPU |
| `rheon-parallel-expert` | `Placement`, the request's format (`pack`, `unpack`), the pass `ExpertParallel` and its `Lowerer`, and `serve` |

**The placement** is data: for each layer, the rank that runs each expert; an expert that isn't listed runs where the routing is. Built
from a table (`Placement::new`) or a rule over the experts (`Placement::by_rule`).

**The request**: the layer, the rows, the pick count, the record's arithmetic (one choice per matrix, trailing *Stored* left out, up to 65,535), each
pick's row and expert in expert order, then the rows' values from a 16-byte boundary. The reply is each pick's output row, in the
request's order. Both ranks run a request's experts in expert order, so the outputs line up whatever order a store gives its leases.

**The pass** rewrites each `Moe` block whose layer has experts on other ranks into `Dispatch` (the route split by the placement: this
rank's picks first, then one set per peer), an `Exchange` per peer, the shared expert if it came right after (so it runs while the
replies come), then `MoeLocal` and `Combine`, which writes the `Moe` block's output. A layer whose experts are all here stays one `Moe`
block. The route of a split layer has two readers, so GLM-5 lands it on the host and starts nothing early there. The pass takes the
experts' input to be made before the router, as in GLM-5, where it is the router's input: so it is done once the route has landed.

**Its lowering**: `Dispatch` splits the picks in one pass over the route, each set in expert order. `Exchange` reads its rows back,
packs the request and submits it; an empty set asks for nothing. A thread per link waits for each of its replies, until 60 s after the
request was sent, checks its length, writes it into the rows the step reads, and resolves a host completion; a failed or short reply
fails it. `Combine`'s batch waits on the completions of its exchanges, then combines the non-empty parts in the route's order.
`MoeLocal` asks the store that the model was loaded with (`Arc<S>` is a store too). The completions belong to the lowerer of one step,
by the value they are bound to, and go with it.

**A serving rank** runs `serve(link, backend, queue, catalog, store)`: it takes a request, asks its store for the experts, runs them on
its own queue, reads the rows back and replies, until the routing rank stops. A request that can't be answered is answered with its
failure, and the loop goes on. No other layers and no conversation.

**Built and tested** on the tiny GLM-5 on the CPU, against the single rank's engine: a prompt of three chunks, three tokens decoded, a
follow-up, three more; with 2, 3 and 4 ranks and the placements all here, all on one peer, by expert, by layer and expert, and a peer
that runs nothing (never asked). Each serving rank fails a request for an expert that isn't its own. Also: replies that come late, in
reverse order of the ranks; a failed reply fails the read, the engine keeps no tokens, and the next read on the same link gives the
single rank's tokens. Reversing the order of one part's picks, or sending picks to the wrong rank, makes the tests fail.

**Left for step 3:** registered memory and zero copies; one read-back of the experts' input per layer, or each peer's rows packed
straight into its send buffer (to measure); the placement read from a file; requests that don't fit one message.

## On two hosts ([plan 23](23-from-the-trial.md), step 3)

The split of step 2 on the Thunderbolt link, in two parts: first with a copy where one costs microseconds, then without copies. The
trial's runs with guessing put both within noise of each other (127.3 and 127.6 ms a token copied, 128.1 and 126.0 without copies),
so the first part shows the engine's time and tokens, and the second takes the copies out. The trial's copied path already had replies
written into their rows as they arrived (`submit_into`); whether that pays over one copy at the claim is measured, not assumed.

**Part one: one copy each way.**

| Piece | What it is |
| ---- | ---- |
| `rheon-transport` | `Requests::wait(ticket, into, until)` copies the reply into `into` and returns its length; the pass calls it inside `BufferWriter::write_with`, so on Metal the reply goes straight into the rows the step reads. `ReadBack::read_with(buffer, look)` lets a serving rank reply from its rows where they are (a copy by default; in place on Metal) |
| `rheon-transport-jaccl` | Both ends of a link on `jaccl-rs` 0.3: one channel for everything, and a second with small slots for decoded rows, if asked for, set up in the same order on both hosts. A request goes on the small one if it fits a slot and its reply two. A serving rank polls both, the one after the last that had something first, spinning, then yielding. A stop is a message with its own tag on both channels, after what was sent on each; a failure is a reply with its own tag, carrying the reason. Tested with the crate's in-process transport |
| The example | `--role lead` runs the engine with `ExpertParallel`: each expert on rank 0 if the routing rank's disks have it, else on rank 1, as the trial does. `--role helper` runs `serve` with its own store, on its own queue |

**Done when** the control's settings (no guessed tokens, no guessed experts, pieces of 512 KB, the serving rank's second disk,
small link slots of 5 and 9 frames) give the control's 128 tokens at about its time a token: 147.4 and 148.6 ms.

**Part one, as built.** `Requests::submit` takes the reply's length, so the link chooses a channel without reading the request;
`wait` copies into the caller's bytes; `Requests` holds for `Arc<R>`. The pass claims every ticket, even one whose rows couldn't be
written, and packs a request straight from its rows (`read_with`). `rheon-transport-jaccl`: replies carry their own tags (answered,
failed), so requests' tags are any; a stop is a one-way message on both channels, and serving ends once both have stopped; a failure's
reason comes whole, however long; a request dropped unanswered fails at the peer; a channel that stops stops the other, so no ticket on
it waits forever. `in_process` (feature `fake`) gives both ends on jaccl-rs's in-process transport, on which the tiny GLM-5's engine,
split over a link with one channel and with two, gives the single rank's tokens.

#### Measured: part one on two hosts

The first target, 128 tokens after the prompt of 283, the control's settings, the serving rank's file cache flushed before each run,
in the order below. Every run gave the control's 128 tokens; the serving rank answered 5,345 requests in each run of the engine.

| Run | ms a token | Prompt, s |
| ---- | ---- | ---- |
| rheon's engine, split | 145.1 | 14.85 |
| The trial, the control | 141.3 | 14.73 |
| The trial, the control | 144.7 | 14.74 |
| rheon's engine, split | 146.8 | 14.85 |

About 3 ms a token (2%) and 0.1 s of the prompt behind the trial on the same evening. These runs of the engine counted the 8th step
too, which the trial doesn't: one step in 120.

Again, with marks on both ends (`Marks`), in turn: rheon 142.3 and 143.4 ms a token, the trial 141.9, all with the control's tokens.
On the same window of 119 steps the trial's run is 142.06 ms: +0.2 and +1.3 ms. The earlier runs' window explains about 0.5 ms of their
gap of 2.9; the rest is likely the evening's drift, which these few runs can't show.

Those marks were means over a whole run, the prompt's 42 exchanges among the 5,345, which carry about half of all the waiting for
loads (in the trial's control, 8.46 of 15.32 s). They showed: the routing rank's packing and sending, 3.4 us; the call that lets a
step go on, 0.9 us; the serving rank's taking a request up to its work committed, 65 to 70 us; its replying, 11 us. Its loads in all,
14.8 s, are the trial's 15.3 s. About 62 us an exchange is in no mark: the link, the serving rank's poll, and the wake of the thread
that waits for the reply. The marks now keep decoded rows (two at most) apart from longer ones, and serving takes them only when
asked.

What removing copies can save is a few tens of microseconds an exchange; loading experts is most of every token. So plan 23's step 4
(the model's own guesses and guessed experts) comes before part two, which is measured again afterwards: step 4 changes what is sent
(checks of two rows, hints of experts to come). The trial's control has no copies; part two
measures whether they are the difference, with the exchanges on each channel and the time from a reply to the work after it.

**Part two: no copies on the small channel**, as the trial does it, behind capabilities a backend may have; the large channel and the
serving rank's replies stay as in part one. jaccl-rs 0.3.0 is released with what this needs: a receive arena of the caller's memory
(`ZeroCopy::recv_arena`, `max_held`), registered parts to send from (`Channel::register`, `Link::split`, `submit_region`, `reclaim`),
and messages claimed in the slot they landed in (`wait_lease`, `serve_lease`). Registered memory is written through its registered
part; the trial's serving rank wrote its replies there through a Metal alias of it, which that contract doesn't allow, so the serving
rank's replies stay copied until jaccl-rs says how a GPU may borrow a part. Metal already has the pieces the trial used: `Pinned` and
its `unsafe` parts, `Batch::keep`, and `moe_combine_placed`.

| Piece | What it is |
| ---- | ---- |
| `rheon-core` | `unsafe trait Pins: Backend`: memory of its own, pinned (its bytes stay where they are while the pin lives, for a network card to use), kept opaque: its only uses are its bytes for the card, `unsafe` parts of it as buffers, and as the arena of a placed combine. `Batch::keep(value)`: kept until the batch resolves, also when it fails, and taken back with what `atomically` takes back. The crate denies `unsafe` code rather than forbidding it, and allows it only where `Pins` is declared, which has no `unsafe` block |
| CPU backend | Pinned memory that a card may write while the CPU reads other bytes of it: storage read and written only by range through raw pointers, never as one slice; `keep` held until the batch's outcome |
| `rheon-layers-moe` | `Placed` and `MoeCombinePlaced: MoeCombine`: a combine that reads one part's outputs from a pinned arena, from the value whose index the first word of a small buffer holds when the work runs. Metal: its kernel; CPU: the word is read when the step runs. One placed part a combine: with more peers, the others copy |
| `rheon-transport` | `Lands<B: Pins>: Requests`: `submit_landing(tag, len, reply, pack, until)` takes a credit of the arena and a free registered part, packs the request into the part through the part itself and sends it from there; `None` without a credit, a part, or a fit (the request and its reply in one slot each), and the caller copies as in part one. It returns one landing that ties together the ticket, the expected length, the small buffer whose word says where the reply is, and a hold, empty until the reply is in; the pass only takes from it the place and the hold, which the batch that combines keeps from when it is encoded, and gives the landing to the reply worker whole. `wait_landed(landing, until)` claims the reply as a lease, checks its tag, its length against the landing's, that it is in its slot, within the arena and on a whole value, moves the lease into the hold, writes the value's index into the place, and only then succeeds: no reply can be read through another exchange's place. A reply that came copied after all fails the exchange; the request is never sent again. `ServesInPlace<B: Pins>: Serves`: a request's rows where they landed, as a buffer cut from its lease's range, with a hold of the lease that every batch reading the buffer keeps; the lease's slot is posted again once both the request is answered and the hold is let go |
| `rheon-transport-jaccl` | `Link::connect_zero_copy(slots, asks, backend)`: the small channel in zero-copy mode, its receive slots cut from a pinned buffer of the backend's, written before it is given (the arena, 32 slots, 31 held at most), and, on the end that asks, 4 registered parts to send from. On a zero-copy link the small channel carries only landing requests, and copied ones go on the large channel, so every reply in the routing rank's arena has a credit: credits are taken atomically before a request is posted, 30 at most, and given back when the hold is let go. The stop stays on both channels; on the serving end, whose arena holds requests, it takes the one slot left beyond the credits. Every ticket posted is claimed by the reply worker, also if its step went away; a part whose send can't be taken back yet is kept and tried again later, off the path that signals the reply, and counted as lost only if the link ends first. The crate denies `unsafe` code and allows it only where memory is given to jaccl-rs and parts are cut, each with its reason |
| `rheon-parallel-expert` | How an exchange is done is a type parameter of the pass: `Copied` (part one, any link) or `Landing` (a link that `Lands`, a backend that `Pins` and combines placed parts), which falls back to a copy for a request that doesn't land. Counts: exchanges that could land (their request and reply each fit a slot), those that landed, those copied for want of a credit or a part, those copied as another peer's part was placed, those moved to the large channel (replies of two slots), and parts lost; on the serving end, requests read where they landed. `serve` reads a request's rows where they landed when its link serves in place, keeps the hold until the batch resolves, and answers only once the work on them is done |
| `rheon::ready` | Both engines' links are without copies on the small channel, with no setting: an exchange that can't land copies by itself, and a backend that can't pin memory uses part one's link. The routing ranks make their backend before they connect, as the link needs it, and use it for everything after |

**Tested** on the CPU over jaccl-rs's in-process transport, which has registered memory too: the tiny GLM-5's engine gives the single
rank's tokens with replies that land, with requests read where they landed, and with three ranks (one peer's replies placed, the
other's copied); every credit held, after which a request copies, and lands again once one is let go; a place written late, on the CPU and on Metal
(the combine encoded first, the reply delayed, then a place that isn't zero, and the rows it selects checked); a reply that fails; a
link stopped while replies are held; a step abandoned with a ticket out, which is still claimed.

**Done when** the control's settings give the control's tokens, with nearly every exchange that could land landing (counts printed),
measured in pairs beside part one's build on the same evening.

**Part two, built** as above. What lends memory to another device is opaque: a reply that landed is a `Landed` (its arena, its place,
its length in values of a width, the completion that says it is in, and the hold that keeps it there), made only by the link, which
makes the place and the completion itself; the placed combine waits for the completion, checks the length and width, and keeps the
hold. A request read where it landed is a frozen part whose allocation keeps the lease (`Pins::part` takes an owner), so every batch
that records it keeps the slot. Nothing is joined to, or allocated behind, pinned memory or a part another device lent. An unclaimed
reply stops the whole link. Tests: those listed, on the CPU over jaccl-rs's in-process transport, and a place written after its
combine was committed on Metal; 998 in all.

#### Measured: the split without copies on two hosts

The reference's settings, the prompt of 283 tokens, 128 tokens, both hosts on the same build, in turn with part one's (the build
before), the serving rank's file cache dropped before each run; the same tokens and right guesses (54 of 73) in every run:

| Build | ms a token |
| ---- | ---- |
| Copied (part one) | 109.4, 108.2, 107.5 |
| Without copies | 108.7, 106.7, 106.9 |

Each pair was 0.65 to 1.52 ms faster without copies (0.95 in the mean), within what runs vary by; each pair ran copied first. All 342
exchanges whose request and reply each fit a small slot landed, and the serving rank read all 342 requests where they landed; none
was copied for want of a credit or a part, and no part was lost. The 1,917 exchanges whose replies take two small slots (checks of
guessed tokens, which ask for more experts) went copied on the large channel instead, unlike the trial, which kept them on the small
one and copied them out of its slots: on the small channel every reply has a credit. Their time didn't change measurably.

### When a registered range can be reused

**Open qualification.** Extend the CPU and fake-link tests above across the whole lifetime. Trace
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

### Queue queries after a stall

**Open comparison.** Rheon `8b0462a` locks `jaccl-rs` 0.3.0 and `librdma-rs` 0.1.0.
After the 0.3.0 release, `jaccl-rs` commit `32cb707` moved the wake-up query from the poll returning
completions to the next empty poll. Build the locked version and that commit separately. Record the resolved
source, checksum or full revision and features on both peers. Check that the intended poll path ran.

Drive short and long stalls, continuous completions after a stall, an eventual empty poll and a disconnect.
Check query order and failure delivery on the fake link, then alternate hardware runs at fixed message sizes
and storage load. Compare time to hand off the first completion, p95/p99 exchange latency, fault detection
delay and time per kept token. Keep the dependency decision separate from buffer qualification.

### Reply slot size

**Measured, parked.** [Plan 23, step 0](23-from-the-trial.md#order) compared 9 and 31 reply frames in the
trial. More replies landed without a copy at similar token time. [Rheon's comparison](#measured-the-split-without-copies-on-two-hosts)
changed copying and was within run variation. The GLM-5 and Qwen4 presets at `8b0462a` still use 5 request
and 9 reply frames. Revisit only if faster storage or a different workload exposes copy time. Count requests
read in place and replies landed separately, with size and credit fallbacks, pinned bytes and token latency.

## Memory

A limit on messages isn't a limit on memory. Each host's [budget](02-plain-engine.md#memory) counts:

| Host | Parts |
| ---- | ---- |
| Routing rank | Link slots; what is queued (two serving ranks may need the same row); all results until they are combined, and the copy that joins them; cancelled work that is still ending |
| Serving rank | Link slots; one request, its wave's scratch, and its reply |

## Code

| Crate | Holds |
| ---- | ---- |
| `rheon-topology` | Hosts, links and the ownership file. Only what this needs |
| `rheon-transport` | What a link can do |
| `rheon-transport-inproc` | Ranks in one process, for tests |
| `rheon-transport-jaccl` | RDMA over Thunderbolt, through `jaccl-rs` |
| `rheon-parallel-expert` | The rewrite of the plan, the routing rank's lowering, the serving rank's loop |

The rewrite exists as a test, where its two sides share a batch, and local experts come before the exchange. Here they run by themselves, and the exchange is queued first.

## Marks

Queued, sent, arrived, loads done, compute begin and end, reply sent, reply claimed. Each link estimates how far its clocks are apart, with the uncertainty.

## Tests

On the CPU with 1 to 4 ranks in one process:

- *Same answer* as the plain engine: ids, states, caches and each pick's bytes. Uneven budgets; a host that owns nothing; all picks with one owner; waves; shared experts; fragments in any order.
- *Only owners compute:* counted by host.
- *Progress:* one message at a time; a reply before the routing rank's own part starts; the routing rank waiting at the next router; a serving rank waiting for its GPU when a stop comes; ranks of random speed.
- *Every ending* in the table, at each point, with another ticket out: a serving rank that is silent but alive, a cut link, a serving rank that died, a refusal, a cancel. Then a step that works. And the routing rank's own death: serving ranks stop, and nothing claims that the conversation is there.
- *Bad messages:* each field wrong, short, long, repeated, old; random bytes.
- *Memory:* one byte below and at the budget on each host, also while cancelled work ends.
- *Hello:* each thing that can differ; a pick that can't fit.

## Order

| | What | Needs |
| ---- | ---- | ---- |
| 1 | Messages, ownership file, transport, in-process transport | CPU only |
| 2 | Routing and serving ranks on the CPU, all tests above | CPU only |
| 3 | Expert fixtures on each host | Free hosts |
| 4 | RDMA, the cases of [step 1](01-baseline.md), a pulled cable, the workloads | Free hosts |

## Not in this plan

A tool that makes the ownership file, copies of experts, several links, moving work, splitting conversations, or a routing rank that changes (step 11).
