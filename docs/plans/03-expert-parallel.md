# Smallest expert parallelism

Step 3 of the [roadmap](../roadmap.md). The first target's experts (about 160 GiB) don't fit on one host. So hosts share them: each one keeps and computes its own experts. What travels is the data, not the weights.

This is the smallest version: every expert has one owner, and one host runs the rest of the model. Two unequal hosts are tested first. Nothing assumes two.

**Needs first:** the [plain engine](02-plain-engine.md). The [cluster rules](../design.md#cluster) and [Phase 4's gates](../design.md#phases) hold here too, and aren't repeated.

## Who does what

| Role | Holds | Does |
| ---- | ---- | ---- |
| **Lead** | All other weights, the conversation, its own experts | Attention, routing, its own experts, combining, picking tokens |
| **Helper** (one or more) | Its own experts and their settings (sizes, clamp) | Computes what it is asked for |

**Who owns what** is a file, written by hand at first. A host may own nothing. Every owner has to be reachable.

A helper never sees tokens or the conversation, only rows of numbers.

## One layer

1. The lead reads the route at the router's boundary, and splits the picks by owner.
2. It **queues** the helpers' parts, then starts its own. Queuing never waits. (In the prototype, sending later made one setup 15% slower.)
3. A thread per link sends what is queued and takes replies, by itself. It never waits for the GPU or for the lead.
4. Everyone loads the experts they miss and computes, in [waves](../design.md#piece-8-prompt-chunks) if needed. Nobody computes what someone else owns, in prompts or in writing.
5. When its own part and all checked replies are there, the lead combines them in the route's order, and adds the shared expert once.

A helper has two threads too: one for the link, which always hears a stop, and one that waits for the GPU.

**Why the answer doesn't change:**

- A pick's result doesn't depend on which others are computed with it.
- Helpers send *raw* results, one per pick. The lead applies weights and order.
- Every host uses the same arithmetic, by name and version. (In Replay, the choice of weights, which can differ for gate, up and down, is made once for the whole step and travels.)
- Each result says which row and which pick of that row it is for. Before combining, every pick has to be there exactly once.

**Checked first, on every host:** experts' results, at the layouts and sizes that will be used. Hosts that give the *same* bytes are [qualified](00-numbers-and-speed.md#promises) for experts, and for nothing else. Kinds of GPU may differ; results may not. If they do, the portable arithmetic is used, or ownership stays fixed and the promise is only made for that split.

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
- **One fragment at a time** per helper, to begin with.
- **Nothing received is trusted.** Sizes, layer, experts and rows are checked before use.
- Who asks isn't tied to who serves, so that other hosts can lead later.

## Who holds what, until when

Buffers are staging buffers of rheon's own. A reply is copied out once it is claimed and checked. (Writing straight into the GPU's memory comes later.)

| Ends with | The ticket | The request's buffer | The reply's buffer |
| ---- | ---- | ---- | ---- |
| **Success** | Reply claimed | Free after sending | Free after its copy |
| **Refusal** | Refusal claimed. The step fails | Free | Free |
| **Cancel** or a failure on the lead | What was sent is still claimed, then dropped. What wasn't sent is taken back | Free after sending | Free after the claim |
| **Stop:** a broken link, a late answer, a half-sent message | Failed once, on every host | Kept until the link says it is done with it, or is closed | The same |

- Every ticket ends exactly once, and everyone who waits for it hears how.
- The lead's clock keeps deadlines. A late answer stops the whole group, also hosts without a link to the helper. Taking it down has its own time limit.
- After a stop, the group is started anew before anything is tried again. If the lead's process still runs, the conversation is as it was before the step. If that process died, its conversation is gone (until [saving](../roadmap.md#order) exists).

## Memory

A limit on messages isn't a limit on memory. Each host's [budget](02-plain-engine.md#memory) counts:

| Host | Parts |
| ---- | ---- |
| Lead | Link slots; what is queued (two helpers may need the same row); all results until they are combined, and the copy that joins them; cancelled work that is still ending |
| Helper | Link slots; one request, its wave's scratch, and its reply |

## Code

| Crate | Holds |
| ---- | ---- |
| `rheon-topology` | Hosts, links and the ownership file. Only what this needs |
| `rheon-transport` | What a link can do |
| `rheon-transport-inproc` | Ranks in one process, for tests |
| `rheon-transport-jaccl` | RDMA over Thunderbolt, through `jaccl-rs` |
| `rheon-parallel-expert` | The rewrite of the plan, the lead's lowering, the helper's loop |

The rewrite exists as a test, where its two sides share a batch, and local experts come before the exchange. Here they run by themselves, and the exchange is queued first.

## Marks

Queued, sent, arrived, loads done, compute begin and end, reply sent, reply claimed. Each link estimates how far its clocks are apart, with the uncertainty.

## Tests

On the CPU with 1 to 4 ranks in one process:

- *Same answer* as the plain engine: ids, states, caches and each pick's bytes. Uneven budgets; a host that owns nothing; all picks with one owner; waves; shared experts; fragments in any order.
- *Only owners compute:* counted by host.
- *Progress:* one message at a time; a reply before the lead's own part starts; the lead waiting at the next router; a helper waiting for its GPU when a stop comes; ranks of random speed.
- *Every ending* in the table, at each point, with another ticket out: a helper that is silent but alive, a cut link, a helper that died, a refusal, a cancel. Then a step that works. And the lead's own death: helpers stop, and nothing claims that the conversation is there.
- *Bad messages:* each field wrong, short, long, repeated, old; random bytes.
- *Memory:* one byte below and at the budget on each host, also while cancelled work ends.
- *Hello:* each thing that can differ; a pick that can't fit.

## Order

| | What | Needs |
| ---- | ---- | ---- |
| 1 | Messages, ownership file, transport, in-process transport | CPU only |
| 2 | Lead and helper on the CPU, all tests above | CPU only |
| 3 | Expert fixtures on each host | Free hosts |
| 4 | RDMA, the cases of [step 1](01-baseline.md), a pulled cable, the workloads | Free hosts |

## Not in this plan

A tool that makes the ownership file, copies of experts, several links, moving work, splitting conversations, or a lead that changes (step 11).
