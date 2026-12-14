# Loading experts

Step 6 of the [roadmap](../roadmap.md). The model is larger than memory, so some experts are read from disk when they are needed,
while the GPU often waits. The goal isn't faster reading but **less waiting**: how long a token was held up because a load wasn't
done. For the first target one expert is 14.2 MB, 2.4 ms at 6 GB/s in the ideal case, and a token uses 8 experts in each of 42
layers.

**Built.** [Expert streaming](../design/experts.md#expert-streaming): reads straight into slots by threads, in pieces, what is
needed first; rules of what to keep that count rows and fade; guesses of the next layers' experts on one host and on several, a
prompt's next layer read ahead; several disks; contiguous copies, recording and replay. [What each is
worth](../design/experts.md#why-measured) is measured. Metal's own loading queue was tried and
[dropped](../benchmarks/experts/metals-loading-queue.md).

What follows is open, the first look first: the [baseline of a full pool](#choosing-victims-in-a-full-pool) is the cheapest.

## Choosing victims in a full pool

**Open.** At `8b0462a`, `Shared::reserve` locks the pool for `place`. For each distinct miss,
`Pool::next_free` walks the slots, collecting eligible positions and keys. On a full pool `Faded` then
scans the keys again. With M misses and S slots that can take O(M × S) work under the lock.

- Establish the baseline first. In a release build use CPU `OnDemand` with `Faded`, all slots kept ready,
  16-byte records and 43 layers. Time hits and single misses separately over 256, 1,024, 2,696, 3,268 and
  6,536 full slots, five runs of 1,000 calls each. Then vary misses per call and contention. Record revision,
  allocations, slots examined, lock wait and hold time. Time `update_ready` separately when readiness varies.
- Compare selecting several victims in one pass with maintaining an index. Charge for index updates and
  memory. A layer's clock advances even for experts it didn't use. Check both fading rates and rank changes
  among untouched entries. Keep the sequential path for arbitrary stateful `Keep` rules. Recheck
  `Slot::is_busy` before assignment. Leases and queued device uses can end outside the pool lock.
- Compare victim order at fixed events, including ties by slot, hits pinned before eviction, loading and
  leased slots, free and failed slots, duplicates, demand promotion, abandoned guesses, partial prefetch
  and `Pinned`. Check the counts after each request. Use the [real store replay](../design/experts.md#recording-and-replay)
  and paired live decodes with identical routes. Report exposed waits, misses, output equality and token
  latency. Only time on the critical path can be saved.

Coordinate shared replacement primitives with [plan 35](35-backward.md). Keep fading by expert layer
and demand counts in the expert policy.

## Choosing a disk

**Open.** In `Disks` at `8b0462a`, both part and whole-record reads call `least_busy` before `Busy::of`.
Several workers can see the same minimum. One piece counts once even when it takes several file reads.

1. Keep today's first-on-ties count as the control. First make choosing and reserving one operation among
   eligible sources. Then compare outstanding bytes and predicted finish time from measured service by size
   and queue depth. Vary tie breaking separately. Release each reservation on success, error or cancellation.
2. Synchronize competing workers on a fake disk. Reverse the source order, vary rates and latency, give one
   source only some experts and mix contiguous and scattered pieces. Check assigned work and final counts.
3. Replay the same loads on asymmetric disks, then alternate live runs. Sweep pieces below and above the
   presets' 512 KiB, with guesses off and on. Report bytes requested and read per source, queue depth,
   demand p50/p95/p99 wait, wasted guesses, throughput and time per kept token. Check slot bytes and qualified
   outputs. Keep the simpler rule if gains disappear in whole runs. [Read failures](43-mirror-failover.md)
   have their own tests.

If plan 41's KV backing shares a device with experts, include both clients in the device's outstanding
work. Preserve its queue priority for demand and writes needed to free slots. Test contention separately.

## Masks

A mask that the user gives hides experts: they are never picked, read or kept. It composes with any store. Answers are equal to a
reference run with the same mask, and hidden experts are never read, both tested. Choosing a mask is
[another step](13-may-change-answers.md).

## Replay

What decides between rules and guesses. Today's [replay](../design/experts.md#recording-and-replay) asks what was asked at the
recorded times.

**Its clock has to react** ([plan 44](44-decode-cost.md) builds it). If a rule saves a millisecond, the next layer asks a
millisecond earlier. So times are worked out again from what depends on what: which experts were needed, which were guessed and
when that guess could first be made, how long computing took, when slots were free again, and what other hosts did. A pretend disk
gets its speed, and how that changes with many reads at once and while memory is short, from measurements of the real one.

Two limits show whether an idea can be worth it:

| Limit | Meaning | Careful |
| ---- | ---- | ---- |
| **Fewest loads** | A rule that knows the future | Too good to be true: it ignores slots that are in use |
| **No waiting** | Every needed expert is there at once | Too good as well: it takes no time, disk or slots |

What guesses can *really* save is found by charging them for all of that. Replays are checked against live runs before they decide
anything. Rules are tuned on some recordings and judged on others.

## What to keep (10)

`Faded` is the default by [runs of two prompts](../benchmarks/experts/reading.md#rules-that-count-a-prompts-rows); it and
`Popular` were [replayed](../benchmarks/experts/rules-replayed.md) on one session, by loads alone. Open: more recordings, and
waits instead of loads; `Popular`, which no builder's setting makes, in an engine.

## Guesses (9)

- **The next token's experts.** How much could perfect guesses save, by replay? Guesses start simple: the last token's experts,
  and the model's own router on an earlier state. Early layers [repeat only 5 to 6%](../benchmarks/experts/where-loading-waits.md)
  of their picks, and nothing guesses ahead of the first layer with experts or the extra one. Making a guess costs time too, and
  that is counted. A trained guesser is built only if replay says it would pay.
- **Fewer guesses under way when they are wrong,** instead of fixed counts.
- **Room that guesses may not take.** Today a guess may drop any expert that nothing uses, and is let go of only when what is
  needed finds no room.

## Reading ahead in prompts (8)

While one layer runs, a prompt reads all that a host runs of the next one: [13.9 s for 17.3](../benchmarks/experts/reading.md) on
283 tokens. How many experts of a layer a large chunk really uses isn't counted, nor whether there are free slots while a layer
runs. If a chunk uses few, or room is short:

- read ahead only into slots that are free, after what the current layer needs;
- hold to the [limit on what prompts may replace](04-turns-and-prefixes.md#short-follow-ups-11).

Tests: sparse picks, unequal owners, one slot, a failed guess that nobody needed.

## Experts used together, side by side on disk (14)

Does it help at 14 MB each? A small program answers. A [contiguous copy](../design/experts.md#contiguous-copies) keeps each expert
together; ordering experts by use goes further.

## Not measured, or not explained

- What steps of 3 to 127 rows, such as short follow-ups, pay for guessing up to 8 experts a row.
- Why `Disks` was [slower in whole runs](../benchmarks/experts/reading.md#disks-against-the-trials-reader) than the trial's
  reader, by about 2 ms a token, and whether it still is since reads are of whole blocks.
- How long a needed read waits while the disk is busy: reads that the disk already has still come first.
- Guesses of Qwen4's experts on two hosts whose stores don't hold them all. On one host they [gain
  little](../benchmarks/experts/guesses-on-one-host.md).
- Why layers 26 to 28 are [hard to guess](../benchmarks/experts/later-layers-routers.md) from far.

## Tests

- *Same answers* with each idea on and off, few and many slots, one and several hosts.
- *Generated orders* of request, read, failure, cancel, drop and reuse, on a pretend disk that is slow, fails and reorders. Each
  case has a test of its own today, not their mixtures, but one: a guess that is needed and then cancelled. Parts that overlap are
  read one after another, not refused. Late bytes never land in another expert.
- *Replay:* invented cases with known answers; a faster rule makes later requests come earlier; hand-checked limits.
- *Rules:* the same in replay and engine.

## Order

| | What | Needs |
| ---- | ---- | ---- |
| 1 | [Victims in a full pool](#choosing-victims-in-a-full-pool): its baseline; generated orders | CPU only |
| 2 | [A clock that reacts](#replay), its disk set from the real one's times while memory is short | CPU, then free hosts |
| 3 | Rules and guesses compared, by waits | More recordings |
| 4 | [Choosing a disk](#choosing-a-disk) | Free hosts |
| 5 | Reading ahead in prompts; order on disk | Free hosts |
| Any time | [Masks](#masks) | CPU only |
