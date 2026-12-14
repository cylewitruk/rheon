# Predicting time per decoded token

**Planned.** Can a change in slots, disk speed or ownership be ranked before a live run?
[Critical paths](01-baseline.md#where-the-time-goes) explain a run. The [store replay](../design/experts.md#recording-and-replay)
reissues recorded calls at their original times. A prediction must also move later calls when earlier work changes:
this is the clock that reacts, which [plan 6](06-loading-experts.md#replay) asks of a replay.

## Build and check the prediction

1. Join store calls, releases and loads to device submissions and completions, exchanges and kept ids by step,
   layer and rank. Check clock alignment and mark overhead. Report unmatched intervals and dropped events.
   Include rejected guesses in wall time, counting only kept tokens in the denominator.
2. Fit service times from separate calibration runs by operation and shape, read size and queue depth, and
   message size and link. Start from known cache contents or replay a warm-up. For each candidate, repartition
   the original picks and recompute hits, evictions, prefetch and contention under its
   [budgets](02-plain-engine.md#sizing-the-expert-pool). Hold back observed misses and completion times for
   validation. Replay the [dependencies](06-loading-experts.md#replay) with each queue's capacity and order.
   A combine waits for the last required result. Charge only exposed waits, keeping queueing separate from
   service. Check serial, fully overlapping and changing last-rank examples by hand.
3. Freeze the fit and the error acceptable for the decision before testing. Hold out entire traces, including
   different prompts, context lengths, cache warmth and uneven placements. Predict time per kept token, tail
   latency, last rank and the speedup of paired changes. Report signed and absolute errors, uncertainty and
   wrong rankings against live runs and a simple bandwidth estimate. Leave changes inside the error unresolved.

## First use

Repeat [the comparison of paletted copies](../benchmarks/experts/paletted-two-hosts.md) on fixed routes. Keep plain and
paletted at equal slots, then allow the smaller records more slots at equal bytes. For the equal-slot pair,
time resident products on identical picks and replay identical misses without compute. In the model swap one
measured service curve at a time, then both. Check against the live pair and report the interaction and unexplained
time. Isolated GPU and disk savings can overlap.

Alternate arms from matched starting states. Where the layouts cannot coexist, bracket runs as it did
and report drift separately. Include sustained runs, logging clocks, thermal throttling and energy
over the same window on every participating host where available. Report joules per kept token, measurement scope,
workload, hardware class, settings and revisions. Use the validated range to inform [placement](11-more-hosts.md#1-better-shares).
