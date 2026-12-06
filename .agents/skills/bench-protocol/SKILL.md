---
name: bench-protocol
description: Measure rheon's speed so the numbers can be trusted and compared - choosing arms, repeating and alternating runs, timing decode and prompt apart, and recording each number with its workload and revision. Use when benchmarking, profiling, comparing designs or engines, measuring a model on real hardware, or writing measured numbers into docs.
---

# Measuring

A number without its workload, revision and spread isn't evidence ([`AGENTS.md`](../../../AGENTS.md), "Verify before you use").

## Before timing

- **Same answers where they're owed.** Arms owe identical tokens when they share the checkpoint (or converted artifact), the token
  ids, the settings and the arithmetic profile, on paths and hosts qualified for the operations being moved
  ([Numbers and speed](../../../docs/plans/00-numbers-and-speed.md)); check that before comparing times. Equal token ids show equal
  tokens; a claim about logits or state bytes needs a direct comparison of those. A change of arithmetic (another rounding order, routing finished elsewhere) may part later in a long reply: qualify it
  apart, against the reference, not by equality with the old arm.
- **The intended path.** Confirm each arm runs what it claims with a counter or a trace (landings, reads, launches), not only its
  settings.
- **Measure alternatives alone before choosing.** For new device work, time each candidate design on the real sizes (one launch
  against several, fused against apart) and keep the winner, or one per shape where the measurements cross; remove what never wins. Use `bench/`'s kinds
  ([plan 17](../../../docs/plans/17-benchmarks.md)): a generator, an independent checker appropriate to the output (`f64` arithmetic,
  exact bytes), and the engine; a result counts only once checked. Use the real layout of the data (scattered segments, not one contiguous block) and launches big enough to fill the
  device.
- **Nothing else on the machine.** Confirm the GPU is idle; no compiling and no other GPU or disk work during timing runs. Short
  correctness tests may run beside long non-timing jobs.
- **Pilot first.** One short run of each arm to catch a broken arm before the long ones.
- **Hardware is data.** Describe hosts by public class (for example "an Apple silicon host with 64 GB"), never by a private name.

## Arms

Choose the arms the claim needs. To find them, list the ways the engine can run the checkpoint on the hardware at hand, including
those other families already use, not only the one expected to win:

| Axis | Values |
| ---- | ---- |
| Hosts | One; several (the split's shares) |
| Where experts live | Resident; preloaded; streamed from disk (with the cache room) |
| Precision | As stored; compressed at load |
| Optional capabilities | Each on and off (guessing ahead, prefetch, pieces) |

Include the fair baseline for each claim: one host streaming is the baseline for two hosts holding everything; all capabilities off
is the baseline for an ablation ladder (all on, then one off at a time).

## Runs

- Repeat each arm (three runs has been the norm) and alternate the arms (A B A B, or the order flipped per prompt), never all of one
  then all of the other.
- Say cold or warm: empty stores and files past the system's cache, or after a warm-up. Purge between cold runs.
- Time decode over a stated window (the last N tokens of a fixed-length reply). Keep the prompt's two numbers apart: cold time to
  first token, and warmed prompt throughput on a long prompt.
- Report ranges (or mean ± 95% interval with enough runs, p50 and p95 for many short timings), not single numbers.
- Record beside each time: peak memory per host, cache hit rates and disk bytes where experts or tables stream, power if sampled. Say
  whether disk bytes are requested, attributed or actual pages read.
- When a result surprises, add a control that isolates one cause before explaining it.
- Keep the raw logs; a reviewer should be able to recompute every number.
- One prompt is an anecdote: say so, and use a prompt set of several lengths and kinds for claims.

## Recording

Write each result into the plan step and [`docs/status.md`](../../../docs/status.md) in the same change:

- workload: prompt length and kind, tokens out, greedy or not;
- hardware by class and topology;
- the source revision and the checkpoint's revision;
- settings that differ from the defaults;
- the table of arms, with ranges;
- what it shows, in one or two sentences, and what isn't measured yet. Credit the whole path's gain until a control isolates the cause.

When rheon replaces an earlier tool for a number, update every doc that credits the old tool.

## Profiling

Profile before optimizing: per-layer and per-stage timing marks from the engine itself, medians over many tokens. Pair start and end
marks before subtracting; a residual from subtraction isn't a measurement. Check the GPU's clock and busy time when a change makes
things slower for no clear reason: host round trips can drop clocks.
