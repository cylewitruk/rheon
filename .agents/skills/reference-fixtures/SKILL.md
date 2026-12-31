---
name: reference-fixtures
description: Generate or verify Rheon fixtures, set numerical tolerances, compare cuts and placements or preserve existing model bytes during a change.
---

# Reference fixtures

Choose the claim before choosing the comparison. Use the specific guide for the work at hand.

| Task | Evidence |
| ---- | ---- |
| Establish what the model computes | [Generate fixtures](references/generators.md) from pinned authors' code on the same weights. The format defines compressed weights |
| Set a bound or investigate a different pick | [Calibrate tolerances](references/tolerances.md) separately from the inputs used to test them |
| Replace a loader, preserve outputs or investigate a skipped capture | [Record and verify baselines](references/baselines.md). Any set value of `RHEON_RECORD`, including `0`, overwrites expectations |
| Compare a real checkpoint too large for the reference | Cut to a few layers, remap tables and compare teacher-forced picks at reference precision. Inspect the first divergent margin and per-layer logits |

Record the actual arithmetic and hardware. Profiles have no version yet. [Accuracy](../../../docs/design/numbers.md#promises) is the only
promise. Replay checks recorded bytes on the original GPU kind and doesn't establish reference accuracy.
Use a capture only after two captures of the same run match byte for byte. Keep real checkpoint tensor
captures outside the repository.

## What to compare

Compare bytes for a repeated run on the same input, steps, seed, settings, version and hardware, and for work that only moves between
devices with the same kernels. Hold arithmetic and prior history fixed. Compare other cuts, batches, hosts and backends within the
operation's limit. A byte comparison may stay until a kernel needs the freedom. Loosen it only to a limit that was set before measuring.

- Cover output and retained state whole, unevenly cut, token by token and beside another sequence of
  different length. Check causality by changing a later token. Exercise checks kept wholly, partly or not at all,
  followed by a fork. Test recurrent state over long runs.
- Toggle one execution capability while keeping model options fixed. Test placement on varying emulated ranks
  with uneven budgets against one rank.
- Never loosen [what correctness needs](../../../docs/design/numbers.md#what-correctness-needs): shared decisions, a backward pass on its
  own forward's numbers, stored bytes, and rows that read no other conversation.
- Test below, at and past budgets, blocks and windows. Include empty and single rows, offsets past `u32`, ties,
  NaNs, infinities, signed zero and subnormals where relevant. Respect the contract for flushing and canonical NaNs.

## Device tests

Use [shared CPU comparisons](../../../crates/rheon-testing/src/ops.rs) and [device contracts](../../../crates/rheon-testing/src/contract.rs).
Vary output fills and choose inputs that expose a changed reduction order. Follow [device test rules](../../../AGENTS.md#working-in-this-repo)
and report which hardware actually ran. Bound waits and release held resources before assertions. Prove a bug or
comparison test fails under the corresponding mutation, away from timing runs.
