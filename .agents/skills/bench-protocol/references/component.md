# Component measurements

## Compare forms

Use [`rheon-bench`](../../../../crates/rheon-bench/README.md) with the programs in `bench/`. Compare the engine with
itself to choose warm-up and block count. Generate the same inputs for each engine. Check outputs with independent
arithmetic or exact bytes in an untimed pass. The driver can compare unchecked cases. Label them and verify
correctness separately before drawing conclusions.

For kernels compare launch counts and fusion at production shapes, occupancy and scattered layouts. Rotate large
weights beyond GPU cache. Match real decode clocks and [keep-awake settings](../../../../docs/benchmarks/backends/keep-awake-launch-length.md).

## Interpret paired blocks

- Measure elapsed time until the host knows the result is ready. Instrumented GPU and phase times are diagnostic.
- The driver balances both orders by seed. Each block contributes one observation, the second named engine's median
  time divided by the first's on the same samples, whichever ran first. A ratio below one favors the second.
- [Statistics](../../../../crates/rheon-bench/src/stats.rs) use the mean log ratio and its Student's t 95% interval,
  converted back to ratios. Use `rheon-bench ratios <folder>` for unrounded values. Name both engines and
  `run.worth` (default 5%). Claim a worthwhile speedup only when the upper bound is below one and at most
  `1 - run.worth`.
  A failed block bars a verdict for that comparison. Retain the failed run and rerun in a fresh folder.
- Check the winner in the engine on both sides of dispatch thresholds, in decode and prefill where applicable.
  [Shared reads](../../../../docs/benchmarks/backends/shared-reads.md) tied at small row counts in the prototype
  but slowed one decode workload. Keep one form per shape where measurements cross. Follow the
  [retirement rule](../../../../AGENTS.md#reuse-and-structure) before removing an experiment.

## Run folder

| File | Contents |
| ---- | ---- |
| `run.json` | Format version, settings and unread keys, cases, host snapshots, completion, source revision if available and hashes of programs named by path. Bare names on `PATH` are omitted |
| `blocks.jsonl` | One line per half-block in actual order with case, arm, host state, samples or failure |
| `outputs/` | Untimed correctness samples when a checker is configured |
| `report.md` | Comparison written on completion. `rheon-bench report <folder>` regenerates it on stdout |

Check the recorded revision against what ran. A dirty suffix flags tracked changes. Readers reject unknown versions.
