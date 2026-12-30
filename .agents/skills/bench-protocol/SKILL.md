---
name: bench-protocol
description: Design, run, profile or report a Rheon performance comparison, from isolated kernels to whole models.
---

# Measure performance

| Task | Read when needed |
| ---- | ---- |
| Compare kernels, use `rheon-bench` or interpret paired results | [Component measurements](references/component.md) |
| Choose model controls, replay prompt sets or validate decode | [Whole-model runs](references/whole-model.md) |
| Publish numbers | [Results template](assets/results.md) and recording rules below |

## Before timing

1. Recover the best known settings and matching baseline from [measurement records](../../../docs/benchmarks/README.md)
   or the family crate's docs. Match workload, revisions, checkpoint, arithmetic, cache state and timing window.
   Explain differences. For a capability, change only that capability on the same hardware.
2. Establish correctness before comparing times. Give both arms the same tokens, as arms that may differ in the last
   digits can write different text and load different experts. Expect identical ids only where an arm just moves data or
   work between devices with the same kernels, unless a kernel changed on purpose. Check arithmetic changes separately against the reference.
3. Reserve the hosts and links. Confirm an idle GPU and keep compilation and unrelated work off the machines.
   Pilot each arm. Verify the actual path early with counters or traces of reads, launches and landings.
   Stop on a wrong path.

## Runs

Alternate arms across repetitions. Label cold and warmed runs and reproduce the starting cache state. Report
spread and sample count. Record peak memory per host, cache hits, disk bytes (requested, attributed or actual
pages) and power if sampled. Isolate a cause with a control before crediting it.

For profiling, pair the engine's start and end marks per layer or stage and take medians over many tokens.
Never report a residual from subtraction as a measurement. Check GPU clocks and busy time around host waits.

## Results

Keep each comparison in a fresh [run folder](references/component.md#run-folder) and leave it unchanged.
Lost blocks, unfinished runs and diagnostic arms get no comparative verdict. Preserve failures and raw evidence.

## Recording

Record the workload, source and checkpoint revisions, profile and arithmetic choices, settings, chip, memory,
topology, timing window, range and limitations. Put model results in the family crate's `docs/`, shared results
in `docs/benchmarks/<subject>/`. Index the record in the corresponding README. Link it from
[status](../../../docs/status.md), the design using it and dependent open steps. Keep private identifiers outside
the repository. Update old attributions when Rheon replaces another measurement tool.
