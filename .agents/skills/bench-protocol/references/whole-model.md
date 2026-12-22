# Whole-model runs

## Choose controls

- For a model that fits in memory, compare with MLX on the same host. For larger models, use the reference
  prototype if it runs the case, or Rheon's earlier engine. Identify comparisons that cannot run.
- For placement, compare one host with several. Record placement shares and which weights are resident,
  preloaded or read on demand. Separate the effect of extra cache room before crediting a link or kernel.
- Include relevant precisions, compressed layouts, single and batched sequences. For ablation include all off,
  all on, then remove one capability at a time from all on.

## Replay a workload

Use several prompt lengths and kinds for general claims. Label a single-prompt result accordingly.
[Prompt sets](../../../../bench/prompts/README.md) include `reference` and `mixed`. Record the set, prompt and
whether the input was text or kept ids. For GLM-5, formatting the `mixed` texts adds a system turn absent from
the earlier measurements. Use `--ids glm5` for those.

From the repository root, with `SET` a prompt directory and `A` and `B` fresh output directories, run each
arm separately with its own arguments. The following shows the command forms.

```text
.agents/skills/bench-protocol/scripts/run-set.sh SET A [--ids FAMILY] -- ARGS…
.agents/skills/bench-protocol/scripts/run-set.sh SET B [--ids FAMILY] -- ARGS…
python3 -I .agents/skills/bench-protocol/scripts/same-ids.py A B --set SET
```

The [runner](../scripts/run-set.sh) calls `rheon run` once per prompt. It keeps reply ids, reports, content, calls
and reasoning. The [comparison](../scripts/same-ids.py) checks every expected prompt with `--set`, catching two
runs that stopped at the same point. It also accepts two token files without `--set`.

## Time the engine

The caller schedules repetitions and records settings, revisions, host observations and run order alongside the raw
reports and ids. Three runs per arm is a common starting point. Alternate arms, reversing order across prompts.
For cold runs start with empty stores and purge the file cache between runs. Report the warm-up for warm runs.
Time decode over a fixed window of a fixed-length reply. Report cold first-token latency separately from warmed
prompt throughput. Give ranges, confidence intervals where supported, or p50 and p95 for many short timings.
