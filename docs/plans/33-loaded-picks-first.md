# Loaded picks first

A rank's experts for one layer run as one group: `moe_experts` waits for every lease before the first product. When one expert is still
being read, this request runs no expert product until it is in. This plan runs the picks whose experts are loaded first, while the rest
are read, then the rest, with each pick's bytes unchanged. It is an experiment: off by default, and on in the preset only if two hosts
decode faster with it.

## Where the time goes today

| Rank | What runs while a layer's reads are outstanding |
| ---- | ---- |
| The routing rank | The shared expert, placed before `MoeLocal` ([order](../design/cluster.md#expert-parallelism)), and the peers' requests |
| A serving rank | No expert product: `answer` commits one batch whose products wait for all of its request's leases |

The split can win at most the loaded group's GPU time, and only for requests that have both kinds of pick.

**Measured, then modelled.** On the two-host engine with the reference workload (a 283-token prompt, 128 greedy tokens, drafts and guesses on;
main at `d3c7044`, with every command buffer's times, `host.gpu_times`), two diagnostic runs joined each decoded layer's GPU
work on the routing rank with its store calls and the serving rank's request for it:

- 57% of the routing rank's decoded requests and 41% of the serving rank's had both kinds of pick: about 14 and 10 a token, with a
  median of 6 and 5 loaded experts, waiting 3.1 and 2.1 ms at the median for the rest.
- An expert took about 28.5 µs of GPU time on the routing host and 58 µs on the serving host (slopes fitted over whole groups), so
  a median loaded group runs in about 0.17 ms on the routing rank and 0.29 ms on the serving rank, well inside the wait.
- A model of each layer: each rank's experts end earlier by at most its loaded group's time and at most its wait, and the combine
  starts at the later of the local experts' end and the reply's arrival (from the serving GPU's end plus a calibrated delay). The
  split would save about 4.0 ms a token, about 4% of 95.5. Half the spread of nine unchanged runs is 1.2 ms. The model assumes the
  split's launches and copy cost nothing, and is an estimate for step 4 to test, not a bound.

[Paletted scales and biases](../design/experts.md#palettes) attack the same waits with more slots, and a prototype's estimate puts their saving a little
higher.
Running them first is a choice of experiment order; this plan's estimate is made again on top of their outcome before step 1.

## The change

**One classification, after the store has answered.** Once `needed` has the leases of every expert of the call, after its retry when
guesses pin the room, each lease is *ready* if its load has succeeded (`loaded().poll()`), and *waiting* otherwise. A failed load
waits, so its error comes back as today. The marks count from the same classification. A waiting load may have succeeded by the time the
queue worker reaches its wait; then that wait cuts nothing.

**Two calls, put back in order.** Whole `ExpertRows` move to one group or the other, once. If both groups have picks, each runs as
its own `RunsExperts::experts` call into rows of its own: the ready group first, then the waiting one, whose waits cover only its own
leases. One `CopyRows::copy_rows` then copies each expert's run of rows, in the original expert order, into the call's output. Both
calls and the copy are one `batch.atomically`, so an error while recording any of them leaves nothing of the others behind. Each call
retains its own leases until the batch ends, as today. If either group is empty, it is one call, as today.

**What overlaps.** The queue worker commits what comes before a wait that hasn't succeeded, prepares what follows, and commits that once
the wait succeeds. So the ready group can run during the reads with no change to the worker. Nothing guarantees it does: if every
load has succeeded when the worker gets there, nothing is cut, and the split only costs its extra launches and copy.

**A slot, with its requirements as bounds.** The split is a type, `LoadedFirst`, in a slot of the expert-parallel pass and the
serving loop; the default runs one call, as today, so backends without `CopyRows` and their entry points are unchanged.
`LoadedFirst` requires the runner to be `ExactExperts` and the backend to have `CopyRows`; other runners, such as `ByParts`, don't
compile with it (a compile-fail test). `ExactExperts` today promises that a pick's bytes don't depend on the other rows of the call.
The split needs more: nor on the other experts that serve the same row. `ExactMoe` and `ExactExperts` (which `Own` gets from it) say
so in their docs. Metal's `ExactMoe` claims it, but `picks_are_independent` gives each source row one expert, so step 1 establishes it.
Step 1 must pass for every path the slot enables, mixed arithmetic per matrix included. CUDA has both bounds, so it compiles with `LoadedFirst`, but nothing turns it on there until step 1
runs on a device. `MoeLocal` (`pass.rs`) and `answer` (`serve.rs`) call the slot.

**Built into the ready-made engine.** A ready-made engine's types are fixed, so a setting can't choose between two of them. The GLM-5
preset always takes `LoadedFirst`, which carries the setting's flag: off, it runs one call. Generic constructors keep the one-call
default. Each rank builds it from its catalog, checking `copies` for each layer's row width; a layer whose width it can't copy runs one
call.

**Families.** Only routed experts that run through `RunsExperts` are touched. Models that route no experts, such as Llama's dense
configurations, see no change. Models that do take it where their runner is exact: the GLM-5 and Qwen presets choose the backend's own kernels
(`Own`), which are. A preset that chooses `ByParts`, for any expert kind with a `Formula`, keeps one call. The router, the
combine and a family's combine order don't change, so neither do their contracts.

**A setting.** `engine.loaded_experts_first`, false by default in the shared settings, passed explicitly to the routing pass and to
the serving loop. It covers decode and prompts alike.

## Order

| | What | Shows |
| ---- | ---- | ---- |
| 1 | The split test, extending `picks_are_independent` and its CPU counterpart | Splits of whole experts, then put back with `copy_rows`, give each pick's raw bytes of one call, before the combine. Cases: interleaved unlike layouts, where taking out the middle expert joins two runs of alike matrices, or switches the inputs between taken and direct rows; 3, 4 and 5 picks per expert, across the fused kernel's lanes; repeated source rows; dense, stored, rounded and fused weights where each is supported, and [paletted](../design/experts.md#palettes) ones if they have landed, in `f32` and `bf16`. CPU and Metal; CUDA stays unqualified until it runs on a device. If `Fused` fails on Metal, the plan stops here |
| 2 | `LoadedFirst`, the setting, and the failure tests | Unit tests: a waiting lease that has already failed, and one that fails later; a failure in the ready group's work; the call's output untouched after a failed load; one failed reply on a serving rank; slots reused afterwards. The compile-fail test. Then a made-up GLM-5 on 2 and 3 emulated ranks with uneven budgets, reading through the store's worker threads: chosen experts loaded beforehand, the misses held until the classification is seen, the groups asserted on each rank, and logits bitwise equal with the setting on and off |
| 3 | What the marks count | Requests that split, and picks in each group, from the classification. For diagnostic runs, every command buffer's times (`host.gpu_times`): each batch's wait indices and GPU intervals against the last load's end, on the same host clock |
| 4 | Measured on two hosts | See below |

## Measuring

`rheon::ready::glm5_flash` on two Apple silicon hosts, real reads from each host's disks, as the
[measuring skill](../../.agents/skills/bench-protocol/SKILL.md) says: the repetitions, the decode window, the cache state, the bytes
read and the spread are recorded with the numbers.

- **Whether it pays:** decode after a short and a long prompt, `loaded_experts_first` off and on, runs alternating, with the same
  placement, store budgets, guesses and `host.awake`. Ms per token, and the same tokens in every pair.
- **What it costs:** one layer's resident picks with a fixed partition, one call against two calls and the copy: the extra launches,
  scratch and copy alone. Waits that have succeeded don't cut, so this leaves out the extra command buffer a live miss can add.
- **Where it comes from:** the setting on one rank at a time, and step 3's GPU intervals against when each load succeeded, stamped
  where the load ends; the host's later observation of it is only an upper bound. The routing rank's wait for a reply alone
  can't say: a faster reply may hide behind local work, and faster local work may reach the combine sooner with the same reply.
- **Prompts:** one long prompt, off and on, judged against the paired runs' spread, so that turning it on for decode loses nothing
  there.

If decode is faster beyond the spread, with the same tokens, and prompts lose nothing, the preset turns it on. Otherwise it stays
off. The numbers go into [`docs/benchmarks/experts/`](../benchmarks/experts/README.md) either way; the design's
[experts](../design/experts.md#why-measured) keeps the conclusion.

## Not in this plan

- **Starting the routing rank early on its device route (`MoeEarly`) for split layers.** That can also hide the route's trip to the
  host, but needs more: the preset's rule (`Faded`) keeps nothing for `OnDemand::kept`, as its `stays` is the default `false`. The early
  list has to hold only this rank's experts, and `moe_rest` would have to return each pick's output instead of the sum, for the combine
  across ranks. It gets a plan of its own if step 4 shows that loaded picks pay.
- **More than two groups,** each started as its reads end. Only if step 4 shows a long tail after the ready group, weighed against
  the launches and commits each group adds.
