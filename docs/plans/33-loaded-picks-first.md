# Loaded picks first

A rank's experts for one layer run as one group: `moe_experts` waits for every lease before the first product. When one expert is still
being read, the others' picks wait with it, and the GPU does nothing. This plan runs the picks whose experts are loaded first, while the
rest are read, then the rest, with each pick's bytes unchanged. It is an experiment: off by default, and kept only if two hosts decode
faster with it.

## Where the time goes today

| Rank | What runs while a layer's reads are outstanding |
| ---- | ---- |
| The routing rank | The shared expert, placed before `MoeLocal` ([plan 3](03-expert-parallel.md)), and the peers' requests |
| A serving rank | Nothing: `answer` commits one batch that waits for all of its request's leases |

The split can win at most the loaded group's GPU time, and only for requests that have both kinds of pick. For a decoded row that time
is mostly reading weights: about 14 MB a record ([plan 20](20-experts-on-the-gpu.md#metals-loading-queue)), so a few records come to the
order of 0.1 ms. This is an estimate, not a measurement. Plan 20's synthetic chain, with a 2.4 ms sleep standing in for each load, took
13 to 17% less time when it started the experts it had. Part of that came from not waiting for the route on the host, which a serving
rank doesn't do anyway. Real reads and whole-model decode haven't been measured.

## The change

**One split, from one snapshot.** Once `needed` has asked the store for every expert of the call, each lease is *ready* if its load has
succeeded (`loaded().poll()`, as `counted` reads it), and *waiting* otherwise; a failed load waits, so its error comes back as today.
A load that ends after the snapshot is in the waiting group, and its wait is already satisfied.

**Two groups, put back in order.** If both groups have picks, each runs as its own `RunsExperts::experts` call into rows of its own:
the ready group first, then the waiting one, whose waits cover only its own leases. The queue worker commits what comes before a wait
while it waits, so the ready group runs during the reads without any change to the worker. `CopyRows::copy_rows` then copies each
expert's run of rows, in expert order, into the call's output. If either group is empty, it is one call, as today.

**One function, both ranks.** It sits next to `RunsExperts` in `rheon-layers-moe`, for backends with `MoeCombine + CopyRows`, and
`MoeLocal` (`pass.rs`) and `answer` (`serve.rs`) call it. Nothing else changes: not the request or reply format, the combine, the
store, or any model crate. The split happens before routing results are combined and doesn't depend on how the router scores or how a
family combines, so it holds for any family's experts that run through `RunsExperts`.

**Same bytes, or no split.** Which picks are ready depends on timing, so each pick's output must not depend on which other picks
share its call. `Fused` arithmetic promises this already: "many rows at once are no different from each alone". For `Stored` and
`Rounded` it is unproven. A backend says which arithmetic it splits, as `MoeRouted::takes` says which lists it runs. For the rest the
function runs one group.

**A setting.** `engine.loaded_first`, off by default, in the ready-made settings, for both ranks.

## Order

| | What | Shows |
| ---- | ---- | ---- |
| 1 | The split test on each backend's `moe_experts` | For each arithmetic, dense and affine, `f32` and `bf16`, one row and prompt rows (expert counts across the fused kernel's lane boundary): every split into two groups, put back with `copy_rows`, gives the bytes of one call. CPU everywhere; Metal on macOS; CUDA ignored without a device. Decides which arithmetic may split. If `Fused` fails on Metal, the plan stops here |
| 2 | The function and the setting | A made-up GLM-5 on 2 and 3 emulated ranks with uneven budgets, with a reader that holds chosen loads until released, so that splits happen where the test says: logits bitwise equal with the setting on and off. Under arithmetic that doesn't split, one group |
| 3 | What the marks count | Requests that split, and the ready group's share of their picks. Where the queue keeps command-buffer times, when the ready group's GPU work ended against when the last load did |
| 4 | Measured on two hosts | See below |

## Measuring

`rheon::ready::glm5_flash` on two Apple silicon hosts, real reads from each host's disks, decoding after a short and a long prompt.
`loaded_first` off and on, runs alternating, with the same placement, store budgets, guesses and `host.awake`, as the
[measuring skill](../../.agents/skills/bench-protocol/SKILL.md) says: ms per token, and the same tokens in every pair. Beside it,
from the marks: how often requests split, the ready group's GPU time against the last load, and whether the routing rank's wait for
each reply (`answer`) gets shorter. Only that last one turns a busier serving GPU into time a user sees.

**Kept** if it is faster beyond the runs' spread with the same tokens; it is then on in the preset. Otherwise it stays off, and the
numbers go into [experts](../design/experts.md#why-measured) either way.

## Not in this plan

- **Starting the routing rank early on its device route (`MoeEarly`) for split layers.** That can also hide the route's trip to the
  host, but needs more: the preset's rule (`Faded`) keeps nothing for `OnDemand::kept`, as its `stays` is the default `false`. The early
  list has to hold only this rank's experts, and `moe_rest` would have to return each pick's output instead of the sum, for the combine
  across ranks. It gets a plan of its own if step 4 shows that loaded picks pay.
- **More than two groups,** each started as its reads end. Only if step 4 shows a long tail after the ready group, weighed against
  the launches and commits each group adds.
- **Prompts,** where expert work is larger and the split may pay more, measured once decode is.
