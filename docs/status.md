# rheon: where things stand

The one list of what is done, in progress, waiting and dropped. The [roadmap](roadmap.md) says in which order and why, and the plans say how. A change that moves something here updates this list too.

*Last checked: 2026-12-04.*

## What works today

| | CPU | Metal (GPU) |
| ---- | ---- | ---- |
| A whole GLM-5, small and made up | Yes | Yes: [piece 7](design.md#piece-7-residual-and-a-small-glm-5) |
| A whole Llama, small and made up | Yes | **No:** its attention is missing |
| A real checkpoint | Not run yet | Not run yet |
| GLM-5's parts | All | All, in both profiles. Not promised to be exact as a whole yet: [numbers](plans/00-numbers-and-speed.md) |
| Loading experts on demand, with rules of what to keep | Yes | Yes |
| From text to text: prompt, choosing a token, stopping | No | No |
| Several hosts | No | No |

## Roadmap steps

| Step | State | There | Missing |
| ---- | ---- | ---- | ---- |
| 0 [Numbers and speed](plans/00-numbers-and-speed.md) | In part | Native profile; GLM-5 on the CPU against its public code | Scoreboard, portability, accuracy limits as a contract |
| 1 [Baseline and checks](plans/01-baseline.md) | In part | [Benchmark harness](plans/17-benchmarks.md), and one case: a layer's experts against MLX | Captures, marks, the quality test. Needs the [maintainer's decisions](plans/01-baseline.md#for-the-maintainer-to-decide) |
| 1b [Composable models](plans/15-composable-models.md) | In part | [Experts and routing as parts](plans/16-expert-parts.md); states that layers share | Composed kernels on Metal; adapters; the rest of the slots |
| 2 [Plain engine](plans/02-plain-engine.md) | Not started | | All of it |
| 2b [A second model](plans/18-second-model.md) | In part | Its steps 1 to 4: settings, attention in steps, states, decoder, a whole Llama, all on the CPU | Its steps 5 and 6; Metal; a real checkpoint and its speed |
| 3 [Two hosts](plans/03-expert-parallel.md) | Not started | | All of it |
| 4 [Turns and prefixes](plans/04-turns-and-prefixes.md) | In part | Checkpoints and forks in memory | Sharing and dropping them |
| 5 [One routed layer](plans/05-routed-layer.md) | In part | [Launches](plans/19-metal-launches.md), [experts that the GPU finds](plans/20-experts-on-the-gpu.md), [rows in place](plans/22-rows-in-place.md) | [The rest of the microseconds](plans/21-microseconds.md); going on before it's known |
| 6 [Loading experts](plans/06-loading-experts.md) | In part | Rules of what to keep, replayed on a recording; memory that is kept ready; starting with what is loaded | Reads that don't hold up the request, reading ahead, real disk times |
| 7 to 14 | Not started | Plans | |

| [Metal piece](design.md#build-order) | State |
| ---- | ---- |
| 1 to 5: queues, products, `base`, `ffn`, `moe`, `ssm`, `attn` | Done |
| 6: rows in place | Done, by [plan 22](plans/22-rows-in-place.md). Caches with windows wait for attention on Metal that uses them |
| 7: hyper-connections, native attention, then a small GLM-5 | Done |
| 8: prompt chunks | Not started. Prompts run row by row |

## Now and next

| | What |
| ---- | ---- |
| **In progress** | Nothing |
| **Next** | By what [a model's layers](plans/21-microseconds.md#a-models-layers-measured) showed: fewer launches in latent attention (3), then delta attention and hyper-connections (5b, 5c), the router (6), joined experts' launches (6b, 6c), ranking (3b) |
| **Blocks whole-model numbers** | A real checkpoint that is loaded, and the decisions below |
| **Waits for a decision** | What the main speed number is; how much quality loss is acceptable; which tasks test it ([plan 1](plans/01-baseline.md#for-the-maintainer-to-decide)) |

## Measured, and kept

Details, machines and limits are in the plans. Nothing here is a whole model.

| What | Effect | Plan |
| ---- | ---- | ---- |
| Launches together, memory used again, one launch for all experts | A layer's experts: 1.33 to 1.06 times MLX's time | [19](plans/19-metal-launches.md) |
| Batches don't wait for what is done; the GPU finds its experts | 8 layers, all loaded: 1.41 to 1.02 times MLX's time | [20](plans/20-experts-on-the-gpu.md) |
| Starting with the experts that are loaded | 8 layers: 24 to 27% less time, and the same with none loaded | [20](plans/20-experts-on-the-gpu.md#way-2-as-built) |
| A model's layers, with GLM-5's sizes and made-up weights | 1.4 ms a layer with delta attention, 1.9 to 2.2 ms with latent attention. Nothing to compare with yet | [21](plans/21-microseconds.md#a-models-layers-measured) |
| Memory used again, as a setting, and next states that aren't cleared | Four delta layers: 5.80 to 4.81 ms. Without the setting, 5.19 | [21](plans/21-microseconds.md#memory-for-the-next-states-measured) |
| Rows stay where they are | One attention layer after 128,000 rows: 5.55 to 1.83 ms | [22](plans/22-rows-in-place.md) |
| Uses that fade, as a rule of what to keep | 5 to 12% fewer loads in most cases, 1% more in one | [6](plans/06-loading-experts.md) |

## Tried, and dropped or put off

| What | Why |
| ---- | ---- |
| Metal's loading queue ("fast I/O") | Dropped: scattered reads were slower, and errors were missed ([20](plans/20-experts-on-the-gpu.md#metals-loading-queue)) |
| Experts as slots in a few large buffers | Dropped: a table of addresses costs nothing that shows ([20](plans/20-experts-on-the-gpu.md#way-1-as-built)) |
| Keeping all weights, or all memory, ready for the GPU | No gain in a model whose experts are all loaded, with nothing else in memory ([21](plans/21-microseconds.md#a-models-layers-measured)). Popular experts stay ready, if that's set |
| Spinning, threads of the highest class, relaxed math, untracked memory | Dropped: no gain, or worse ([19](plans/19-metal-launches.md)) |
| A cache rule learned from how often experts came back | Not built: little gain, and worse at first ([6](plans/06-loading-experts.md)) |
| Several layers in one submission | Dropped: one is best ([20](plans/20-experts-on-the-gpu.md)) |
| Waiting on a shared event instead of a handler | Put off: 2 to 3% |
| A tail of free rows that one state owns | Replaced by a memory that knows its last row ([22](plans/22-rows-in-place.md)) |
| Going on into the next layer before it's known | Put off: needs its own numbers ([20](plans/20-experts-on-the-gpu.md#later-go-on-before-its-known)) |
| Loaded experts first (idea 38) | Not built: answers would depend on timing |
| MLX's runtime inside rheon | Not wanted. Its kernels are used |

## Ideas

The numbers are the roadmap's [ideas](roadmap.md#ideas).

| State | Ideas |
| ---- | ---- |
| Built | 10 rules of what to keep; 21 no interpreter; 22 experts found on the GPU; 23 fewer stops |
| In part | 26 fused kernels; 28 conversations kept in memory |
| Tried, not used | 13 disk straight to the GPU, by Metal's queue |
| Has a plan, not built | 1 to 9, 11, 12, 14, 16 to 18, 20, 24, 25, 27, 29 to 31, 33 to 35, 37, 40 |
| Its plan is still to be written | 15, 19 |
| Research | 36, 39 |
| Not rheon's (32), or not built (38) | 32, 38 |
