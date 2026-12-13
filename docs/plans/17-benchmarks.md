# Benchmarks

The start of the [scoreboard](00-numbers-and-speed.md#measure-first-then-experiment). It times one part of a model, on any engine that takes part. Its first case is one layer's experts for one token, on rheon and MLX. Whole runs ([workloads](01-baseline.md#workloads)) come later, through the same programs.

**Done when** one command compares rheon with MLX on that case, checks both, and says how sure it is. Anyone can add a case, an engine, or a part of their own, without changing the harness.

## Two kinds of programs

| | What | Knows |
| ---- | ---- | ---- |
| **Driver** | Reads the settings, starts engines, decides the order, compares | No engine, no model, no GPU |
| **Engine** | Prepares a case, runs it when told, and answers with times and results | One engine |

They talk over the engine's standard input and output, a JSON document per line. So an engine may be in any language, and rheon doesn't depend on MLX.

| Driver says | Engine answers |
| ---- | ---- |
| `hello` | Its name, versions and device |
| `prepare`, with a case | What it will run (kernels, types, compiled or not, memory), or that it can't, and why |
| `run`, with how many samples | Every sample's id and times, all at the end |
| `check`, with the same, and which to keep | The file with what each kept one made. All have to be there, once |
| `bye` | It ends |

- **A program has a deadline for every answer,** and for its end. Nothing that it started is left, also if the run is stopped with Ctrl-C (on Unix, unless it belongs to another user or left its process group).
- **A run counts only if the engine says the same** about itself and what it runs as when it was checked.
- **One `run` per block.** Nothing is said, written or read while samples run. The driver reads the engine's error output all along, so a full pipe can't set the pace.
- **One engine is loaded at a time**, as two don't fit in memory and disturb each other.
- **A case that an engine can't run is *not run*, with the reason.** It's never left out.

## A case

```toml
compare = [["mlx-graph", "rheon"], ["mlx-host", "rheon"], ["rheon", "rheon"]]

[engine.rheon]
command = ["bench/target/release/engine", "metal"]

[kind.routed-experts]
generate = ["bench/target/release/experts", "generate"]
check = ["bench/target/release/experts", "check"]

[[case]]
name = "experts-1"
kind = "routed-experts"
samples = { warm_up = 160, timed = 160, gap_us = 0 }

[case.with]
sizes = { hidden = 4096, inner = 2048, experts = 288, top = 8, rows = 1 }
formula = "swiglu-1"
clamp = 10.0
activations = "bf16"
weights = { bits = 4, group = 64, scales = "bf16" }
weight_rounding = "stored"
combine = "by-id-1"
picks = "any"
seed = 1

[case.sweep]
"samples.gap_us" = [0, 3000]
```

- A case is sizes and settings. It names no model.
- `kind` says what an engine has to do. What is under `with` belongs to that kind, and the driver passes it on as it is.
- **Everything that decides the answer is in the case:** formula, clamp, types, where weights are rounded, the order of adding up. A formula has a version and a definition:

| Name | Means (`T` is the type of activations, and everything is rounded to it where it says `T`) |
| ---- | ---- |
| `swiglu-1` | `g = min(T(x · gate), T(clamp))`, `u = max(min(T(x · up), T(clamp)), -T(clamp))`, `T(T(T(silu(g)) · u) · down)`. Products are accumulated in `f32` |
| `by-id-1` | From the lowest expert id up: `sum = T(sum + T(weight · output))`, from zero |

An engine that can't do exactly that says what it does instead. It's compared, with the difference in the report, as long as its result is within the limits.

- `sweep` is the only place where a list means several cases. So a setting may itself be a list. Each combination is a case, and the path has to be there already.
- Settings are read [in layers](15-composable-models.md#settings), then strictly: files, then `--set path=value`. What nobody read is listed, and noted in the results.

**Inputs are made once**, by the kind's generator: weights, rows, and a *trace*, which is each sample's picks and their weights. They go into safetensors files, with their hashes. Every engine reads the same files.

- A generator and a checker are programs too, so a kind can be written in any language. A kind without a checker is shown as *not checked*.
- Inputs are made apart and put in place whole, so half-made ones are never used, and two runs may make the same ones. Those that are there are used again, if their hashes are the same. Otherwise the run ends.
- Values are drawn so that nothing overflows or turns to zero.
- Picks: any experts, mostly the same few, or from a recorded file, which stays outside the repository.

## The first kind: routed experts

| | Timed? |
| ---- | ---- |
| Weights, activations, picks and their weights are in the GPU's memory. Earlier work has ended. Every expert is loaded | Before |
| *The engine starts* | |
| Reading the route on the CPU, finding experts, building or recording the work, sorting if the engine does, submitting | Yes |
| The GPU's work: experts, then combined into rows | Yes |
| The CPU knows that the rows are done | Yes |
| *The engine stops* | |
| Reading the rows, messages, the gap before the next sample | After |

- The result is **made anew** for every sample, as a lazy engine that has made it already would time nothing. The one before is cleared away outside the timer. Named pieces are taken only in the diagnostic run, as they cost time.
- Both start from the same `f32` weights of picks. MLX adds up in `f32`, in the order of picks; rheon as the case says. Python's collector is off while MLX runs.
- Nothing is loaded while timing, and an engine shows that. What it *is* about is an expert call in which every expert is there. It doesn't measure loading.
- Picks are given, so routers aren't timed. A router is another case.

| Engine | What it runs | Answers |
| ---- | ---- | ---- |
| `mlx-graph` | MLX's indexed product over stacked experts, as MLX-LM does it. The CPU never sees the route | How fast a layer that fits in memory can be |
| `mlx-host` | Reads the route on the CPU and maps experts to places in a pool, then the same | What it costs when the CPU has to look |
| `rheon` | Reads the route, finds the experts, records, submits, with any `RunsExperts` | What we have |

**MLX gets its normal path:** a pinned version of MLX, and what MLX-LM's expert layer does, without its other parts: compiled and fused as it does it, sorted from 64 picks on, its grouped kernel wherever it chooses that (with 288 experts and 8 picks, from 144 rows in version 0.32.4). `prepare` says which path ran. Stacks are made once, before. Sorting and mapping are part of a sample.

The two MLX engines are always shown together. Neither is the prototype, whose 2 ms had more in it. MLX is called from Python and rheon from Rust. Elapsed has both in it, and the report says so.

**Later cases** vary rows (2, 4, 8, 32, 256, where engines take other paths), bits, and storage mixed in a layer.

## What is timed

| Number | What |
| ---- | ---- |
| **Elapsed** (the main one) | From *starts* to *stops*, above, by the engine's own clock |
| **On the GPU** | Each command buffer's start and end: their sum, and from the first start to the last end. "None" and "failed" are said, never zero |
| **On the CPU** | Named pieces: route, lookup, record, wait. Work on another thread overlaps the wait, so pieces aren't added up across threads |
| **The gap** | From the end of one sample to the start of the next, as it really was. `gap_us` is only what was asked for |

- **Elapsed is the only number that engines are compared by,** from runs without GPU times. A second, paired run has them, and explains.
- For rheon on Metal, a queue may note GPU times (`new_timed_queue`). They are read in the existing completion handler, before the completion is published, and kept under the batch's id. A batch can have several buffers. `engine metal-times` has them.
- Results with and without GPU times are the same bytes, and their cost is measured.
- **Also recorded:** different experts and bytes that were touched, how often they come again, MLX's peak memory. A load while timing is a failure.

A layer has 3.8 GiB of weights, and eight different experts are 108 MiB of it. How often experts come again decides how much may come from a cache. Neither number says what really did.

**A gap** lets the GPU slow down, as it may between a decoder's steps. It is an *idle gap*, and not yet what decoding does. For that, it's calibrated later against a real run's gaps and clock.

## Right, or it doesn't count

Checked in a pass of its own, without timing. It starts as a block does and runs *every* sample of the trace in order, warm-up too, and keeps the output of the chosen ones at once. Running only those could hide what the sample before left behind. Chosen are samples where picks change, repeat, or cross a boundary of the engine's grouping, the first and the last. A wrong place or an old slot may show in only some.

| | |
| ---- | ---- |
| **Exact answer** | `f64`, by a program of its own, from the same weights. It shares only the reading of files with rheon's engine |
| **Limit** | For a whole expert and its combination, with a small absolute floor. Set on other inputs than those it is used on |
| **Also** | Right number of rows, all finite, the rows in their places |

- A result outside its limit is *wrong*. Its times are kept, and shown in no comparison.
- How far each engine is from the exact answer is shown beside its time.
- Since picks are given, this shows that they were used rightly. It shows nothing about choosing.

## Comparing

As in [plan 1](01-baseline.md#comparing-a-and-b), with these choices:

| | |
| ---- | ---- |
| **Before** | An engine is compared with itself. Then the number of blocks, what is left out and why, when to stop, and which gain counts, are written down |
| **A block** | Two engines, the same part of the trace, AB or BA. Both orders are equally frequent, in an order drawn from a seed |
| **Its number** | `log(median B / median A)`. Below zero, B is faster |
| **The interval** | 95% of the mean, over blocks (Student's t). *Faster* or *slower*, if all of it is by enough. *No difference that is worth anything*, if none of it is. *Faster*, not known whether by enough, if it stays on one side of equal. Otherwise *not known yet* |
| **p95** | From all samples, with an interval that draws whole blocks |

With more than two engines, each pair that is asked for is compared on its own.

- **No verdict** if a block is lost, whatever the reason, or if the run wasn't finished. Who fails on slow blocks mustn't win on the others. The times are shown all the same, without a ratio.
- **An engine that measures more than time** is marked `diagnostic`, and compared with nobody.
- `settle_ms` waits before each half. The check comes before, so the first block isn't the host's first work.

## The host

A run records, at its start, at its end, and before each half of a block: load and the busiest programs, memory pressure and swap, power source and thermal state. Also versions of the system, engines and code (with "dirty" if it isn't a commit).

- GPU clock and power need rights that a program may not have. `sampler` in the settings is a command that is run alongside, whose output is kept.
- A run doesn't start on a busy host, unless told to. `max_load` says what busy means. Without it, nothing is busy.
- **The harness uses no GPU.** What an engine uses is up to its command, and a run starts only the engines that are compared. Tests and CI run on the CPU and with invented engines.

## Results

One folder per run. It's never changed afterwards.

| File | Holds |
| ---- | ---- |
| `run.json` | Settings, decisions, inputs' hashes, host, order |
| `blocks.jsonl` | A line for each engine's half of a block, with all its samples, in the order they ran, and the host before it |
| `outputs/` | What each engine's kept samples made |
| `report.md` | The comparison, made from the other two. It can be made again |

Files have a version. A reader that doesn't know it refuses.

## Your own parts

| You want to time | You write |
| ---- | ---- |
| Another expert, or way to run one | A program of a few lines: `serve(RheonExperts::<MyExperts, B>::new(backend))` |
| Another engine | A program that answers the five messages |
| Another kind of work | Its settings, a generator and a checker, and engines that know it |

```rust
/// One engine. Its program calls `serve`.
pub trait Engine {
    fn hello(&self) -> Hello;
    fn prepare(&mut self, case: &Case) -> Result<Prepared, NotRun>;
    /// Runs one sample. `times` has the clock, and takes named pieces.
    fn sample(&mut self, id: usize, times: &mut Times) -> Result<()>;
    fn output(&mut self, id: usize, to: &Path) -> Result<()>;
    /// What was counted: loads, bytes, peak memory.
    fn counters(&self) -> BTreeMap<String, f64>;
}
```

The driver needs only what an engine answers. So a made-up kind works, and so does an engine nobody thought of.

## Crates

| Crate | Holds |
| ---- | ---- |
| `rheon-bench` | Settings, messages, `serve`, comparing, reports, the driver. Depends on no backend |
| `bench/` (outside the workspace) | The kind's generator and checker (`experts`); rheon's engine for Metal and the CPU (`engine`); `mlx_experts.py`, with pinned versions; `experts.toml`, the first case |

Neither is in a build that doesn't ask for it.

## Tests, all without a GPU

| | Shows |
| ---- | ---- |
| Invented engines with known times: equal, 5% apart, noisy, drifting, one slow block | Found, not found, and *not known yet*, as often as they should be |
| An engine that is wrong in one middle sample, hangs, dies, fills its error output, answers nonsense or too little, or uses an old result | Told apart, and the others still run |
| The CPU engine at tiny sizes, every kind of picks | The right result; a planted wrong one is refused |
| A foreign kind, and an engine in Python, in the test's own folder | Nothing in the harness changes |
| Inputs from one seed twice; a report made again | The same bytes |
| Invented runs with a known gain, 400 of them | The interval has the truth in about 95 of 100 |

## Order

| | What | Needs |
| ---- | ---- | ---- |
| 1 | Messages, driver, settings, comparing, reports, with invented engines | Done |
| 2 | Routed experts: generator, checker, `rheon` on the CPU | Done |
| 3 | `rheon` on Metal, and MLX's two engines: one row, 4 bits | Done |
| 4 | First results: each engine against itself, then the pairs | Done, below |

**Later, each on its own:** more rows, bits and mixed storage, routers, attention before the experts, gaps as in decoding, recorded picks, real weights, one product, one long prompt, loading from disk, two hosts, workloads, marks in the engine, energy, history and alarms.

## First results

As the case has it, on an Apple M4 Pro (48 GB), display off, 10 paired blocks. All answers were within the limit.

| Time ÷ MLX's (`mlx-graph`) | Back to back | After a pause |
| ---- | ---- | ---- |
| `rheon` | 1.108 (1.101 to 1.114) | 1.128 (1.092 to 1.166) |
| `rheon-kept` | **1.064** (1.057 to 1.072) | 1.013 (0.996 to 1.031) |
| Each engine against itself | 1.000, 1.001 | 1.005, 1.003 |

`rheon` next to `mlx-host` is 1.106 and 1.122: that engine is as fast as `mlx-graph` here.

**What this leaves out:** picks are given before the clock starts. So no engine waits for a router that runs on the GPU. In a model, rheon does, once per layer, and `mlx-graph` doesn't. A chain of layers is measured in [plan 20](20-experts-on-the-gpu.md#what-was-measured), with a program that isn't part of the harness yet.

More are in [plan 19](19-metal-launches.md#what-was-measured), which came of earlier ones. What they taught about measuring:

| | |
| ---- | ---- |
| **Warm-up** | 64 samples were too few. The GPU's clock settles within about 160, so that many aren't timed |
| **Display** | Off. An animated screen saver was on during the first run. That and the short warm-up made rheon look 8 to 10% slower next to MLX than it was |
| **Limit** | 0.03 was set before. rheon is 0.0079 from the exact answer here, MLX 0.0052 |

## Not decided

| | Choices |
| ---- | ---- |
| What gain counts as worth it | 5% in elapsed, to begin with |
| How many blocks | After each engine against itself |
| How far a result may be from the exact answer | From other inputs, before the case is run |
