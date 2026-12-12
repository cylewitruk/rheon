# Reduce: fewer plans, copies, crates and features

rheon's first weeks built many pieces at once, on purpose: enough unlike models, backends, formats and stores to show where the
seams of a composable engine have to be. This plan is the pass after that. It corrects the documents, gives measurements and finished
plans a lasting home, shares test support, retires experiments that lost, folds crates and features that buy nothing, and measures
the headline numbers again. It builds nothing new, and for a configuration that is valid before and after it, it changes no output byte.

## Decided

By the maintainer, on 2026-12-12:

- **A crate is something a user chooses or leaves out:** a backend, a model family, a format, a store, a transport, a strategy.
  Contracts that are always used together are modules of one crate.
- **Features are a convenience of the facade.** Every crate can be depended on directly and composed through the engine's generics.
  Elsewhere a feature exists only where it keeps a dependency out of a build.
- **One `rheon-layers` crate** holds every built-in layer family, and nothing of a model or a model family.
- **Every crate has a readme:** what it is, how it is used, its state.
- **`rheon-backend-cuda` stays,** marked as a placeholder that has never run on a GPU. It is the third backend, there so that the
  backend contract is shaped by three unlike ones.
- **Measurements live in `docs/benchmarks/<subject>/`,** with a `README.md` as that subject's index.
- **Settings stay as they are read today:** a name no struct reads is listed in the run's report, not refused. Whether to refuse
  it is decided with the configuration design of [After this plan](#after-this-plan).
- **An experiment is retired only after it is verified:** independently, with every caller found and the record that shows it lost.
- **Kept:** the store's recording and replay, the Replay arithmetic profile, the plans not started, reads past the cache on Linux,
  and the facade's one-call conversation.
- **Put off until this plan is closed:** where training lives; the capability traits nothing implements; the three designs of
  [After this plan](#after-this-plan).

## What was found

An inventory of the tree at `deb038d`, by reading and name search; nothing was built or run for it. Every "unused" here is a
candidate, and every size an estimate, until a build and the tests agree.

| What | Found |
| ---- | ---- |
| Rust | About 227,000 tracked lines, 216,000 of them in 41 crates; tests are 59 to 63% of the three backends |
| Crates changed by one merged change | A median of 5, over the 77 of `main`'s 93 commits that touch code. `rheon-core` changed in 36, and in 13 of the 14 that changed `rheon-experts` |
| Features | 28 on the facade; 9 or 10 on each backend; `chat` on three model crates; none of the 41 crates has a readme |
| Plans | 42; a first reading finds 8 that may be ready to close |
| Headline numbers | GLM-5's decode stands in status as four figures from four comparisons; Qwen4's table was measured through programs since removed |
| The same test text twice | About 1,900 lines match between Metal's and CUDA's tests; one backend contract is tested in 2,264 lines over three backends |

## Rules of the round

- **Bytes stay, and the proof is frozen first.** [Step 1](#1-frozen) records what must not move before any code changes. A change
  then passes with no fixture in its diff and `RHEON_RECORD` absent from the environment, and says which device checks ran and where.
  Bytes a GPU made are checked only on the kind of GPU that recorded them; elsewhere the helper returns without a word today, so it
  first learns to report the skip, as [numbers](../design/numbers.md#testing-and-conformance) asks.
- **A test goes only with a named replacement,** or with the experiment it tested, when [step 4](#4-experiments-retired) retires
  that by name. Compile-fail doctests are listed apart from nextest's tests, and held to the same rule.
- **CI's own commands, before and after:** format, clippy on all targets and features, nextest, doctests, the feature job, a build
  with no features, both crates outside the workspace (`examples/foreign-expert`, `bench/`), and the Linux jobs.
- **Work in flight is left alone:** the transport over RDMA and DeepSeek-V4.1's real checkpoint, until they land.

## Done when

1. Every plan and each of its designed steps has a written disposition; each closed plan is in the [index](#a-plans-life); a link
   check over `docs/`, `README.md`, the skills and code comments passes.
2. Every performance claim that [status](../status.md) makes as current has a record under `docs/benchmarks/` with its workload,
   hardware class, arms, spread and revision, and appears once. A headline without one is measured again or withdrawn. Older
   records are kept as history, with what they lack named.
3. CI's whole matrix passes on every change, and each frozen test is still there, replaced by name, or retired with its experiment.
4. The crates and features of [step 5](#5-crates-and-features) are as decided, and every crate has its readme.

## Order

| | What | Waits for |
| ---- | ---- | ---- |
| 1 | [Frozen](#1-frozen) | Nothing |
| 2 | [The documents corrected](#2-the-documents-corrected), and a home for records and closed plans | Nothing: documents only |
| 3 | [Test support shared](#3-test-support-shared) | The whole freeze |
| 4 | [Experiments retired](#4-experiments-retired) | Step 3, so callers and coverage move first |
| 5 | [Crates and features](#5-crates-and-features) | Step 3 |
| 6 | [A readme for every crate](#6-a-readme-for-every-crate) | Step 5, so they describe the crates that stay |
| 7 | [Numbers measured again](#7-numbers-measured-again) | Steps 4 and 5 |
| 8 | [Plans closed](#8-plans-closed) | Steps 2 and 7 |

One pull request a row of a step's table, or a few rows that touch the same files. Numbers 42 to 44 belong to plans in a pull
request of their own; if they don't land first, this plan takes the next free number, as the agent guide says.

## 1. Frozen

Files that a later change is compared with:

| What | How |
| ---- | ---- |
| The tests that exist | nextest's list for the workspace, for no features, each feature alone and all, and for both outside crates; ignored tests with their reasons; the compile-fail doctests, apart |
| Reference outputs | The fixtures and recorded bytes as they are; for the families on real checkpoints, token ids of the reference prompts on each qualified profile |
| Feature and dependency graphs | `cargo tree` for normal and for dev dependencies, apart; build times and binary size of the `rheon` program |
| Speed, as a pilot | Step 7's arms, run once on the same hosts: it shows a regression early, and is not a claim |

## 2. The documents corrected

Corrections only; nothing is deleted in this step.

| Where | What it says | What is so |
| ---- | ---- | ---- |
| `README.md` | Two families, no real model run | Five families; two real checkpoints |
| [Roadmap](../roadmap.md) | Training planned; DeepSeek-V4.1 at step 3; paletted scales at step 4; adapters missing | [Status](../status.md) and the plans have each further |
| [Status](../status.md) | "Last checked" before thirteen later edits; finished work under "In progress"; Qwen4 "the same greedy picks as transformers" | The record has the prompt's picks and ten decoded tokens the same, then a difference |
| [Training](../design/training.md) | "None of this is built" | Backward plans, LoRA on three backends, a trainer |
| [Ready-made parts](../design/ready-made.md) | YaRN, sampling and adapters not built | All three are built |
| [Families](../design/families.md) | DeepSeek-V4.1 at its first steps, on the CPU | Whole on the CPU and Metal |
| [Crates](../design/crates.md) | No `rheon-sample` or `rheon-train`; the facade's "ready-made engines" | Both exist; the module holds the builder |
| [Overview](../design/overview.md) | Every crate but the backends has `#![forbid(unsafe_code)]` | The program, core, the disk reader, the RDMA transport and safetensors don't |
| [Cluster](../design/cluster.md) | The link over RDMA copies messages | The engine connects without copies |
| [Execution](../design/execution.md) | A 15% slowdown, as if rheon's | A prototype's; the roadmap says so |
| Older plans | "Lead" and "helper"; chip models | The routing and serving ranks; a hardware class |

**Records.** A plan's measurements are the primary record that the agent guide and the measuring skill ask for, so they outlive the
plan. A plan's measured sections move whole into `docs/benchmarks/<subject>/`: workload, hardware class, settings, each arm, spread,
what was not measured, and the revision where one was recorded. The subject's `README.md` indexes them; a design document keeps the
conclusion and links the record.

### A plan's life

Added to the agent guide; the port-model template and the two skills that say where results are written change with it.

- A plan is open while it has a designed step that isn't built, or is built and not measured as designed.
- **Every such step gets a written disposition** before its plan closes or is cut down: kept (the plan stays, cut down to it),
  moved to a named open plan, or dropped, which is the maintainer's yes for that step.
- A plan closes, or is cut down, in one change that moves its contracts into `docs/design/`, its records into `docs/benchmarks/`,
  and every link to it to the new place.
- `docs/plans/README.md` indexes closed plans: number, title, the change that closed it, and where its design and records are.
  Numbers are never reused.
- Code and its comments don't cite plans. The 17 lines that do are reworded as their plans close.

**The checklist.** This step's last piece: one row for each plan and each of its designed steps, read from the plan in full, with
its state and a proposed disposition, for the maintainer to mark. [Step 8](#8-plans-closed) applies it.

## 3. Test support shared

- **One tests-only crate,** not published. It holds the made-up model of each family, tensor sources over `rheon_core::TensorFile`,
  value and temporary-folder helpers, `rheon-chat`'s test doubles (its `made` feature), the backend contract's suite generic over
  `B: Backend`, and "a device gives the CPU's bytes, or is near it" for each layer family, each suite bounded by the operations
  it calls. It turns on no format that its caller didn't, so a backend still builds and tests with one format alone. The
  recorded-bytes helper is handed the calling crate's fixture folder, which it finds today from its own manifest.
- **Each backend's `tests/`** keeps what is its own (launch shapes, MLX's recorded bytes) and names its constructor for the rest.
  The 13 test modules included from another crate by `#[path]` go, with the dev-dependencies that exist only for them.
- **The engine's tests leave the first model's crate.** About 1,800 lines of `rheon-arch-glm5/tests/model.rs` and 500 of Qwen4's
  test the scheduler, the expert-parallel pass, the links and the predictor. They move to those crates, over one made-up model.

## 4. Experiments retired

**Each row is verified before its pull request,** by a reader who didn't write this plan: every caller found (other crates,
`bench/`, `examples/`, tests, features, kernel names as strings), and the record that shows it lost cited, a measurement or a
written decision. Without that record, it stays.

| What | Said to have lost | Reached from |
| ---- | ---- | ---- |
| `Form::Mlx` and `Family::FpMlx`: MLX's product for block floats, with the three vendored headers only it reaches | Faster, but with other arithmetic, so never chosen | `bench`'s `engine` and `single`; Metal's `tests/fp.rs`; `kernels.rs`, the checksum lists and the vendor notes |
| `store.whole_records` | Measured slower | Both presets; `Disks::whole_records`. Tests of reads that both paths share stay |
| `bench`'s programs `paletted`, `decoding` and `dispatch`, each on its own | Their plan used them; whether each is finished with is what verifying settles | `bench/` only |
| The two-rank prototype of the expert-parallel pass, kept as a test | The real pass replaced it | `rheon-plan/tests/expert_parallel.rs`. First the real pass's tests cover what only it covers: arithmetic across ranks, weighted picks, a foreign expert, a missing lowerer, swapped operands, a read before its write |

**Unused, by name search,** removed once every build of the rules agrees: the free function `routing` and `decode`, `decode_with`,
`decode_marked` in the facade; `Bindings::take_buffer`; dependencies declared and not imported in `rheon-arch-qwen35`, and in
`rheon-predict` if step 3's tests don't use them. Made private, as nothing outside their file names them: `feed_forward_of`,
`belongs_to`, `kept_name`, `reads_entries`, `is_py_space`, `py_repr`.

**Kept on purpose:** `store.soonest`, which its record keeps as a setting, off; the messages for `store.copies` and
`migrate.palette`, while unread names are only listed; `bench`'s three kinds without a config, which
get one; a slot's second implementors, which show the slot is one (the `Popular` keep rule; the route choices
`RoundedSoftmax`, `SoftmaxOfPicks` and `Table`; the mixer choices `Same`, `NoRotation` and `Window`); public controls that a
design names (`Decoder::with_head`, `Step::run_ahead`, `Writer::reserve`, `Layers::environment`); the exactness marker
`ExactGatedDelta`.

## 5. Crates and features

Each move keeps every `on_unimplemented` message and compile-fail test, failing for the bound it names, keeps dispatch static, and
records the dependency graph, build times and binary size against the freeze. Every commit builds: a move lands with its consumers,
`bench/` and `examples/foreign-expert` among them. The agent guide, the design documents and the skills that name a moved crate or
a removed feature change with the move that makes them wrong.

| Move | What changes |
| ---- | ---- |
| `rheon-plan` into `rheon-core`, as a module | The first and smallest: 247 lines, and it changed with core in 15 changes of 15. The facade re-exports all of core, so its `plan` feature goes. The prototype's backend dependencies stay out of core's own; it waits for step 4's row on that prototype |
| `rheon-layers-base`, `-embed`, `-attn`, `-ssm`, `-ffn`, `-moe` and `-residual` into `rheon-layers`; the backends' seven layer-family features; the facade's forwarding of them | One change. About 11,000 lines, a module a family, no features, depending on core, `rheon-sample` and `half`: no cycle, and backends implement its traits for their own types, as now. A model's bounds still name the families it needs. In the backends, 61 test targets lose a required feature, `row_align` stops asking for `base`, and Metal's `matrix-products` function and its test stay, without the feature. The format features (`quant-mlx`, `quant-fp`) stay: each keeps a format's crate out of a build, and CI still builds each alone |
| `rheon-transport-inproc` into `rheon-transport`, as a module | 193 lines of links for tests, their types and implementations together; the facade's `inproc` goes or only names the module |
| Chat formats out of the model crates, into `rheon-chat` | Their three `chat` features go, with the optional `regex` two of them use; each format uses nothing of its model crate. Their tests keep reading fixtures from the model crates' folders |
| The facade | Features are named sets of crates and nothing else: a backend, a family, a format, the builder. The aliases `ready-glm5` and `ready-qwen4` go. The builder's module is no longer named `ready`, in the program, `bench/` and its own compile-fail examples too. It re-exports every rheon crate it depends on |

**Weighed after these land, not decided here:** `rheon-mixers` with `rheon-decoder` (it has users without the decoder);
`rheon-arch-qwen35` with `rheon-arch-qwen4` (one family or two); shared parsing of Hugging Face configs; the copy writer and
verifier out of `rheon-experts-ssd`; one owner for staging and hashing; GPU plumbing that Metal and CUDA both write, into
`rheon-queue`; `examples/qwen4` into the program.

## 6. A readme for every crate

Each crate's `README.md`, short: what it is, how it is used (the slot it fills, or a few lines that compose it), its state (what is
built, what it was tested on and where it ran, what is measured), and what a reader must know besides. `rheon-backend-cuda`'s says
it is a placeholder whose kernels have never run on a GPU. [Crates](../design/crates.md) becomes their index, and `bench/` and the
examples get one too.

## 7. Numbers measured again

On the tree steps 4 and 5 leave, through the `rheon` program, as the
[measuring skill](../../.agents/skills/bench-protocol/SKILL.md) says. Arms are written down before the first run, each at its best
measured settings with the optimizations that apply to it; one left out is named with its reason. Arms repeat and alternate, and
the spread is recorded.

| Measured again | Why |
| ---- | ---- |
| GLM-5.3-Flash on two hosts, decode and prompt | Status gives 109, 98.3, 83.4 and 93 ms a token, each from another comparison |
| Paletted copies against plain ones, at equal slots and at equal budgets | Their gain is quoted in four places; [plan 40](40-text-runner.md#step-4-measured-on-metal) found the earlier figure slower with the earlier binary too, and did not repeat the matched pair |
| Qwen4's table, with precision, what is held, where it routes, the timing window and cache state as before | It predates escaped experts and shared reads |
| Where decode's time goes: launches and command buffers a token | In status, with no record of its own |

## 8. Plans closed

The checklist of step 2, applied, each plan in its own change. A first reading, which the checklist replaces row by row:

| Group | Plans |
| ---- | ---- |
| May close, once what they left unmeasured or waiting has a disposition | 17, 22, 23, 29, 30, 34, 36, 40 |
| Overtaken: their open steps move into the plan that goes on | 12 into 07; 14 into 35; 16 and 18 into 15; 19, 20 and 21 into 05 |
| Built in part: cut down to what is open | 00, 01, 02, 03, 04, 05, 06, 15, 24, 25, 26, 28, 32, 38, 39 |
| In progress | 07, 35, 37 |
| Not started: kept as they are | 08, 09, 10, 11, 13, 27, 31, 33, 41 |

## After this plan

Put off, each for a design of its own, written against the tree this plan leaves:

- **GLM-5 on the decoder.** The first model is the one family that isn't composed: about 2,200 of its 4,200 lines of source do by
  hand what `rheon-decoder` and `rheon-states` do for the others.
- **Families and backends, registered once.** Which families a folder may be, and how the program builds each on each backend, are
  closed lists, so `rheon run` can't reach DeepSeek-V4.1, Qwen3.5 or CUDA.
- **`Topology` and configuration.** The guide rests "hardware is data" on a `Topology`, and no such type exists. With it: a host's
  settings apart from a family's, so that hosts and links are described once for every model, and then whether a name nobody reads
  is refused.
- **Where training lives,** and the capability traits nothing implements (`MtpHead`, `Hinted`, `Persist`).

## Not in this plan

- **New capabilities,** and anything that could change an answer.
- **Speed,** beyond measuring again what the documents claim.
- **The transport over RDMA,** until the work on it lands.
