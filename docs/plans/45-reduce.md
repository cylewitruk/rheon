# Reduce: fewer plans, copies, crates and features

rheon's first weeks built many pieces at once, on purpose: enough unlike models, backends, formats and stores to show where the
seams of a composable engine have to be. This plan is the pass after that. It corrects the documents, gives measurements a lasting
home, shares test support, retires experiments that lost, folds crates and features that buy nothing, and measures the headline
numbers again. It builds nothing new, and for a configuration that is valid before and after it, it changes no output byte.

## Decided

By the maintainer, on 2026-12-12:

- **A crate is something a user chooses or leaves out:** a backend, a model family, a format, a store, a transport, a strategy.
  Contracts that are always used together are modules of one crate.
- **Features are a convenience of the facade.** Every crate can be depended on directly and composed through the engine's generics.
  Elsewhere a feature exists only where it keeps a dependency out of a build, or a crate's test fixtures out of one (`testing`).
- **Dependencies point from a model family to the engine, never back,** tests included, so that a family could live in a
  repository of its own. The engine is every crate but the families and the two that choose among them, the facade and the
  program. It is meant to build and test with every family crate removed, and each family is run against the engine from the
  family's side. Today that holds for core, the layers, the composed-model crates, the stores, the formats, the scheduler, the
  pass, the links, the predictor, the chat runner, the server and the CPU backend. Metal's and CUDA's tests of whole models, and
  Metal's of DeepSeek-V4.1's candidates, still dev-depend on families, as they did before this plan, until the first follow-up
  ([After this plan](#after-this-plan)). A family's own things (its made-up model, its fixtures) stay in its crate, behind a
  `testing` feature where tests elsewhere need them.
- **One `rheon-layers` crate** holds every built-in layer family, and nothing of a model or a model family.
- **Every crate has a readme:** what it is, how it is used, its state.
- **`rheon-backend-cuda` stays,** marked as a placeholder that has never run on a GPU. It is the third backend, there so that the
  backend contract is shaped by three unlike ones.
- **Measurements live in `docs/benchmarks/<subject>/`,** with a `README.md` as that subject's index.
- **An experiment is retired only after it is verified:** every caller found, and the record that shows it lost.
- **Before a release, a rule is here only if breaking it would lose work.** No freezes, checklists or sign-offs beyond the four
  [below](#what-must-not-be-lost).
- **Kept:** the store's recording and replay, the Replay arithmetic profile, the plans not started, reads past the cache on Linux,
  the facade's one-call conversation, and settings as they are read today.
- **Put off until this plan is closed:** what [After this plan](#after-this-plan) lists.

## What was found

An inventory of the tree at `deb038d`, by reading and name search; nothing was built or run for it. Every "unused" here is a
candidate, and every size an estimate, until a build agrees.

| What | Found |
| ---- | ---- |
| Rust | About 227,000 tracked lines, 216,000 of them in 41 crates; tests are 59 to 63% of the three backends |
| Crates changed by one merged change | A median of 5, of the crates there are today, over the 77 of `main`'s 93 commits that touch code. `rheon-core` changed in 36, and in 13 of the 14 that changed `rheon-experts` |
| Features | 28 on the facade; 9 or 10 on each backend; `chat` on three model crates; none of the 41 crates has a readme |
| Plans | 42; a first reading finds 8 that may be ready to close |
| Headline numbers | GLM-5's decode stands in status as four figures from four comparisons; Qwen4's table was measured through programs since removed |
| The same test text twice | About 1,900 lines match between Metal's and CUDA's tests; one backend contract is tested in 2,264 lines over three backends |

## What must not be lost

- **Measurements.** A plan's measured sections move into `docs/benchmarks/` before the plan is closed or cut down.
- **Designs that aren't built.** The pull request that closes or cuts down a plan says where each thing still open in it went:
  kept, moved to a named plan, or dropped. Dropping is the maintainer's call.
- **Tests of behavior that stays.** A test goes only with the experiment it tested. Fixtures don't change in any diff here, and
  compile-fail tests move with the code they check.
- **Work in flight.** The transport over RDMA and DeepSeek-V4.1's real checkpoint are left alone until they land.

Beyond that, CI passing is the bar.

## Order

| | What | Waits for |
| ---- | ---- | ---- |
| 1 | [The documents corrected](#1-the-documents-corrected), and a home for measurements | Nothing |
| 2 | [Test support shared](#2-test-support-shared) | Nothing |
| 3 | [Experiments retired](#3-experiments-retired) | Nothing, but a row whose callers or tests step 2 moves |
| 4 | [Crates and features](#4-crates-and-features) | The same |
| 5 | [A readme for every crate](#5-a-readme-for-every-crate) | Step 4, so they describe the crates that stay |
| 6 | [Numbers measured again](#6-numbers-measured-again) | Steps 3 and 4 |
| 7 | [Plans closed](#7-plans-closed) | Step 1; a plan whose numbers are measured again, step 6 |

Numbers 42 to 44 were plans that landed in a pull request of their own, and are issues now.

## 1. The documents corrected

Corrections only; nothing is deleted in this step.

| Where | What it says | What is so |
| ---- | ---- | ---- |
| `README.md` | Two families, no real model run | Five families; two real checkpoints, and a third by token ids |
| [Roadmap](../roadmap.md) | Training planned; DeepSeek-V4.1 at step 3; paletted scales at step 4; adapters missing | [Status](../status.md) and the plans have each further |
| [Status](../status.md) | "Last checked" before thirteen later edits; finished work under "In progress"; Qwen4 "the same greedy picks as transformers" | The record has the prompt's picks and ten decoded tokens the same, then a difference |
| [Training](../design/training.md) | "None of this is built" | Backward plans, LoRA on three backends, a trainer |
| [Ready-made parts](../design/ready-made.md) | YaRN, sampling and adapters not built | All three are built |
| [Families](../design/families.md) | DeepSeek-V4.1 at its first steps, on the CPU | Whole on the CPU and Metal |
| [Crates](../design/crates.md) | No `rheon-sample` or `rheon-train`; the facade's "ready-made engines" | Both exist; the module holds the builder |
| [Overview](../design/overview.md) | Every crate but the backends has `#![forbid(unsafe_code)]` | The program, core, the disk reader, the RDMA transport and safetensors don't |
| [Cluster](../design/cluster.md) | The link over RDMA copies messages | Its small channel doesn't; the large one still does |
| [Execution](../design/execution.md) | A 15% slowdown, as if rheon's | A prototype's; the roadmap says so |
| Older plans | "Lead" and "helper" | The routing and serving ranks. Chip models stay, with their memory, where they bear on a number |

**Measurements.** `docs/benchmarks/<subject>/` (experts, backends, each family, text, serving and training) takes a plan's measured sections
whole, each with its workload, hardware and revision where one was recorded. The subject's `README.md` indexes them; a
design document keeps the conclusion and links the record.

**A plan's life,** added to the agent guide; the port-model template and the two skills that say where results are written change
with it:

- A plan is open while something designed in it isn't built.
- It closes in the change that moves its contracts into `docs/design/` and its measurements into `docs/benchmarks/`, and says
  where what was still open went. Links to it move in the same change.
- A new plan takes the number after the highest ever used, so that a number in history means one plan.
- Code and its comments don't cite plans.

## 2. Test support shared

- **What no family owns, in one tests-only crate,** `rheon-testing`, not published: values and checks, buffers and matrices of
  any backend, fixture and temporary folders, recorded bytes (handed the calling crate's fixture folder), a host table, a term
  from outside, and the device backends' contract as a suite generic over `B: Backend`. It depends on no backend, family or chat
  crate.
- **A family's or a crate's own fixtures stay with it, behind its `testing` feature:** a public `testing` module compiled for its
  tests or with the feature. Made-up models with their owners (`rheon-arch-glm5`, `rheon-arch-qwen4`), and `rheon-chat`'s test
  doubles. What only such a module needs is an optional dependency that the feature enables; users take
  the feature as a dev-dependency, and the facade forwards none.
- **Each backend's `tests/`** keeps what is its own (launch shapes, MLX's recorded bytes) and names its constructor for the rest.
  The 13 test modules included from another crate by `#[path]` go, with the dev-dependencies that exist only for them.
- **The engine's tests stay where they are.** About 1,800 lines of `rheon-arch-glm5/tests/model.rs` and 500 of Qwen4's test the
  scheduler, the expert-parallel pass, the links and the predictor over those families: they are the engine-and-family matrix,
  and stay in the families' crates until the first follow-up ([After this plan](#after-this-plan)).

**State.** Built: `rheon-testing`; the `testing` features of `rheon-arch-glm5` (the tiny model, loaded and stepped on a backend
that `Default` makes, which is the CPU's, and the one of four layers, on any backend handed to it), `rheon-arch-qwen4` (its
folders) and `rheon-chat` (its doubles); Metal and CUDA on one
suite of the buffer, queue and completion contract. Left: the CPU in that suite, which needs word sizes as a value and a copy;
one text for each layer family's device tests against the CPU; DeepSeek-V4.1's made-up model, which two backends and one
of the facade's tests still include from its crate.

## 3. Experiments retired

Each row is verified before its pull request, by a reader who didn't write this plan: every caller found (other crates, `bench/`,
`examples/`, tests, features, kernel names as strings), and the record that shows it lost cited, a measurement or a written
decision. Without that record, it stays.

| What | Said to have lost | Reached from | Found |
| ---- | ---- | ---- | ---- |
| `Form::Mlx` and `Family::FpMlx`: MLX's product for block floats, with the three vendored headers only it reaches | Faster, but with other arithmetic, so never chosen | `bench`'s `engine` and `single`; Metal's `tests/fp.rs`; `kernels.rs`, the checksum lists and the vendor notes | Kept. Its [record](../benchmarks/deepseek4/products-on-metal.md#beside-it-never-chosen) times it beside the packed form, faster, and rules it out for its arithmetic: a timing diagnostic, so it didn't lose |
| `store.whole_records` | Measured slower | Both presets; `Disks::whole_records`. Tests of reads that both paths share stay | Kept. Its [record](../benchmarks/experts/whole-records.md) keeps it as a setting for comparisons, off, like `store.soonest` |
| `bench`'s programs `paletted`, `decoding` and `dispatch`, each on its own | Their plan used them; whether each is finished with is what verifying settles | `bench/` only | `paletted` kept: [predicting decode time](https://github.com/cylewitruk/rheon/issues/125) still asks for what its `timing` mode does. `decoding` and `dispatch` retired, and in history at `0d570a5`; what was recorded of them stays in [its record](../benchmarks/backends/palettes-decoded.md) |
| The two-rank prototype of the expert-parallel pass, kept as a test | The real pass replaced it | `rheon-plan/tests/expert_parallel.rs`. First the real pass's tests cover what only it covers | Retired, once the real pass's tests asserted what only it did; one rule wasn't carried over, recorded below |

**The prototype is gone.** Each of its 13 tests is asserted by a test of the real pass, on two and three ranks
(`rheon-parallel-expert`'s `tests/weights.rs`), or, where it tested a rule of plans or of experts' steps, by
`rheon-backend-cpu`'s `tests/decoder.rs`, `tests/passes.rs` and `tests/moe.rs`.

**Rows beyond a route's** are refused by a block of experts, and not by the pass that splits it: [#121](https://github.com/cylewitruk/rheon/issues/121).

**Unused, by name search,** and a build of every feature, of `bench/` and of `examples/foreign-expert` agreed. Removed:
`Bindings::take_buffer`; `rheon-arch-qwen35`'s dependency on `rheon-states`. Two stay: the free function `routing`, which the
[composition design](../design/composition.md) names, and `decode`, `decode_with` and `decode_marked` in the facade, which a test of
DeepSeek-V4.1's real checkpoint has called since this was read. Made private, as no code outside their
file calls them: `feed_forward_of`, `belongs_to`, `kept_name`, `is_py_space`, `py_repr`. With step 2, `rheon-predict`'s
unused dev-dependencies `rheon-backend-cpu` and `rheon-experts` went too. Still waiting: `reads_entries`, for DeepSeek-V4.1's work in
flight.

**Kept on purpose:** `store.soonest`, which its record keeps as a setting, off; the messages for `store.copies` and
`migrate.palette`; `bench`'s three kinds without a config, which get one; a slot's second implementors, which show the slot is one
(the `Popular` keep rule; the route choices `RoundedSoftmax`, `SoftmaxOfPicks` and `Table`; the mixer choices `Same`, `NoRotation`
and `Window`); public controls that a design names (`Decoder::with_head`, `Step::run_ahead`, `Writer::reserve`,
`Layers::environment`); the exactness marker `ExactGatedDelta`.

## 4. Crates and features

A move lands with its consumers, `bench/` and `examples/foreign-expert` among them. The agent guide, the
design documents and the skills that name a moved crate or a removed feature change with the move that makes them wrong.

| Move | What changes |
| ---- | ---- |
| `rheon-plan` into `rheon-core`, as a module | The first: 247 lines, and it changed with core in 15 changes of 15. The facade re-exports all of core, so its `plan` feature goes. It waits for step 3's row on the prototype in its tests. Done: it is core's `pass` module, `rheon_core::pass`, and the facade's `plan` is gone |
| `rheon-layers-base`, `-embed`, `-attn`, `-ssm`, `-ffn`, `-moe` and `-residual` into `rheon-layers`; the backends' seven layer-family features; the facade's forwarding of them | One change. About 11,000 lines, a module a family, no features, depending on core, `rheon-sample` and `half`: no cycle, and backends implement its traits for their own types, as now. A model's bounds still name the families it needs. In the backends, 61 test targets lose a required feature, `row_align` stops asking for `base`, and Metal's `matrix-products` function and its test stay, without the feature. The format features (`quant-mlx`, `quant-fp`) stay: each keeps a format's crate out of a build. Done: it is `rheon-layers`, with `rheon_layers::{base, embed, attn, ssm, ffn, moe, residual}`, and `half` only for its tests; a backend's features are its two formats; the facade's seven are one, `layers`, which names the crate as `rheon::layers` |
| `rheon-transport-inproc` into `rheon-transport`, as a module | 193 lines of links for tests, their types and implementations together; the facade's `inproc` goes or only names the module. Done: it is `rheon_transport::inproc`, behind no feature, as it brings no dependency and the facade's builder implements its link traits for these links; the facade's `inproc` is gone, and `rheon::transport` names the crate |
| The facade | Not done here: [plan 46](46-families-depend-up.md) takes it. A rename of features that kept each family's wiring in the facade behind a feature would be undone by turning the dependency, so that families depend on `rheon` |

**Weighed after these land, not decided here:** `rheon-mixers` with `rheon-decoder` (it has users without the decoder);
`rheon-arch-qwen35` with `rheon-arch-qwen4` (one family or two); shared parsing of Hugging Face configs; the copy writer and
verifier out of `rheon-experts-ssd`; one owner for staging and hashing; GPU plumbing that Metal and CUDA both write, into
`rheon-queue`; `examples/qwen4` into the program; the parts of a chat format that recur across families into `rheon-chat`, named
for what they do: the `<function=…>` call grammar that Qwen3.5 and Qwen4 each implement (if what they differ in, whitespace,
repeated keys and the names they take, can be settings that change nothing either accepts), and reading argument text as typed
values by a tool's schema. A format's type, its template's arguments and Qwen4's encoder stay with the family.

## 5. A readme for every crate

Each crate's `README.md`, short: what it is, how it is used (the slot it fills, or a few lines that compose it), its state (what is
built, what it was tested on and where it ran, what is measured), and what a reader must know besides. `rheon-backend-cuda`'s says
it is a placeholder whose kernels have never run on a GPU. [Crates](../design/crates.md) becomes their index, and `bench/` and the
examples get one too.

## 6. Numbers measured again

On the tree steps 3 and 4 leave, through the `rheon` program, as the
[measuring skill](../../.agents/skills/bench-protocol/SKILL.md) says, each arm at its best measured settings.

| Measured again | Why |
| ---- | ---- |
| GLM-5.3-Flash on two hosts, decode and prompt | Status gives 109, 98.3, 83.4 and 93 ms a token, each from another comparison |
| Paletted copies against plain ones, at equal slots and at equal budgets | Their gain is quoted in four places; [a later comparison](../benchmarks/text/rheon-against-the-examples.md) found the earlier figure slower with the earlier binary too, and did not repeat the matched pair |
| Qwen4's table, with precision, what is held, where it routes, the timing window and cache state as before | It predates escaped experts and shared reads |
| Where decode's time goes: launches and command buffers a token | In status, with no record of its own |

Status then gives each current number once, with a link to its record.

## 7. Plans closed

Done: 23 plans are closed, and those built in part hold only what is open.

| Group | Plans |
| ---- | ---- |
| Finished, and closed: what is open is in the [roadmap](../roadmap.md#remaining-work-by-area) | 17, 22, 23, 29, 30, 34, 36, 38, 40 |
| Overtaken, and closed: what was open in them is in the plan that goes on | 12 into 07; 14 into 35; 16 and 18 into 15; 19, 20 and 21 into 05 |
| Closed, and an issue each, as they are small or not decided on | 27 ([#126](https://github.com/cylewitruk/rheon/issues/126)), 32 ([#127](https://github.com/cylewitruk/rheon/issues/127)), 39 ([#128](https://github.com/cylewitruk/rheon/issues/128)), 42 ([#123](https://github.com/cylewitruk/rheon/issues/123)), 43 ([#124](https://github.com/cylewitruk/rheon/issues/124)), 44 ([#125](https://github.com/cylewitruk/rheon/issues/125)) |
| Built, and closed: what is left is in [#129](https://github.com/cylewitruk/rheon/issues/129) and [#130](https://github.com/cylewitruk/rheon/issues/130) | 47 |
| Built in part, and cut down to what is open | 00, 01, 02, 03, 04, 05, 06, 15, 24, 25, 26, 28, 35, 37 |
| In progress | 07 |
| Not started: kept as they are | 08, 09, 10, 11, 13, 31, 33, 41 |

## After this plan

Put off, each for a design of its own, written against the tree this plan leaves:

- **Families depend up,** the first follow-up, in [plan 46](46-families-depend-up.md): a family's wiring in its own crate and
  none in `rheon`; a made-up family that belongs to none, and the engine's suites generic over a family, so that the engine tests
  alone and each family runs the matrix from its side, Metal's and CUDA's family tests with it; families listed once by the program;
  and a stand-in backend, so that core's tests of plans and passes come home from `rheon-backend-cpu`, which holds them now.
- **GLM-5 on the decoder.** The first model is the one family that isn't composed: about 2,200 of its 4,200 lines of source do by
  hand what `rheon-decoder` and `rheon-states` do for the others. With it, its sparse attention by parts against its own in
  Native, where index and attention are one operation today: at `k − 1`, `k` and `k + 1` rows, where a block is completed over two steps,
  and with another score and another selection that a test brings.
- **A backend's own wiring out of `rheon`.** Plan 46 lists families and backends once in the program, so that `rheon run` reaches
  CUDA; `rheon` still holds how each backend is prepared, and the link between Apple hosts.
- **`Topology` and configuration.** The guide rests "hardware is data" on a `Topology`, and no such type exists. With it: a host's
  settings apart from a family's, so that hosts and links are described once for every model, and then whether a name nobody reads
  is refused.
- **Where training lives,** and the capability traits nothing implements (`MtpHead`, `Hinted`, `Persist`).

## Not in this plan

- **New capabilities,** and anything that could change an answer.
- **Speed,** beyond measuring again what the documents claim.
- **The transport over RDMA,** until the work on it lands.
