# Agent guide: rheon

rheon is a fast, hardware- and model-agnostic inference engine for language models, whether they fit in memory
or not, built from composable capabilities. The design documents in [`docs/design/`](docs/design/overview.md) are the source of
truth; read the relevant ones before changing the design or the code.

## Agnostic by construction

- **Hardware is data.** Hosts, memory budgets, storage devices and links come from a runtime `Topology`. Never
  hard-code the number of hosts, their roles, memory or pool sizes, ownership ratios or device names.
- **Use role-neutral terms.** Say "the routing rank", "the owning peer", "the serving rank", not machine names or
  fixed rank numbers. Where hardware bears on a number (a timing, a rate, a budget), name its chip and memory ("an Apple M4
  Pro (48 GB)"); where it only tells platforms apart, say "Apple silicon". Never a machine's name, hostname, path or owner.
- **Models are crates.** No model is assumed. Architecture-specific rules (such as an MoE combine order) belong to
  that architecture's crate and its arithmetic contract. So does its adapter for the builder: a family's crate depends on `rheon`,
  never `rheon` on a family, and it names no backend. Op families live in `rheon-layers`, a module each, kernels in backends;
  a backend never names a model.
- **Any family is the goal,** and the first model's habits aren't rules. Hold a change to core, plans or a `rheon-layers` contract
  against three unlike families ([Model families](docs/design/families.md)).
- **Platform specifics stay behind portable contracts.** Metal, macOS and RDMA details live in backend and
  transport crates; core traits don't know about them.
- **Test beyond the first target.** Parallelism and placement tests use emulated ranks with varying counts and
  uneven budgets, not only the configuration at hand.

## Capabilities and composition

- What a user chooses or leaves out is its own crate: a backend, a model family, a format, a store, a transport, a strategy or
  an optimization, exporting types that plug into a slot of `Engine<…>`. Contracts that are always used together are modules
  of one crate, as the layer families are of `rheon-layers`. Every crate has a `README.md`: what it is, how it is used, its state.
  Its other docs go in its `docs/`, which the readme indexes.
- **Features are a convenience of the facade.** Every crate can be depended on directly. Elsewhere a feature exists only where it
  keeps a dependency out of a build, or a crate's fixtures out of one (`testing`).
- Structural requirements are trait bounds, with `#[diagnostic::on_unimplemented]` messages; each documented
  invalid combination gets a compile-fail test. What depends on the actual model, hardware or configuration is
  checked when the engine is built. Numerical claims are proven by fixtures, never by types alone.
- Full static dispatch: no `dyn` in core, backend or tier traits.
- Under a fixed model, expert mask, settings and arithmetic, on qualified paths, every capability must leave outputs
  bitwise equal to the plain engine (composition invariance).

## Reuse and structure

- **Search before writing.** Before adding a function, type, op, kernel or state, look for one that already does the job, and reuse
  it.
- **Retire an experiment only after verifying it,** by a reader who didn't propose retiring it: every caller found, and the record
  that shows it lost.
- **Generalize on the second use.** When another family needs a variant of something one family has (an index, a router, a residual
  kind), extract the shared part into a composable piece named for what it does, and move the first family onto it with its bytes
  unchanged. Don't copy it into the new family's crate.
- **DRY and SOLID** in new code. In existing code, propose a refactor rather than starting one unasked.
- **No unasked limits.** Don't add gates, refusals or caps the design doesn't call for; propose them, with the reason, when they
  matter.
- **Docs are short.** Say what an item is and does; why a change was made belongs in its plan or pull request, unless it explains
  unusual code.

### Rust

- Visibility is designed with modules and re-exports; avoid `pub(crate)` and other `pub(…)` modifiers.
- Import at module level instead of writing full paths inline; for modules of free functions, import the module (`use std::mem`,
  then `mem::take`).
- Use `std::assert_matches!` for match assertions, never `assert!(matches!(…))`.

## Reference implementations are evidence, not specs

A model's public reference code decides what is right. Other engines and prototypes inform rheon in three ways: which
capabilities are worth building (from measured effects), outputs to replay, and performance to beat.

- **Don't couple to them.** No ported structure, no shared wire protocols, file or checkpoint formats, and no
  interfaces shaped after another engine's quirks or hardware.
- **Verify before you use.** Docs, briefs and other agents' summaries are claims. Check numbers against primary
  sources (measurement logs, code) before relying on them, and record each number with its workload and source
  revision.
- **Translate into generic terms.** "Host A waits for host B" becomes "the routing rank waits for the owning peer";
  "host B's cache is N GiB" becomes "expert-cache budgets are unequal". Keep the finding, drop the shape.
- **Keep what pays.** A capability stays if its effect is measured in rheon and it changes no answer, or is off unless
  asked for. Training is checked against numerical gradients ([training](docs/design/training.md)).
- **Keep private details out of this repository.** It is public: don't name private projects, machines, paths,
  run names or workloads in code, docs or commit messages.

## Numbers

- *Right:* close to the model's public reference code, within published limits.
- *Independent:* cuts, batches, hosts and memory change no byte, on paths and hosts that tests have qualified.
- Bytes of other engines are a test tool (*Replay*), never the goal. See [numbers](docs/design/numbers.md).

## Working in this repo

- Toolchain pinned in `rust-toolchain.toml`. Run tests with `cargo nextest run`; CI also runs `cargo fmt --check`,
  `cargo clippy --all-targets --all-features -- -D warnings` and `cargo test --doc` (doctests hold the
  compile-fail checks).
- In a crate with features, run clippy on each feature alone and on none, not only on all: code that only one feature uses
  is dead without it, and `--all-features` hides that. CI's `features` job runs
  `cargo hack clippy --workspace --each-feature --exclude-all-features --all-targets -- -D warnings`.
- Tests that need a device say so: `#[ignore = "needs a CUDA device"]` for CUDA, `#![cfg(target_os = "macos")]` for Metal.
  Without the device, check the test itself by running it once with the CPU backend in the device's place. A test has
  passed only where it ran; say where.
- Design changes go into `docs/design/` first, or a plan in `docs/plans/` when they span several independently adopted changes,
  and are reviewed until clean before implementation.
- A change that finishes, starts, drops or measures something updates [`docs/status.md`](docs/status.md), and any open plan it
  affects, with it. What it measures is a record in [`docs/benchmarks/<subject>/`](docs/benchmarks/README.md), or for a model itself
  in its family's crate's `docs/`; status links it, as does the design that uses its conclusion.
- Commits: single-line conventional commits; pull requests are squash-merged. No AI attribution lines.
- Issues: a title that starts with its area (`experts: …`), and a label for each area it touches, by namespace (`arch:`,
  `backend:`, `attention:`, `experts:`, `quant:`, `area:`), `waits:` for what it waits on, and its kind (`bug`, `enhancement`,
  `question`). An area without a label gets one in its namespace.

### A plan's life

- **For work the maintainer has chosen to pursue, whose design spans several independently adopted changes.** A design one change
  carries goes straight into `docs/design/` with it. A defect, a small, clear task or a parked idea is an issue instead; a defect
  found in review is fixed in that round where it can be.
- **Tracked by an issue.** Before a plan lands, it gets a tracker: the issue its work came from, or a new one, titled `plan(<area>):`
  and its name (`plan(sched): several conversations, the main one first`) and labelled `needs-plan`. The plan links it under its
  title; when the plan lands, the tracker links the plan and is labelled `plan` instead. Its design stays in the plan.
- **A sub-issue for each step.** Each independently adopted step gets a sub-issue when its design lands, a later one too, titled to
  stand alone (`sched: conversations take turns`); the tracker's list keeps the steps' order. An existing issue is reused only if it
  covers exactly that step. Earlier pull requests
  of a step refer to it, and the one that finishes it closes it. A plan without separate steps has its tracker alone.
- **Holds only what is open.** When a step is accepted, its shared contracts and bounds move into `docs/design/`, its measurements into
  records, and the step leaves the plan and its order; the other steps keep their numbers. A plan keeps no "as built" history.
- **Waiting is an issue's job.** A step that waits on something nobody has (a device, a checkpoint), its main work built without it,
  leaves the plan. Its sub-issue stays open, labelled for what it waits on (`waits:cuda` for a CUDA device), with the design it still
  needs in short form and what could still be built meanwhile. When the wait ends, the maintainer decides whether it returns to a plan.
- **Closed** when every designed step is accepted, when its steps all wait, or when the maintainer drops it. The file is deleted, and
  links to it move in the same change. Its tracker closes, linking the plan's last revision: as completed when every step was
  accepted, otherwise as not planned, naming what is left and its issues. Waiting steps' sub-issues stay open, and dropped ones close
  as not planned. Other work still wanted goes into one issue, new or existing, a checklist that links that revision; dropped work
  goes nowhere.
- **Numbered once.** A new plan takes the number after the highest ever used, closed plans included, so a number in history means
  one plan. If another branch's plan lands with that number first, renumber yours, and the links to it, before it lands.
- **Not cited from code.** Code and its comments don't name plans or their steps.

## Skills

Skills live in [`.agents/skills/`](.agents/skills), following the [Agent Skills](https://agentskills.io/specification) format. Each
is also linked from `.claude/skills/` for harnesses that look only there: add the link with a new skill.
