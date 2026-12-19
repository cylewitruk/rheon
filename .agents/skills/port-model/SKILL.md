---
name: port-model
description: Port a model or model family that rheon doesn't support yet, from its Hugging Face repo to the real checkpoint running and measured, or continue an existing port's plan. Use when asked to add, support or port a model in rheon, to find out what a new model needs, or to carry on with a port's next step.
---

# Port a model

A port is a plan of small steps, each built against the model authors' code, reviewed until clean, then accepted. What the port adds
is capabilities that other families can use, not a model-shaped fork. Read [`AGENTS.md`](../../../AGENTS.md) first; this skill
doesn't repeat its rules. Sibling skills carry the details: [reference-fixtures](../reference-fixtures/SKILL.md) for correctness,
[bench-protocol](../bench-protocol/SKILL.md) for speed, [new-capability](../new-capability/SKILL.md) for each new composable piece,
and [device-kernel](../device-kernel/SKILL.md) for GPU work.

## Settle up front

Honor what the user has already authorized. Settle the rest before the step that needs it, ideally all at once at the start, so the
work doesn't stall on a question later:

| Topic | Settle |
| ---- | ---- |
| Reviewer | Who reviews designs and code: a person, a reviewer skill or tool the user has, a subagent, or nobody; how to send it a round; whether an existing review thread is to be resumed |
| Autonomy | A go after each step, or carry on through the plan and stop only for "When to ask"; when and how to report |
| Version control | How adopted rounds are marked and backed up (for example: staged, plus a patch); who commits, pushes and opens pull requests (commits may need the user's signature); branch names |
| Downloads | Which checkpoints; gated repositories (the user accepts licenses and authenticates in their own environment; never a token value in a file or prompt); the disk, with room for the download cache; which existing files may be replaced |
| Machines | Which hosts and devices exist (for device tests and topologies); the window reserved for exclusive timing, links between hosts included; what else may run beside them |
| Reference environment | Where the authors' code runs (an existing environment, or one the agent may create at pinned versions) |
| Comparisons | Which other engines are in scope, and whether to install them or convert checkpoints for them |
| Budget | Limits on time, subagents or review cost |

Record the answers in the step record (`assets/step-record.md`), so a later session doesn't ask again.

## Survey

Read, don't recall. A summary from memory, news or another engine is a claim to check.

- **The authors' code.** Find the public implementation (for most models, transformers' `modeling_*`/`modular_*` at a pinned
  version; otherwise the authors' repo at a commit). Read the implementation of each in-scope model type, and what each changes
  from the others, including separately implemented optional parts (a layer that guesses ahead may be run by a separate class). List
  the other released types for the user. Check that the environment that runs your fixtures imports the same files you read: two
  installs of a library can differ.
- **Every in-scope checkpoint, as stored.** Pin a revision. Read `config.json` **before** writing the plan: its values, not the
  library's defaults, size the plan. A key the checkpoint omits gets the authors' default, not the nearest family's. The safetensors
  index maps names to files; the shards' **headers** give each tensor's dtype, shape and offsets, and can be fetched without the full
  download. Read representative headers for each layout in scope: integer buffers (I32, I64), fused tensors (experts stacked into
  one, names without the suffix the code uses), compressed weights and their packing, tables spread across files.
- **The loader, early.** Probe whether the existing loader reads each layout (names, dtypes, shapes, packing, overrides). Where it
  doesn't, the plan's first implementation step adds a small fixture in the checkpoint's own form and makes the production loader read
  it. For compressed weights, run the authors' code on the same unpacked values.
- **Sizes against hardware.** Bytes per precision, and what fits where under the runtime `Topology`: in memory on one host, split, or
  read from disk. This decides which steps the plan needs.
- **What else runs it.** Other engines that run the model are comparisons for speed and sanity, never its reference. Note which run it
  today and at which version.

## What it needs

Map the model onto what rheon has. Write it as three lists:

| List | Holds |
| ---- | ---- |
| Already covered | Pieces another family uses, unchanged |
| New capabilities | Each named for what it does, with its home crate (`layers`, `mixers`, `experts`, `decoder`, backends); when one changes a shared contract, checked against three unlike families |
| Small pieces | Options of existing pieces: an activation choice, a default that differs, a rounding order |

Three unlike families means, for example, a plain one (Llama), one with unusual norms and inputs (Gemma) and one without attention
(Mamba).

For each new capability, look for an existing one it generalizes (an index, a router, a residual kind). Extracting a shared rule is
part of the port when two families need it; its test is that the older family's bytes don't change. Search the workspace for code
that already does the job before writing any.

Parts the checkpoint's settings turn on are the model and in scope with it. List the optional execution capabilities (a layer that
guesses ahead, say) with the evidence for each: whether a reference can check it, and what it would buy. Bring the lists to the user
with the sizes and a proposed order; ask whether to draft a plan unless they've already said to. **The user decides** what's in scope
(model types, optional capabilities, comparisons); an optional capability that is in is built off by default, as a builder option.

## The plan

Take the number after the highest ever used, closed plans included (check `origin/main`'s history of `docs/plans/` and open pull
requests), and start from [the plan template](assets/plan-template.md). Its sections: what the model is against the nearest family
rheon has; what is right (the reference and its version, comparisons and what each is for); the open checkpoint (settings from
`config.json`, stored layout, sizes); what differs from the nearest family; one section per new capability, exact enough to
implement; crates; the order; what is left out. Each step gets an "as designed" section when its design is reviewed, and leaves the
plan when it's adopted (*Adopt*): a plan holds only what is open ([a plan's life](../../../AGENTS.md#a-plans-life)).

An order that has worked, each step ending in a test that shows something; drop the steps the model doesn't need:

1. Each new piece on the CPU, against the authors' code.
2. A made-up model of each model type in scope, end to end, with the invariances its promises need.
3. Optional execution capabilities in scope, off by default, the model's tokens unchanged with them on or off.
4. Shared rules extracted, the older family's bytes unchanged.
5. New device work measured alone, alternatives against each other, before choosing.
6. The device backends: near the CPU, and their invariances byte for byte on the device.
7. Reading from disk, if the model needs it: the same bytes, reads hidden or not, measured.
8. The real checkpoint on each topology in scope: greedy tokens against the authors' code where it fits; measured.

Review the plan until clean (Review, below) before building, then start if the user has said to. Its tracker exists before it lands,
and each step gets a sub-issue when its design lands ([a plan's life](../../../AGENTS.md#a-plans-life)).

## Each step

1. **Design.** If the plan's section isn't exact enough to implement, write the step's design into it first ("… as designed (step
   N)") and review that. While a design is open, advance only work an accepted design already covers.
2. **Build.** Reuse before writing. Keep platform specifics in backends, model specifics in the `arch-*` crate: its model, and
   its family and models for the builder in the crate's `family` module, with a preset. That crate depends on `rheon` and names no
   backend; no feature of `rheon` turns a family on, and the program offers a model by an entry in its list, which names the formats it is
   read in and the preset. The family is generic over the format, names none, and says where checkpoints keep its tensors
   (`Family::names`), the matrices of the experts it loads (`Family::experts`), and which tensors are experts', tables, or never loaded,
   as a vision tower's (`Family::reads`), each of the config that runs: the family applies its options to its config once
   (`Family::running`) and checks it with its architecture's own `Config::validate`, which its parser calls too (`Family::validate`). A model whose pieces have descriptions is its spec instead: its crate reads its config and makes the spec of it,
   which also composes in code (`Spec`, `Engine::composed`), dense as Llama's, or with routed experts, built of its catalog and store
   by `spec::build_with`, as Qwen3.5's is; its family's model implements `rheon::family::Specced` (its choices and its spec of its
   config) in place of the builder's loading contract, which it then has of its spec, and runs with the resolved spec; its new pieces are described and loaded by themselves ([composition](../../../docs/design/composition.md#models-composed-in-code)).
   A family of several models writes one spec function for all, generic over a choice of its own that says what differs, as Qwen4's
   (`Follows`) does for its dense and routed models; where a migration takes experts the model doesn't run (a layer that guesses of a
   kind rheon doesn't run), a records-only spec declares them (`Spec::declare_experts`) and only the running spec is checked whole.
   A family's own pieces are described in its crate, as DeepSeek-V4.1's attention and n-grams are. What its spec needs beside the
   config is an argument of it (DeepSeek-V4.1's token map, of the tokenizer `Specced::TOKENIZER` asks the folder for); a rank that
   serves prepares the spec it serves (`Specced::served`: DeepSeek-V4.1's records' spec, without n-grams), which ranks compare, and
   what ranks share of the folder beside it is `Specced::shared`'s. A family's model that isn't its spec runs over ranks by
   `rheon::family::Told`, whose defaults compare its `config.json`.
3. **Prove the tests.** For a new test of a bug or an invariance, run it against the code with the bug put back: it must fail.
4. **Sweep.** Before each round: look for duplicated code the round adds or leaves (a reader copied into a second crate, say) and
   remove it; search the diff, case-insensitively, for private names and local paths; check every scripted edit actually applied
   (an edit anchored on text that a formatter reflowed fails silently).
5. **Gates.** Run the checks defined by the repository's current CI workflows (`.github/workflows/`), all of them, including jobs
   for crates outside the main workspace: formatting, clippy with all features and with each feature alone and none, tests, doctests. Code under `cfg(unix)` or a target needs a
   check on another target too. Device tests follow `AGENTS.md`: say where each ran.
6. **Review.** Send the round (Review, below). Close each finding by a fix, a supported dispute, or an explicit deferral the user or
   reviewer accepted. Resubmit substantive fixes until the reviewer adopts the round; note any final edits the reviewer agreed could
   go in without another pass.
7. **Adopt.** Move the step's shared contracts into `docs/design/`, the model's own into its crate's rustdoc, and its numerical bounds
   into [numbers](../../../docs/design/numbers.md); what was measured into a record ([where records
   go](../../../docs/benchmarks/README.md): the family crate's `docs/` for the model itself, `docs/benchmarks/<subject>/` for a shared
   part); and what was built and where its tests ran into the family crate's readme state. Update
   [`docs/status.md`](../../../docs/status.md). Then remove the step from the plan and its order, keeping the other steps' numbers;
   the pull request that finishes the step closes its sub-issue. Back up the round (a patch, plus new untracked files) and check the
   backup applies, then mark it accepted the way the user's workflow does (for example, staging it). Update the [step
   record](assets/step-record.md) beside the backup, so a fresh session can resume.
8. **Next.** Go on if the user has said to; otherwise report and wait. When reporting, say which final edits the reviewer saw.

If a step's design has to change while building it (an order, a deferral), say so in the next round, with the reason, and let the
review rule on it before relying on it.

## Review

The reviewer settled up front reads every design and every code round. Resume the port's review thread for each round, so it
keeps the earlier rounds.

With no independent reviewer, self-check each design and round against [the review checklist](references/review-checklist.md),
record that no independent review took place, and use the agreed acceptance process. Skip reviewer submission and verdicts; complete
the Adopt step after acceptance, and ask the user only about the decisions listed under "When to ask".

A round's prompt:

- **Header:** round N, a design or a code change; read-only.
- **What changed:** each earlier finding, fixed (how, where), disputed (pointer to the reasoning) or deferred.
- **Target:** exact paths; the accepted base and the round under review (for example staged and unstaged); "read the working tree".
  Name the primary sources to check against (the authors' code at its version, the checkpoint's files).
- **New this round:** anything not reviewed before.
- **Questions:** are the claims supported (file:line); ranked issues with severity and fix, naming the risks to examine (from
  [the review checklist](references/review-checklist.md)), efficiency included; a verdict: adopt, adopt with changes, rework.
- **Shape:** tables and bullets, no restating.

A round that only confirms fixes can be one line: "Clean? Verdict, one line." Keep raw logs of measurements so the reviewer can
recompute the numbers. Check each finding against the code before acting on it.

## When to ask

Ask the user when one of these becomes material, rather than deciding:

- scope: which model types, optional capabilities and comparisons are in;
- a change to a shared contract (core, plans, `rheon-layers`) that the review can't settle against three families;
- anything that changes the bytes of a model that already runs;
- references that disagree, or a bug in the reference (which one rheon follows is the user's call);
- downloads, deletions (old checkpoints) and machine use not already authorized;
- a disagreement with the reviewer that evidence doesn't settle.

Everything else (an approach inside a step, a fix, a test) is settled with the reviewer, or by self-check against the checklist when
there is none.

## Finish

Run the real checkpoint (bench-protocol), record the numbers in the family crate's `docs/`, listed in its readme and linked from
status, and make sure no doc still credits an older tool for numbers rheon now produces. Then the plan closes, or a step that waits
stays open as its sub-issue, as [a plan's life](../../../AGENTS.md#a-plans-life) says. Before a pull request, check the plan's number
against current `main` (renumber it and its links if another plan took it first) and run every CI job locally. If CI fails where local
runs passed, compare what differs: a crate or job the local run skipped, or the runner's hardware (its GPU's NaN payloads, subnormals).
