---
name: port-model
description: Port a model or model family that rheon doesn't support yet, from its Hugging Face repo to the real checkpoint running and measured, or continue an existing port's plan. Use when asked to add, support or port a model in rheon, to find out what a new model needs, or to carry on with a port's next step.
---

# Port a model

A port is a plan of small steps, each built against the model authors' code, reviewed until clean, then accepted. What the port adds
is capabilities that other families can use, not a model-shaped fork. Read [`AGENTS.md`](../../../AGENTS.md),
[Model families](../../../docs/families.md) and [Numbers and speed](../../../docs/plans/00-numbers-and-speed.md) first; this skill
doesn't repeat them. Two sibling skills carry the details: [reference-fixtures](../reference-fixtures/SKILL.md) for correctness and
[bench-protocol](../bench-protocol/SKILL.md) for speed.

## 0. How to work

Honor what the user has already authorized (a standing go to continue, the use of machines, downloads). Where nothing is settled
yet, agree it when it first matters:

- **Autonomy:** a go after each step, or carry on through the plan and stop only for what "When to ask" lists.
- **Resources:** the disk the checkpoint needs (with room for the download cache), which existing files may be replaced, which
  machines may be used for timing and when.
- **What counts as accepted:** how adopted rounds are marked and backed up (for example: staged, plus a patch).

## 1. Survey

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

## 2. What it needs

Map the model onto what rheon has. Write it as three lists:

| List | Holds |
| ---- | ---- |
| Already covered | Pieces another family uses, unchanged |
| New capabilities | Each named for what it does, with its home crate (`layers-*`, `mixers`, `experts`, `decoder`, backends), held against three unlike families |
| Small pieces | Options of existing pieces: an activation choice, a default that differs, a rounding order |

For each new capability, look for an existing one it generalizes (an index, a router, a residual kind). Extracting a shared rule is
part of the port when two families need it; its test is that the older family's bytes don't change. Search the workspace for code
that already does the job before writing any.

Parts the checkpoint's settings turn on are the model and in scope with it. List the optional execution capabilities (a layer that
guesses ahead, say) with the evidence for each: whether a reference can check it, and what it would buy. Bring the lists to the user
with the sizes and a proposed order; ask whether to draft a plan unless they've already said to. **The user decides** what's in scope
(model types, optional capabilities, comparisons); an optional capability that is in is built off by default, as a builder option.

## 3. The plan

Take the next free number on `main` (check `origin/main` and open pull requests). Model it on
[plan 24](../../../docs/plans/24-qwen35.md) and [plan 28](../../../docs/plans/28-qwen4.md):

| Section | Holds |
| ---- | ---- |
| Opening | What the model is, against the nearest family rheon has |
| What is right | The reference code and its version; comparisons and what each is for |
| The open checkpoint | Its settings, read from `config.json`, its stored layout, and its sizes |
| The model | A table of what differs from the nearest family |
| One section per new capability | What it computes (exact enough to implement), where it lives, its speed questions |
| Crates | What changes where |
| Order | Numbered steps: what, and what it shows |
| Not in this plan | What is left out, and why |

An order that has worked, each step ending in a test that shows something; drop the steps the model doesn't need:

1. Each new piece on the CPU, against the authors' code.
2. A made-up model of each model type in scope, end to end, with the invariances its promises need.
3. Optional execution capabilities in scope, off by default, the model's tokens unchanged with them on or off.
4. Shared rules extracted, the older family's bytes unchanged.
5. New device work measured alone, alternatives against each other, before choosing.
6. The device backends: near the CPU, and their invariances byte for byte on the device.
7. Reading from disk, if the model needs it: the same bytes, reads hidden or not, measured.
8. The real checkpoint on each topology in scope: greedy tokens against the authors' code where it fits; measured.

Review the plan until clean (section 5) before building, then start if the user has said to.

## 4. Each step

1. **Design.** If the plan's section isn't exact enough to implement, write the step's design into it first ("… as designed (step
   N)") and review that. While a design is open, advance only work an accepted design already covers.
2. **Build.** Reuse before writing. Keep platform specifics in backends, model specifics in the `arch-*` crate.
3. **Prove the tests.** For a new test of a bug or an invariance, run it against the code with the bug put back: it must fail.
4. **Sweep.** Before each round: look for duplicated code the round adds or leaves (a reader copied into a second crate, say) and
   remove it; search the diff, case-insensitively, for private names and local paths; check every scripted edit actually applied
   (an edit anchored on text that a formatter reflowed fails silently).
5. **Gates.** The commands in [CI](../../../.github/workflows/ci.yml), all of them: formatting, clippy with all features and with
   each feature alone and none, tests, doctests, and the crates outside the workspace. Code under `cfg(unix)` or a target needs a
   check on another target too. Device tests follow `AGENTS.md`: say where each ran.
6. **Review.** Send the round (section 5). Close each finding by a fix, a supported dispute, or an explicit deferral the user or
   reviewer accepted. Resubmit substantive fixes until the reviewer adopts the round; note any final edits the reviewer agreed could
   go in without another pass.
7. **Adopt.** Update the plan's step section ("As built") with what was built and measured, and [`docs/status.md`](../../../docs/status.md).
   Back up the round (a patch, plus new untracked files) and check the backup applies, then mark it accepted the way the user's
   workflow does (for example, staging it). Beside the backup, record the accepted base, open findings and deferrals, the last
   verification (gates, where tests ran), and the next authorized step, so a fresh session can resume.
8. **Next.** Go on if the user has said to; otherwise report and wait. When reporting, say which final edits the reviewer saw.

If a step's design has to change while building it (an order, a deferral), say so in the next round, with the reason, and let the
review rule on it before relying on it.

## 5. Review

An independent reviewer (another model or a person) reads every design and every code round. Resume the port's review thread for
each round, so it keeps the earlier rounds. A round's prompt:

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
- a change to a shared contract (core, plans, `layers-*`) that the review can't settle against three families;
- anything that changes the bytes of a model that already runs;
- references that disagree, or a bug in the reference (which one rheon follows is the user's call);
- downloads, deletions (old checkpoints) and machine use not already authorized;
- a disagreement with the reviewer that evidence doesn't settle.

Everything else (an approach inside a step, a fix, a test) is settled with the reviewer.

## Finish

Run the real checkpoint (bench-protocol), record the numbers in the plan and status, and make sure no doc still credits an older tool
for numbers rheon now produces. Before a pull request, check the plan's number against current `main` (renumber it and its links if
another landed first) and run every CI job locally. If CI fails where local runs passed, compare what differs: a crate or job the
local run skipped, or the runner's hardware (its GPU's NaN payloads, subnormals).
