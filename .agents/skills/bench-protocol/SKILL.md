---
name: bench-protocol
description: Measure rheon's speed so the numbers can be trusted and compared - choosing arms, repeating and alternating runs, timing decode and prompt apart, and recording each number with its workload and revision in a fixed format. Use when benchmarking, profiling, comparing designs or engines, measuring a model on real hardware, or writing measured numbers into docs.
---

# Measuring

A number without its workload, revision and spread isn't evidence.

## Before timing

- **Same answers where they're owed.** Arms owe identical tokens when they share the checkpoint (or converted artifact), the token
  ids, the settings and the arithmetic profile, on paths and hosts qualified for the operations being moved (a host qualified for one
  operation isn't qualified for another); check that before comparing times. Equal token ids show equal tokens; a claim about logits
  or state bytes needs a direct comparison of those. A change of arithmetic (another rounding order, a route finished elsewhere) may
  part later in a long reply: qualify it apart, against the reference, not by equality with the old arm.
- **The intended path.** Confirm each arm runs what it claims with a counter or a trace (landings, reads, launches), not only its
  settings.
- **Measure alternatives alone before choosing.** For new device work, time each candidate form on the real sizes (one launch against
  several, fused against apart) and keep the winner, or one per shape where the measurements cross; remove what never wins. A
  measurement of one part has three pieces: a generator of inputs, an independent checker appropriate to the output (`f64`
  arithmetic, exact bytes), and the engine under test; a result counts only once checked. `bench/` holds such programs;
  `crates/rheon-bench` holds the driver that runs and pairs them. Use the real layout of the data (scattered segments, not one contiguous block), and measure
  production shapes at their actual occupancy.
- **Nothing else on the machine.** Confirm the GPU is idle; no compiling and no other GPU or disk work during timing runs. Short
  correctness tests may run beside long non-timing jobs.
- **Pilot first.** One short run of each arm to catch a broken arm before the long ones.
- **Hardware is data.** Describe each host by its chip and memory (for example "an Apple M4 Max (64 GB)"), never by a private
  name.

## Arms

Choose the arms the claim needs. To find them, list the ways the engine can run the checkpoint on the hardware at hand, including
those other families already use, not only the one expected to win:

| Axis | Values |
| ---- | ---- |
| Hosts | One; several (the split's shares) |
| Where large weights live (experts, tables) | Resident; preloaded; read from disk on demand (with its cache room) |
| Precision | As stored; compressed at load |
| Optional capabilities | Each on and off (guessing ahead, prefetch, pieces) |
| Batch | One sequence; several |

Include the fair baseline for each claim: one host reading from disk is the baseline for several hosts holding everything; all
capabilities off is the baseline for an ablation ladder (all on, then one off at a time).

## Runs

- Repeat each arm (three runs has been the norm) and alternate the arms (A B A B, or the order flipped per prompt), never all of one
  then all of the other.
- Say cold or warm: empty stores and files past the system's cache, or after a warm-up. Purge between cold runs.
- Time decode over a stated window (the last N tokens of a fixed-length reply). Keep the prompt's two numbers apart: cold time to
  first token, and warmed prompt throughput on a long prompt.
- Report ranges (or mean ± 95% interval with enough runs, p50 and p95 for many short timings), not single numbers.
- Record beside each time: peak memory per host, cache hit rates and disk bytes where weights are read from disk, power if sampled.
  Say whether disk bytes are requested, attributed or actual pages read.
- When a result surprises, add a control that isolates one cause before explaining it.
- One prompt is an anecdote: say so, and use a prompt set of several lengths and kinds for claims.

## Prompt sets

Name prompts by set and name, from [`bench/prompts`](../../../bench/prompts/README.md): `reference` (Qwen4's short and long prompts,
the decode and prompt workloads of its measurements) and `mixed` (24 prompts of other kinds, 26 to 2,277 ids). A prompt is its text;
a `NN-name.FAMILY.tok` beside it holds the ids earlier measurements read, the replay input that keeps a run comparable with them.

- [`scripts/run-set.sh`](scripts/run-set.sh) `SET OUT [--ids FAMILY] -- ARGS…` runs each prompt through `rheon run ARGS…`, as text or
  as its kept ids, into a new run folder: each reply's ids (`NN-name.tok`) and report (`NN-name.json`), and its content, calls and
  reasoning in folders of their own.
- [`scripts/same-ids.py`](scripts/same-ids.py) `A B --set SET` (run with `python3 -I`) compares two run folders' `.tok` files, each
  prompt of the set in both (or `A B`, two files): the same ids, or where they part. Arms that owe the same tokens are checked with
  it before their times are compared.

## Results

One folder per comparison session, never changed afterwards. The driver in `crates/rheon-bench` writes this layout for the programs
in `bench/`; a runner of other measurements (a whole model on real hardware, whose program prints its results) collects the same
layout itself:

| File | Holds |
| ---- | ---- |
| `run.json` | Everything but the times, and the format version of the whole set: the settings, and any that nothing read; the source commit ("dirty" if uncommitted); the SHA-256 of each program named by its path; the host at the start and the end (best effort: class, OS, versions, load, memory, power, thermal state); the cases; whether every block was tried |
| `blocks.jsonl` | One line per side of a paired block, in the order they ran: which case and side, whether it went first, what it ran, its samples or why it failed, and the host's state before it |
| `outputs/` | Samples kept from a separate correctness pass, when a checker is configured |
| `report.md` | The comparison, made from the files above; it can be made again |

A reader that doesn't know the version refuses the set. Diagnostic arms, incomplete runs and lost blocks get no comparative verdict.
The folders are the raw evidence a reviewer recomputes numbers from; keep them outside the repository when they hold private
details.

## Recording

Write each result as a record in [`docs/benchmarks/<subject>/`](../../../docs/benchmarks/README.md), or, when it measures a model
itself (its distance from its authors' code, its checkpoint, its own parts), in its family's crate's `docs/`: a file named for what it
measures, listed in the subject's `README.md` or the crate's. Use [the results template](assets/results.md) (one form for a whole
model, one for a component): the workload or case, the hardware by chip, memory and topology, the source and checkpoint revisions, the
arithmetic profile, settings that differ from the defaults, the table of arms with ranges, and what it shows and what isn't measured
yet. In the same change, [`docs/status.md`](../../../docs/status.md) gives its number with a link to it, and an open plan step that
still depends on it links it. In published docs, name raw results by a public-safe identifier; keep private run-folder names in the
step record. Credit the whole path's gain until a control isolates the cause.

When rheon replaces an earlier tool for a number, update every doc that credits the old tool.

## Profiling

Profile before optimizing: per-layer and per-stage timing marks from the engine itself, medians over many tokens. Pair start and end
marks before subtracting; a residual from subtraction isn't a measurement. Check the GPU's clock and busy time when a change makes
things slower for no clear reason: host round trips can drop clocks.
