# Baseline and checks

Step 1 of the [roadmap](../roadmap.md). Before we make anything faster, we need three answers that we can repeat:

| Question | How it is answered |
| ---- | ---- |
| **Is it right?** | Three comparisons, [below](#three-comparisons) |
| **How fast is it, and where does the time go?** | [Workloads](#workloads) and [marks](#where-the-time-goes) |
| **Is the model still as good?** | A [quality test](#quality-test), for changes that may alter answers |

## Three comparisons

| | With | How closely | For |
| ---- | ---- | ---- | ---- |
| **Right** | The model's public code, at a fixed version and path | Within [published limits](00-numbers-and-speed.md#checking-right) | Everyone, in public CI |
| **Independent** | rheon itself, reading the same conversation one token at a time | Every byte | Each way of scheduling work |
| **Replay** | A recorded run of another engine | Every byte, on the GPU it was recorded on | Finding the first difference |

The first uses small made-up models and scripts, and needs no private files. The second needs only rheon. The rest of this section is about recorded runs. They serve both: a recorded run of *rheon* is what a new schedule is compared with.

## Reference runs

A **case** is the input. A **capture** is what the engine that is compared with made of it. Both are files.

### What a case says

| Part | Why |
| ---- | ---- |
| Which weights and config (names, sizes, SHA-256) | Another checkpoint is refused |
| The engine's revision, settings and arithmetic, the kind of GPU, and for other engines the [product limits](../design/backends.md#product-arithmetic) they used | Bytes are only promised for those |
| The **given** steps: prompt tokens with their chunk sizes, drafts, checkpoints, restores, forks | A run can be repeated. In Replay, chunk sizes also decide the last bits |
| Which rows the head scored, and in what groups | Scoring all rows instead of the last is another computation |
| The **expected** results: each picked token, how many drafts were accepted, the correction token, the end | The engine has to find these itself. They are never fed in, or a broken check would go unseen |
| The expert mask and combine order, if any | |

Text is never part of a case, only token ids.

### What a capture holds

- *Always:* picked ids, and the scores of the rows that the run scored anyway.
- *At chosen steps, per layer:* input, attention output, expert output, streams, route (ids, order, weights), and the states and caches after the step was published.

Each tensor has a name, a type, a shape and the range that counts. A cache is compared by its rows, however they are stored, so a cache kept in pieces equals one kept in one block.

Tensors go in a safetensors file, with a JSON list beside it.

### Rules

- **A capture counts only if it repeats:** two runs in two processes are equal byte for byte. Otherwise the report names the first tensor that differed, and a qualification that needs the case stays *incomplete*: it can't be passed by leaving the case out.
- **Captures stay out of this repository.** They come from weights and inputs that aren't public. `RHEON_CAPTURES` names the folder. Without it, those tests are skipped on a developer's machine; a *qualification* run fails instead.
- **The first difference is reported:** step, layer, name, row and column, both values, how many differ, and by how much. Tensors are compared in the order they were computed.
- **Nothing is left out:** a captured tensor that the engine never offered is a failure.
- **The CPU is compared within a bound** per kind of operation and type.

### Looking without changing

The engine has an observer, a type parameter that does nothing by default. It is offered named buffers once they are bound, and copies what it wants. A copy is extra work and keeps a buffer alive longer, so it can't be shown to change nothing by argument. Instead:

- Only values that the run computes anyway are captured.
- Copies are kept until the batch has succeeded. Committed state is read after it is published, or replayed.
- A test runs the same case with and without the observer, and compares ids, scores and states.
- **Runs that are observed are never timed.**

### Who runs a case

The outward API has no checkpoints, verified drafts or chunk sizes, so cases run on the step driver below it, which belongs to the engine of [step 2](02-plain-engine.md). Production builds have the driver and not conformance. On the CPU, with made-up weights, it exists first.

### Cases, smallest first

| Case | What it shows |
| ---- | ---- |
| 1, 16 and 17 tokens, then 8 decoded | Both kinds of prompt |
| 513 tokens, then 32 decoded | A group of one row |
| Past `topk`, in the middle of a group and at its edge | Dense and sparse attention |
| Drafts of 1 and 3; none, some and all accepted; an end token drafted, right and wrong | Verify, rollback, replay |
| A restore, a fork, and both continued | Checkpoints |
| Several thousand tokens in the reference's own chunks | Growth, many blocks |
| 100,000 tokens | Long context. Its prefix is read in the recorded chunks, until saved states can be loaded |

## Workloads

A workload is a list of requests, with their tokens, when each arrives, and how many tokens it writes. Picks are greedy. Two runs with the same arithmetic must pick the same tokens, or the time doesn't count. Engines with *different* arithmetic (MLX and rheon, say) are timed on the same recorded tokens, fed in, so that they do the same work. How good their own answers are is the quality test's question.

| Workload | Requests |
| ---- | ---- |
| Cold prompt | 2,000, 16,000, 64,000 and 100,000 tokens |
| Follow-up | 200 and 2,000 more tokens, on a conversation in memory |
| Writing | 256 tokens at each of those lengths |
| With helpers | The main conversation writing, while 2 or 4 others arrive, read 4,000 tokens and write 200 |

A text that ends early is written again from a point where it doesn't, so that every run has its 256 tokens. Prompts are public code. Real sessions are used only if their owner agrees, and stay outside.

### What is measured

| Number | Meaning |
| ---- | ---- |
| Time to first token | From when a request arrives to when its first token is out |
| Time per token | All wall time, divided by the tokens that were kept |
| Gaps | Time between one release of tokens and the next: p50, p95, longest. Guessing can release several at once |
| Helpers | Their total time, and how much they slow the main conversation |

### Comparing A and B

1. **Decide before running,** in writing: the one main number, the gain worth having, the loss allowed elsewhere, how many blocks, and when to stop.
2. **Run A against A first.** That shows how much runs differ by themselves, and so how many blocks are needed.
3. **Run blocks of AB and BA in random order.** Before each run, the same starting state is put back: expert cache, conversation, file cache, and time to cool down.
4. **A block is one data point.** Tokens of one conversation depend on each other, so they aren't counted as many.
5. **Report the 95% interval of the difference.** If it includes both "worthwhile" and "nothing", the answer is *not known yet*.
6. **Keep every block.** One is left out only for a reason that was written down before and that doesn't look at the result, such as a busy host.

### Hosts

Every run records CPU, GPU clock and power, disk, memory pressure, swap and file cache of every host. It doesn't start while something else uses them, unless told to. Early on, it checks that the path it means to measure is the one that runs, and when the first token is out, that it is the recorded one (only between runs with the same arithmetic). If not, it stops. (A cold prompt of 100,000 tokens may take minutes, so the first check can't wait for a token.)

## Where the time goes

`rheon-observe` records **marks**: what happened, when, on which thread or GPU queue, and for which step, layer and batch. They go into a ring per thread. When it is full, marks are dropped and counted.

- **Marks know what they waited for.** Each wait names the batch or signal that ended it, and each queue its order. Times alone can't show which of two things released a join.
- **One clock.** Metal gives GPU times on the system's clock; that they match the host's is checked at the start of each run, and the error is printed.
- **The critical path** is found from the end of a step backwards: what did this wait for? Intervals don't overlap, so they add up. At least 90% of the median step has to have a name. What has no edge is "unknown", and isn't spread over the rest.
- **Two branches in parallel** are reported per layer, with which was last.
- **Cost:** marks on against marks off is a comparison like any other. If they cost more than 1% of a token, fewer are sampled.
- **Time per kernel** comes from a diagnostic mode: GPU counters where the GPU has them, or a command buffer per kernel. It changes totals, so it is never used for them.

Marks for several hosts come with [step 3](../roadmap.md#order). The reference's own profile is taken with its own tools, as Phase 1 asks, and uses the same names.

Use these measurements to [predict changes in decode time](44-decode-cost.md) and check them on held-out runs.

## Quality test

For steps 13 and 14 of the roadmap, and for a new arithmetic before it becomes the default. Its baseline is taken with the unmodified model.

- **Tasks:** coding problems that are checked by running tests. No one tunes on them. Calibration data never shares files or repositories with them.
- **Three sets:** one to try things on, one to choose between candidates, and a fresh one to confirm the winner, used once.
- **Pinned:** tokenizer, chat format, tool protocol, environment, test revisions, budgets of tokens and turns.
- **Paired:** each task is run by both models. The result is how many were lost and won.
- **The question is "not much worse".** A candidate passes if the one-sided 95% upper bound of its net loss is below the margin. So the test needs enough tasks to say so. The margin, the method (an interval for paired shares) and the chance of passing an equal candidate (say 80%) are fixed first, and give the number of tasks.
  For scale: with 300 independent tasks, of which 15% differ, an equal candidate's loss is still only known to be below about 3.7 points. A margin of 2 points needs several times as many.
- **Tasks from one repository aren't independent,** and the interval accounts for that.
- **Unstable tasks** (another result from the same model) are looked into. What is left out is listed, with the reason, before any candidate runs.
- **Also reported:** answers that don't end, tool calls that can't be read, length.
- **Sandbox:** generated code runs without network, as another user, with limits.

## Crates

| Crate | Holds |
| ---- | ---- |
| `rheon-conformance` | Cases, captures, comparing |
| `rheon-observe` | Marks, critical paths, host samples |
| `rheon-bench` | Workloads, comparisons, decision records |

None of it is in a build that doesn't ask for it.

## Tests

- *Comparing:* a difference planted in each tensor at each layer is reported there and nowhere earlier; missing tensors, other shapes and types, NaN; another checkpoint, revision, limits or GPU; a cache in one piece against several.
- *Cases:* a verifier that accepts too much, too little, or forgets the correction token is found out; expected results are never read by the engine.
- *Looking:* with and without, on both backends.
- *Paths:* invented marks with known paths, two branches, gaps, missing edges, dropped marks; a clock that is off.
- *Comparisons:* invented runs with known gains, noise and drift: found, not found and "not known yet" as often as they should be.
- *Workloads:* wrong ids, an early end, arrivals on a fake clock, a busy host.
- *Quality:* invented candidates with known losses, with and without tasks that depend on each other; code that escapes, loops or connects.

## Order

| | What | Needs |
| ---- | ---- | ---- |
| 1 | Cases, captures, comparing and the driver, with made-up weights | CPU only |
| 2 | Marks and critical paths, on invented marks | CPU only |
| 3 | The observer in the engine | Step 2 of the roadmap |
| 4 | Captures and the reference's profile | Free hosts |
| 5 | Quality tasks and their baseline | Free hosts, and the decisions below |

## For the maintainer to decide

1. The main number for speed, and how much loss elsewhere is acceptable.
2. Which mix of work is typical, and whether real sessions may be used.
3. For quality: the margin, where tasks come from, how much time the test may take, and whether wins on some tasks may make up for losses on others.

None of these holds up steps 1 and 2.
