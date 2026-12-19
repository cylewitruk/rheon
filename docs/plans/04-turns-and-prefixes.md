# Turns, shared starts and forks

Tracked in [#288](https://github.com/cylewitruk/rheon/issues/288).

Step 4 of the [roadmap](../roadmap.md). A coding agent sends its whole conversation again on every turn, and its helpers start
from the same instructions. Most of it was read before. This plan says what more is reused, what is kept, and what is dropped.

**Built:** one conversation in [the plain engine](../design/execution.md#the-plain-engine), with saved points at the end of each
prompt and where the caller marks, the least recently used dropped past a number of them. A request goes on from the longest one
its tokens start with: it may add tokens, change the held pick or something earlier, ask the same again, or go on after an end
token with a tool's output, and the engine says how many tokens it reused. [The runner](../design/text-and-serving.md#the-runner)
can also mark where the generation prefix starts. Sequences fork without changing the one they came from.

What follows is open. Branches take turns: running helpers at the same time is step 9, and saving to disk step 10.

## Branches

A conversation is called a **branch**, and has a name. A fork is a new branch that has its parent's past. A request goes on with a
named branch, with the longest saved point of any branch that its tokens start with, or with a fork. If something was dropped, it
is read again, so only time is lost. A request may also ask to be read from the start, to compare: where
[cuts](../design/numbers.md#what-independence-needs) change products, the last bits may differ from that, which is accepted.

A state can be made from a *borrowed* checkpoint, so that forking uses nothing up.

### What a branch remembers

| Part | Why |
| ---- | ---- |
| Its **tokens** | To find it, and to read it again |
| The **model** (weights, mask, adapters) and the **arithmetic** with its hardware profile | A state of another one is never used |
| How many tokens have been **read** | May be one fewer than in the transcript: the last picked token isn't read yet |
| What the engine **holds** | Saved together with the read count |

The engine's points have the first, the third and the last today.

### What is kept

Each branch's current state, to go on; the end of each prompt with its scores, to try again; and starts that the caller marks
(instructions, tools), for forks for helpers. A point is saved only after the step has really been published. After a rejected
guess, that is after the replay.

More points, inside long prompts, come when recorded edits show that they would save time. A plain list is enough until then.

## What a point costs

For the first target, at 100,000 tokens, from the sizes of its states:

| Part | Size | Shared with |
| ---- | ---- | ---- |
| Recurrent states and windows | 148 MB | Points at the *same* place. The next step makes new ones |
| Attention caches | 1.2 GB, plus room to grow | Every point of the branch, until it moves |
| Unfinished blocks | Small | |

A fork costs nothing until it writes: [the first of two branches to write goes on in place, the other moves
once](../design/backends.md#what-every-backend-provides). Growing and going back leave old memories behind, as long as a point uses
them. So memory is counted by *allocation*: each one once, and freed only when its last user is gone. The peak of a move or a first
write is known before it happens. A checkpoint says which allocations it keeps alive.

## What is dropped

Today a number of points is kept. With [budgets](02-plain-engine.md#memory), points have a share of them. When it is full:

1. Points of helpers that have ended.
2. Ends of old prompts, the least recently used first.
3. Marked starts, the least recently used first.

The current state of a live branch is never dropped, unless the caller says so. Nothing that is in use is dropped. If nothing can
go, an optional point isn't saved; a fork still goes ahead, as it costs nothing until it writes.

The report counts what really happened: tokens reused, tokens read again (both built), copies, bytes freed.

## Short follow-ups (11)

A follow-up of a few hundred tokens may use many experts of each layer once. It could push out those that writing needs a moment
later. So a request to the store says what it is **for**: a prompt, or writing.

- An expert that is loaded, or loading, is used by anyone.
- A prompt may only *replace* up to a set number of slots. It works in [waves](02-plain-engine.md#waves), down to one slot.
- It is apart from priority (needed now, or only a guess), and goes along to other hosts.
- **Off by default**, until measurements of the follow-up *and* of the misses right after it say otherwise.

## Tests not written yet

Turns, edits, retries, a dropped pick, the end token, a stop between chunks and the least recently used point are tested by the
engine suites (`rheon-sched-single`'s `testing::any`), which families declare in their `tests/engine.rs`. Left:

- *Whole prompts:* generated requests with and without saved points, against reading from scratch one token at a time: ids,
  scores, states; where cuts change products, how far they differ.
- *Branches:* generated turns, edits, retries, forks and drops, against the branch replayed as it happened.
- *The same tokens read in other ways* (cuts, written, guessed) through the engine: the same states. Below the engine, *Native* is
  tested.
- *Each kind of request,* with each thing the engine may hold.
- *Rejected guesses:* points after a replay; several accepted at once.
- *The same edit* inside a chunk of 17, with a nearer point there, and dropped: the same answer.
- *Other model:* each thing in its identity. A sequence or checkpoint of another model is refused today (`rheon-arch-glm5`'s
  `tests/model.rs`).
- *Memory:* peaks of a first write, a move and a growth, one byte below and at the budget; shared allocations; the last user; a
  full budget where nothing can go.
- *For prompts:* same picks and answers; slots replaced are counted; one usable slot; loaded experts are used wherever they are.
- *The generation prefix's point,* through each family's template on a made-up model: a tool follow-up, a new user turn, and
  several tool turns then a user's, with reasoning kept, dropped or its whitespace changed and tool results reordered, marks on
  and off; replies equal a fresh run's, and the reused counts are reported.

## To measure

- Follow-up time by length. What forks and going back cost.
- On recorded sessions, if their owner allows: how much is reused, and what more points would have saved.
- **The point where the generation prefix starts** (`mark_prefix` of `rheon-chat`'s runner, off), for a history that comes back
  with its last reply changed. On against off: prompt time, bytes kept, points evicted (the ready-made engines keep eight) and ids
  reused. It helps only where the difference starts after that point.

## Order

| | What | Needs |
| ---- | ---- | ---- |
| 1 | The generation prefix's point: its test, then on against off | CPU, then a free host |
| 2 | Named branches and forks in the engine, with the generated tests | CPU |
| 3 | A share of the budget for points | [Plan 2's budgets](02-plain-engine.md#memory) |
| 4 | Short follow-ups | Waves, a free host |
