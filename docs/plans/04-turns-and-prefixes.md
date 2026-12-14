# Turns, shared starts and forks

Step 4 of the [roadmap](../roadmap.md). A coding agent sends its whole conversation again on every turn. Most of it was read before. This plan says what is reused, what is kept, and what is dropped.

**Needs first:** the [plain engine](02-plain-engine.md).

## What may be reused

**A saved point is used for any request that starts with the same tokens:** going on with a named branch, a whole prompt from the
longest saved point with the same tokens, or a fork. Where the [cuts](02-plain-engine.md#chunks) change products, the last bits may
differ from reading from scratch; that is accepted. A request may ask to be read from the start instead, to compare.

A conversation is called a **branch**. A fork is a new branch that has its parent's past. If something was dropped, it is read again, so only time is lost.

## What a branch remembers

| Part | Why |
| ---- | ---- |
| Its **tokens** | To find it, and to read it again |
| The **model** (weights, mask, adapters) and the **arithmetic** with its hardware profile | A state of another one is never used |
| How many tokens have been **read** | May be one fewer than in the transcript: the last picked token isn't read yet |
| What the engine **holds**: nothing, scores, a picked token, the end | Saved together with the read count |

## When a request comes in

For a branch, its tokens are compared with the request's, from the start:

| The request | What happens |
| ---- | ---- |
| Adds tokens | The held token is read once (it is in the request, too), alone or with the new ones as the [chunk setting](02-plain-engine.md#chunks) says |
| Ends before the held token, or changes it | The held token is thrown away |
| Changes something earlier | The branch goes back to its closest saved point before that, and reads on from there |
| Is what was read, exactly | The saved scores are used, if that point has them. Else it goes back a little and reads again |
| Adds a tool's output after the end token | The end token is read first |

The report says how far a request matched. A client that changes an early token each time (a date, say) can then be fixed.

## What is kept

To begin with, three kinds of point:

| Point | For |
| ---- | ---- |
| Each branch's current state | Going on |
| The end of each prompt, with its scores | Trying again |
| Starts that the caller marks (instructions, tools) | Forks for helpers |

A point is saved only after the step has really been published. After a rejected guess, that is after the replay.

More points, inside long prompts, come when recorded edits show that they would save time. A plain list is enough until then.

## What a point costs

For the first target, at 100,000 tokens:

| Part | Size | Shared with |
| ---- | ---- | ---- |
| Recurrent states and windows | 148 MB | Points at the *same* place. The next step makes new ones |
| Attention caches | 1.2 GB, plus room to grow | Every point of the branch, until it moves |
| Unfinished blocks | Small | |

- A fork costs nothing until it writes. Then it copies its caches, and the parent keeps its own.
- Growing and going back leave old blocks of memory behind, as long as a point uses them.

So memory is counted by *allocation*: each one once, and freed only when its last user is gone. The peak of a move or a first write is checked before it happens.

## What is dropped

Points have a share of the [budget](02-plain-engine.md#memory). When it is full:

1. Points of helpers that have ended.
2. Ends of old prompts, the least recently used first.
3. Marked starts, the least recently used first.

The current state of a live branch is never dropped, unless the caller says so. Nothing that is in use is dropped. If nothing can go, an optional point isn't saved; a fork still goes ahead, as it costs nothing until it writes.

The report counts what really happened: tokens reused, tokens read again, copies, bytes freed.

## Short follow-ups (11)

A follow-up of a few hundred tokens may use many experts of each layer once. It could push out those that writing needs a moment later. So a request to the store says what it is **for**: a prompt, or writing.

- An expert that is loaded, or loading, is used by anyone.
- A prompt may only *replace* up to a set number of slots. It works in waves, down to one slot.
- It is apart from priority (needed now, or only a guess), and goes along to other hosts.
- **Off by default**, until measurements of the follow-up *and* of the misses right after it say otherwise.

## As built first

One branch, in the engine itself; named branches and forks come after. The engine keeps its conversation's tokens and a short list of
saved points: its current state, the end of each prompt with its pick, and starts that the caller marks; each holds the
engine's state with the sequence's, as [plan 2](02-plain-engine.md#what-a-point-holds) says. Points are saved only at committed boundaries. A request is the whole
conversation, as an agent sends it. Its tokens are compared with the branch's; the engine goes back to the longest saved point that
matches, and reads the rest. Comparing is done before the step is staged, on the host, and costs a scan of the tokens. Dropping is
the plain order above, least recently used, within a number of points the caller sets.

## Code

| Crate | What changes |
| ---- | ---- |
| `rheon-checkpoint` | Branches, points, dropping, reports |
| `rheon-core` | A checkpoint says which allocations it keeps alive. A state can be made from a *borrowed* checkpoint, so forking uses nothing up. Requests to a store say what they are for |
| `rheon-sched-single` | Opening a request, and what is left to read |

Branches take turns. Running helpers at the same time is step 9, and saving to disk step 10.

## Tests

- *Whole prompts:* generated requests with and without saved points, against reading from scratch one token at a time: ids, scores, states; where cuts change products, how far they differ.
- *Branches:* generated turns, edits, retries, forks and drops, against the branch replayed as it happened.
- *The same tokens read in other ways* (cuts, written, guessed): the same states.
- *Each line of the request table*, with each thing the engine may hold; a cancel between chunks.
- *Rejected guesses:* points after a replay; several accepted at once.
- *The same edit* inside a chunk of 17, with a nearer point there, and dropped: the same answer.
- *Other model:* each thing in its identity.
- *Memory:* peaks of a first write, a move and a growth, one byte below and at the budget; shared allocations; the last user; a full budget where nothing can go.
- *For prompts:* same picks and answers; slots replaced are counted; one usable slot; loaded experts are used wherever they are.

## Measured

Follow-up time by length. What forks and going back cost. On recorded sessions, if their owner allows: how much is reused, and what more points would have saved.

One more point is built and unmeasured: where the generation prefix starts (`mark_prefix` of `rheon-chat`'s runner, off), for a
history that comes back with its last reply changed. On against off: prompt time, bytes kept, points evicted (the ready-made engines
keep eight) and ids reused. It helps only where the difference starts after that point.
Its test, through each family's template on a made-up model: a tool follow-up, a new user turn, and several tool turns then a user's,
with reasoning kept, dropped or its whitespace changed and tool results reordered, marks on and off; replies equal a fresh run's, and
the reused counts are reported.
