# Several conversations, the main one first

Tracked in [#160](https://github.com/cylewitruk/rheon/issues/160).

A coding agent sometimes starts two to four small helper agents. Today [the server](../design/text-and-serving.md#the-server) runs
one request at a time, so a helper's reply holds up the main conversation's next turn whole. This plan lets several conversations
share one engine, step by step and then in one step, without the main one feeling slow, and every conversation's ids, scores and
states stay what they would be alone ([composition invariance](../design/composition.md#capabilities-and-composition)).

**Why it may pay.** In the reference prototype, eight sequences decoded in lockstep gave 6.04 tokens a second in all, against 312 ms
a token for one, each equal to its solo run ([sources](../design/sources.md#reference-prototype)). Nothing here is measured in rheon
yet.

**Needs first:** [plan 31's concurrent conversations](31-agent-benchmarks.md#concurrent-conversations) through today's queue, which
shows whether waiting in line costs the main conversation enough; and named branches and forks in the engine ([plan 4](04-turns-and-prefixes.md),
its step 2), as each conversation is a branch.

## What is so today

- `rheon-sched-single`'s `Engine` holds one conversation: its sequence, what it holds (`Held`), its saved points and how it chooses.
- A step already advances several sequences and publishes all or none: `Step` stages each, `Submitted::finish` takes an accepted
  count per sequence, and a member accepting none keeps its committed state ([sequence state](../design/execution.md#sequence-state)).
- `Decode { sequences }` takes a variable count: GLM-5's, Qwen4's and Llama's tests decode two sequences at different lengths in one
  step. `Verify { draft }` and `Prefill { tokens }` are for one sequence, and the decoder's decision of a check assumes that several
  sequences decode one token each.
- `ExactOn<B>`, a row's bytes its own whatever shares the call, is claimed for decoders of routed experts whose model claims
  `ExactModel<B>` and whose route claims `ExactRoutes<B>`: GLM-5's. Models built of a spec (`Described`: Qwen4's, Llama's), Qwen4's
  `Packed` route and dense decoders don't claim it.
- An expert store's request carries the step's rows and leases each distinct expert once. `Lookahead` guesses from a step's first
  row unless `every_row` is set, and treats a step of `guesses.many` rows or more as a prompt's.

## The main conversation first

Each request is a **main** or a **helper** conversation (by a request header: [decided](#decided)). Conversations of one
class are equals: the longest wait first, ties to the older conversation. Latecomers join the next step.

| Term | Meaning |
| ---- | ---- |
| Goal | A factor the user sets, such as "at most 1.5 times slower than alone". A goal, not a promise: a running step isn't stopped, and helpers' experts may push out the main conversation's |
| Alone | For each step a main conversation is in, the latest measured time of a step of the same kind (a decoded id, a chunk of that length, a check of that width) with that conversation alone in it. Until one is measured, the goal isn't judged for that kind, and helpers get their share and no more |
| Window | A main conversation's last ids, a number set; its first id counts as one. A miss leaves the window as later ids come |
| Missed | In some main conversation's window, its time per id, waits included, is above goal × alone; or its time to first id, or its longest gap, is. Each main conversation is judged against its own alone times |
| Share | Of the wall time while a helper wants a step: what helpers get. In turns, a helper's step counts whole; in a joint step, `max(0, elapsed − alone)`, where alone is the latest measured step with only its main rows, as many of them; a step with none measured is charged whole |
| Overloaded | Helpers got less than their share over the last window while the goal was missed. Health says `overloaded` until they get it again; the log counts it |

**Who gets the next step.** While no main conversation wants one, helpers. Else, while helpers are under their share and the goal
holds, a helper's turn (or helper rows beside the main rows); otherwise the main conversation. A miss takes away one step of helper
rows or chunk length, down to none; a window without a miss gives one back, up to the settings.

**The scheduler is told the time.** Its decisions are a pure function of the events and the times it is given: arrivals, steps
wanted, steps published, cancellations. The same events and times give the same order, so each rule above is tested on fake-clock
timelines that spell out the expected order.

All of it is settings, given or from the topology: the goal, the share, the window, the most rows a step may hold, helper chunk
lengths. Nothing assumes a number of conversations, ranks or a size of memory.

## Each conversation's own

| Part | Whose |
| ---- | ---- |
| Sequence state, caches, recurrent states, rows | Its own. A helper forked from a marked start shares the prefix until it writes: [the first of two to write goes on in place, the other moves once](../design/backends.md#what-every-backend-provides), or with [paged caches](41-kv-cache.md) copies a tail |
| What it holds, how it chooses, its guess | Its own, as the plain engine keeps them, with each member's chooser and limit in a joint step |
| Saved points | Its own, as many as it would keep alone. Sharing one count waits for [plan 4's share of the budget](04-turns-and-prefixes.md#what-is-dropped), which drops ended helpers' first |
| Expert slots, the guesser of experts, link buffers | Shared by every conversation on that rank, as today by every step |

The plain engine's record of one conversation (held, points, choice, tokens) moves into a piece both engines use, the plain engine's
bytes unchanged.

**Cuts stay a conversation's own.** Where a path isn't qualified Independent (GLM-5's `Replay` rounds chunks of more than 16 rows
otherwise than shorter ones), each conversation's chunks are the ones it would read alone (`Settings::chunk`), and helper chunks
aren't shortened. Shorter helper chunks, as a lever of the goal, are only for qualified paths.

## Writing together

| A conversation that holds | Needs |
| ---- | ---- |
| `Ready`, chosen as this call asks | Nothing: it is returned |
| `Ready`, chosen otherwise | What the plain engine does: chosen again from kept scores, or read again from the nearest point before it |
| `Returned` | One row in the next step, or a check's rows ([step 4](#guessing-together)) |
| An end token returned | Nothing, until it gets more to read |

1. Members are fixed when a step starts: which row is whose, in which version of its branch.
2. Attention, states and caches are each one's own. An expert several rows need is leased once.
3. Each row is chosen by its own member's chooser and limit; on the device where the device's chooser takes that row, else on the host.
4. All publish or none does.
5. A member cancelled after its step started has its row computed and its staged rows discarded (none accepted); it keeps what it
   held, and the others go on.
6. A failed step fails each member's call with its cause, each keeping what it held, as alone. A lost link stops all, as today.

**Rows join only where a row's bytes don't depend on its neighbours:** the model `ExactOn<B>` (a bound, with a compile-fail test) and a
profile that rounds a row by itself (`Native`, checked when the engine is built). Otherwise conversations take turns, a step each.
Joining is the builder's choice, turns the default; turns need no bound. Step 2 adds, in `rheon-decoder`, `ExactModel` for models built of a
spec whose choices claim it (Qwen4's and Llama's) and `ExactOn` for dense decoders, and in `rheon-layers` `ExactRoutes` for `Packed`, each proven by fixtures of several rows against each alone.

## Prompts in between

A prompt chunk runs alone, then the next step of rows, then the next chunk. With one main conversation it waits for one helper chunk at
most; with several, for one chunk of each other conversation ahead of it. Rows of a chunk joined with decoded rows aren't in this plan.

**Pausing inside a chunk** becomes an issue only if step 1 shows the wait still too long. Its one place: after a layer's
router and before its experts are asked for, once earlier work, other ranks' answers, leases and scratch have ended; the paused step
keeps its buffers and place; one step at most; steps of decoded rows never.

## Handles

Each request's runner drives a handle that implements `TokenEngine`: a call waits for the step it is in.

- A handle is bound to its request's stop flag. A call that hasn't joined a step yet returns stopped; one in a step is treated as
  cancelled there (above) and returns stopped once the step ends.
- `decode` can't say stopped today: it returns a pick or an error. It gains a stopped outcome, which the runner takes as cancelled
  before it counts a pick. That is the runner's one change.
- `read_with` keeps its mark and its stop after a chunk: completed chunks stay read, as in the plain engine.
- A runner and its stream writer run on the request's own thread, never the scheduler's, so a slow reader delays only its own
  conversation's next call; past the send budget it is cancelled, as today.

## With experts and guessing

- **One request a layer a step.** The step's rows ask the store once. Which conversation an expert was for is joined from the routes
  to the store's recording, as the recording counts uses in all.
- **Keep rules unchanged.** A helper's use counts as the main one's. Whether helpers push out the main conversation's experts is
  measured (its misses with 0, 2 and 4 helpers); weighing uses by class is an experiment for later, and changes no answer either way.
- **Guessing experts.** `every_row` on against off for joint steps, and `guesses.many` measured again so that a step of decoded rows
  isn't taken for a prompt.
- **Guessing tokens.** A round runs alone at first. Several conversations in one round are [step 4](#guessing-together).
- **On several ranks.** The scheduler lives on the rank that routes; a serving rank sees rows only and holds no conversation's state.

## Memory

**Slots.** Until [plan 2's waves](02-plain-engine.md#waves) split a step that needs more experts than a rank has slots, a joint step's
rows are fewer than would let its picks need more slots than a rank's store has. A rank's need in a layer is its rows' picks, at most
the experts placed on it there; dense models and ranks without local experts need none. Each rank says its slots in the start-up
handshake, whose acknowledgement of the placement today reports what its guesser needs.

**Admission.** Before a helper starts, the rank that holds the conversations' states checks its worst mix: every admitted conversation
at its longest length, the new one's too, outstanding steps, the next step at the most rows, a chunk in between, forks that write and
the move a first write costs, and messages. A conversation's longest length is its prompt plus its reply's limit, else the context's end. With neither,
it is what it holds and its next step, checked again before each of its steps; a helper whose next step doesn't fit waits there, its
reply not cut. When no admitted conversation's next step fits and no outstanding work would free enough, one step goes on over the budget, by the
main-first order, and the mix is checked again; going over is reported, as plan 2's budgets are sizes. Refusing before admission stays
apart from this. Other ranks hold no conversation; their worst case is a step at the most rows, counted when the engine is built.
Counting needs [plan 2's](02-plain-engine.md#memory) allocations counted once and its budgets.

- Never fits: refused, by name, with a status before any byte or event of a reply (`response.created` included), as the queue's bound
  is. This rule is for helpers; one conversation's budget stays a size, not a wall.
- Doesn't fit now: it waits; smaller ones may pass it.
- Droppable saved points go first, on paths qualified Independent only: elsewhere a dropped point changes later cuts, so it waits
  instead. Nothing in use goes.
- With paged caches, shared allocations count once, with room for diverging tails, and helpers are admitted against the combined peak
  ([plan 41](41-kv-cache.md#budget-and-admission)).

## Guessing together

Several conversations in one round, a fixed number of guesses each. `Verify` takes several sequences, and the decoder's decision of a
check keeps each member's own count.

- **Rows:** one for the held id plus one per guess. Whole rounds move to a later step, never cut.
- **Who guesses:** the main-first rules, then rows left go to guesses expected to bring more ids for their time. A slow helper's
  guesser never holds up the main one.
- **Keeping:** each keeps none, some or all of its rows; a cancelled one none.
- **Publishing:** every member is checkpointed before the round. A member whose state asks to read its kept rows again
  (`Commit::Replay`) does so before any id is returned; if that fails, every member goes back to its checkpoint and the call fails.
  Until the round succeeds, no member's new state is visible to another request, also while a rollback waits for retiring work.
- **Widths:** a mix of conversations has its own width test.

## Reading a tool's output early

Only when the engine is idle, and only on paths qualified Independent; otherwise nothing is read early. The caller adds final ids only;
one id is held back until the end is known; it reads on a private fork that becomes the branch only if the output completes and the
branch hasn't changed, else is dropped after its running work ends.

Over OpenAI's APIs a tool's output comes whole in the next request, so this serves callers of the runner in a program, not the server.
That is why it comes last.

## Code

| Crate | Holds |
| ---- | ---- |
| `rheon-sched-single` | The plain engine, over the shared piece of one conversation's record |
| `rheon-sched-shared` (new) | Several conversations: classes, the schedule (pure, told the time), turns and joint steps, the goal and share, admission, handles |
| `rheon-core` | `Verify` for several sequences (step 4) |
| `rheon-decoder` | `ExactModel` for models built of a spec, `ExactOn` for dense decoders (step 2); a check's decision per member (step 4) |
| `rheon-layers` | `ExactRoutes` for `Packed` (step 2) |
| `rheon-sample`, `rheon-chat` | `decode`'s stopped outcome, and the runner taking it as cancelled (step 1) |
| `rheon-parallel-expert` | Each rank's slots in the start-up handshake (step 2) |
| `rheon-serve` | Several requests at once, each runner on its own handle and thread; a request's class; health and log lines with each request's waits |
| `rheon` | The builder's choice of the plain or the shared engine, and of turns or joint steps |

## Order

Each step is adopted alone, and stays only if its measurements say it pays and it changes no answer. Measured, from step 1 on, on the
same traces and cache warmth as the step before: the main conversation's time to first id, time per id (median and p95) and longest
gap against alone; helpers' progress (ids and replies finished); how often the goal held; the longest wait in line. Recorded in
[`docs/benchmarks/serving/`](../benchmarks/serving/README.md), each with its workload, revision and hardware (chip and memory).

| Step | Work | Evidence before moving on |
| ---- | ---- | ---- |
| 1. Turns | `rheon-sched-shared` and the server on it: conversations take turns a step at a time (a chunk, a decoded id or a round), prompts in between | Every conversation's ids, scores, states and cache bytes equal to its run alone, under generated arrivals, ends, forks, row orders and cancels before, in and after a step, on 1 to 4 emulated ranks with unequal budgets; prompts in between on one and two ranks; the goal and share on fake-clock timelines, cold starts, several main conversations and a miss leaving the window included. Against today's queue on plan 31's traces, with 0, 2 and 4 helpers |
| 2. Writing together | Decoded rows of several conversations in one step, where exact; the claims for models built of a spec, dense decoders and `Packed` | The same equality, also one row more than fits, a shared step failing, a member cancelled before publishing, and each family's rows against each alone. Against step 1: ids a second in all, step time and expert loads and misses by rows, the main conversation's misses |
| 3. Admission | Each worst mix, waiting and refusing; after plan 2's counting and budgets, and plan 41's pool where it is built | One byte below and at each mix's peak, dense and with experts; waiting, passing and refusing; a helper outgrowing the budget alone, and two growing helpers that each fit alone but not together, both going on. Peak memory against the computed mix |
| 4. Guessing together | [As above](#guessing-together) | A fixture that forces `Commit::Replay` and fails its re-read, rolling back every member; recurrent states kept in part. Against writing together without guessing and with guessing one at a time |
| 5. Reading early | A tool's output read on a private fork while idle | Pieces of every size, withdrawn at each point, with an edited branch and a held id. From traces, how often a tool gives more than a chunk; the main conversation's time to first id after a tool's output, against reading it whole |

**Held against unlike families:** GLM-5 (latent attention, a layer that guesses, routed experts), Qwen4 (recurrent states beside
picked attention) and Llama (dense, no experts) run each step's equality tests on the CPU on made-up models, admission included.
Nothing in the scheduler knows a family: each conversation's rows and states are its model's.

## Decided

By the maintainer, on 2026-12-18:

- **A helper says so by a request header** (`x-rheon-class: helper`); a request without one is main, so a single agent sees no change.
  A harness that can't set headers per agent may later get a server setting that maps `x-rheon-label` values to classes.
- **The goal, share and window have no defaults** until step 1 has measured them.
