# Helpers

Step 9 of the [roadmap](../roadmap.md). A coding agent sometimes starts two to four small helper agents. This plan lets several conversations share the engine without the main one feeling slow. Every conversation's text stays what it would be alone.

**Needs first:** [branches](04-turns-and-prefixes.md), and measurements of one conversation.

## First version

| Part | First | Later, if needed |
| ---- | ---- | ---- |
| Writing | Several conversations in one step, one row each | |
| Prompts | Between steps: one chunk or window at a time | Pausing inside a window |
| Guessing | A round runs alone, start to end | Together (step 12) |
| A tool's output | Read when it is there | Read early |

## The main conversation comes first

The user sets a goal, such as "at most 1.5 times slower than alone". It is a goal and not a promise: a helper's work that is already running can't be stopped, and helpers may push out experts that the main conversation needs next.

| Question | Rule |
| ---- | ---- |
| How is it measured? | Against the same conversation alone: time to first token, time per token, and the longest gaps. Waiting in line counts |
| What if the goal is missed? | Fewer helper rows per step; smaller prompt windows for helpers |
| What do helpers get? | A set share of the time, as long as the goal holds. If both can't be had, the engine says that it is overloaded |
| What is done only when idle? | Reading early. It never moves up |

The scheduler is told the time. The same events and times always give the same order, so it is tested on a fake clock.

## Writing together

| A conversation that | Needs |
| ---- | ---- |
| holds scores | No GPU: it picks at once |
| holds a token | One row in the next step |
| holds an end token | Nothing, until it gets more to read |

1. When a step starts, who is in it is fixed: which row is whose, in which version of their branch.
2. Attention, states and caches are each one's own. Experts that several rows need are loaded once.
3. At the end, all succeed or none does.
4. If one is cancelled meanwhile, its row is computed and thrown away. It keeps what it held. The others aren't affected.

Whoever is late joins the next step. If there are more rows than fit, the rest go in a later step: the main conversation first, then whoever has waited longest. Ties go to the older conversation.

## Prompts in between

A chunk or a window runs, then a writing step, then the next chunk. So the main conversation waits for one of them at most. How long that takes decides how big helpers' windows may be.

**Pausing inside a window** is only built if that wait is still too long. Then the one place to pause is after a layer's router has finished and before its experts are asked for:

- All earlier work, answers from other hosts, leases and scratch have ended. The next work hasn't been submitted.
- The paused step keeps its buffers and its place. Nothing else.
- Cancelling it there is immediate. Before that, what was submitted has to end first.
- One step may be paused. Writing steps never are.

## Reading a tool's output early

Built and measured by itself. The engine reads the first parts while the tool still runs, only when it is idle.

| Problem | Rule |
| ---- | ---- |
| Cuts in other places change the last bits | Only chunks whose cuts can't change any more are read. A chunk setting that needs to see everything says so, and then nothing is read early |
| Words may change when more text comes | The caller adds only tokens that are final |
| The last token needs scores | One complete chunk is always kept back until the end is known |
| The tool may be cancelled | Early reading happens on a private fork. It becomes the branch when the output is complete and the branch hasn't changed since. Otherwise it is dropped, after its running work has ended |

## Memory

Before a helper starts, each host checks the worst mix: its longest length, the main conversation's next step, a prompt in between (or paused), forks that write, messages, and at least one free slot.

- If it can never fit, it is refused.
- If it doesn't fit now, it waits. Smaller ones may pass it.
- Saved points that may go are dropped first. Nothing in use is.

Caches made of pages (`kv-paged`) come here too, for conversations that outgrow their space. Each new page is counted.

## Code

| Crate | Holds |
| ---- | ---- |
| `rheon-sched-batch` | Who takes part, shares of time, measuring |
| `rheon-kv-paged` | Caches that grow without moving |
| `rheon-checkpoint` | Branches that aren't complete yet |

## Tests

- *Same as alone:* text, scores, states and caches. Generated arrivals, ends, forks, orders of rows; very different lengths; one row more than fits.
- *Cancel:* before a step, in it, after it ended and before it is published, after that.
- *Failing:* a shared step fails; everyone tries again.
- *The goal:* on a fake clock with invented times, misses and late helpers.
- *Prompts in between:* on one and two hosts. If pausing is built: each layer, one slot, a late answer from another host, a cancel.
- *Early:* pieces of every size against everything at once; an end exactly at a cut; withdrawn at each point; an edit of the branch meanwhile; a held token.
- *Memory:* one byte below and at the peak of every mix, on each host; waiting, passing, refusing.

## Measured

The main conversation with 0, 2 and 4 helpers; helpers' time; loads per step by number of rows; the longest wait; how often a tool gives more than a chunk.
