# Loading experts

Step 6 of the [roadmap](../roadmap.md). The model is larger than memory, so some experts are read from disk when they are needed. Meanwhile the GPU often waits.

First a solid base is built. Then six ideas are tried on it, one at a time. The base also *runs a mask* that the user gives: hidden experts are never picked, read or kept.

**Needs first:** the [plain engine](02-plain-engine.md), [two hosts](03-expert-parallel.md), and marks that show where time goes.

## What counts

For the first target, one expert is 14.2 MB. At 6 GB/s, that takes 2.4 ms in the ideal case. A token uses 8 experts in each of 42 layers.

The goal isn't faster reading. It is **less waiting**: how long a token was held up because a load wasn't done. [Phase 3's gate](../design.md#phases) asks for at most half of the baseline's waiting, with the same requests, slots and starting state.

## The base

### Reading

| Part | Rule |
| ---- | ---- |
| **Where things are** | A checked list: for each *part* of each matrix (weights, scales and biases are stored apart), its file, place and length, and where it goes in the slot. Made from the file headers |
| **How** | Straight from the file into the slot, not through the system's file cache. Reads come back short sometimes; the rest is read, and an early end is a failure |
| **Who** | A few threads, one slot each, to begin with. Several threads on one slot only if that is faster |
| **Pieces** | About 1 MB. Between pieces, a thread takes the most urgent one. The size is tried out |
| **Counting** | Bytes asked for, and bytes the disk really read. Pages that happen to be in the file cache may still be used |

**A new right for slots.** Today's writer copies bytes in, and promises that a write that doesn't fit changes nothing. A direct read can't promise that: a failed one leaves half of it behind. So there is a second, optional right: *the slot's memory is yours until you give it back*. It lends checked ranges that don't overlap.

It is given back only when every thread that had a range has stopped, also after an error or a cancel. Only then is the load reported, once. Nothing reads a failed slot. Backends that must copy keep today's writer.

### Requests

| Rule | Detail |
| ---- | ---- |
| **One step to reserve** | Find it, join a load, or start one, under one lock. Reading happens outside it |
| **Same order back** | Also if an expert is asked for twice |
| **Returns at once** | The GPU's work is submitted once its loads have succeeded |
| **Needed first** | A needed expert that is already being read as a guess moves to the front, with the pieces that are left |
| **Joined loads stay** | If one who waits gives up, the load goes on for the others |
| **Room for what is needed** | Guesses may never take the last slots or fill the queue |
| **Failure** | Everyone who waits sees it. The next request starts again, in a slot nothing uses. Another copy of the file is tried only after all writes to that slot have stopped |

Reads that the disk already has, and other urgent ones, still come first. So there is no promise of how long an urgent read waits. It is measured while the disk is busy.

## The ideas

| | Idea | First question | Answered by |
| ---- | ---- | ---- | ---- |
| 8 | **Read ahead in prompts** | Are there free slots while a layer runs? | Counting, then a trial |
| 10 | **Better rules for what to keep** | How far are simple rules from the best possible? | Replay |
| 9 | **Guess for the next token** | How much could even perfect guesses save? | Replay |
| 12 | **More disks** | Is the disk the limit? | Marks |
| 13 | **Disk straight to GPU** (Metal's own reading) | Faster, and as safe when it fails? | A small program |
| 14 | **Experts used together side by side on disk** | Does it help at 14 MB each? | A small program |

### Replay

The engine records what happened: which experts were needed, which were guessed and when that guess could first be made, how long computing took, when slots were free again, and what other hosts did. A program plays it back with other rules, using the store's own code and a pretend disk.

**Its clock has to react.** If a rule saves a millisecond, the next layer asks a millisecond earlier. So times are worked out again from what depends on what, not taken from the recording. The pretend disk gets its speed, and how that changes with many reads at once, from measurements of the real one.

Two limits show whether an idea can be worth it:

| Limit | Meaning | Careful |
| ---- | ---- | ---- |
| **Fewest loads** | A rule that knows the future | Too good to be true: it ignores slots that are in use |
| **No waiting** | Every needed expert is there at once | Too good as well: it takes no time, disk or slots |

What guesses can *really* save is found by charging them for all of that. (One known number: on one recording of the prototype, perfect guesses for the next layer saved at most 17%.)

Replays are checked against live runs before they decide anything. Rules are tuned on some recordings and judged on others. A recording holds expert numbers only, but belongs to whoever's session it was.

### Read ahead in prompts (8)

A large chunk may use most experts of a layer. How many is measured. If it is most, reading the next layer's early is mostly right. It is still a guess, as that layer hasn't picked yet. So:

- Each host reads ahead only what it owns, into slots that are free.
- The current layer's [waves](../design.md#piece-8-prompt-chunks) come first. Without spare slots, nothing is read ahead.
- The [limit on what prompts may replace](04-turns-and-prefixes.md#short-follow-ups-11) holds.
- If the read fails and nobody asks for that expert, nothing happens.

### What to keep (10), and guesses (9)

- A rule is told what was used, and names the next expert to drop among those nothing uses. Same input, same answer. Three are known: least recently used, most used in this phase, least stale. A store takes any (`Keep`).
- **Built:**

  | Rule | Drops |
  | ---- | ---- |
  | `Recent` | The least recently used |
  | `Faded` | The least used, as uses fade. There are two counts, a fast one and a slow one, and their weighted mean counts |
  | `Popular`, around either | As that one, but a group stays: the most used experts of all layers, chosen now and then, up to a number or bytes. A newcomer has to be clearly more popular to take a place. One of the group goes only if nothing else can. If that is set, the group's memory is [kept ready](19-metal-launches.md#memory-that-is-kept-ready) |

  A step of a layer is a request of it that isn't a guess. A store can't tell the parts of a prompt that takes several requests of a layer, so there uses fade faster.

- **Replayed** on one session of 698 tokens, three topics, decoding only, with room for 13 to 48% of the experts that were used. Settings were chosen before the third topic, which is what counts here.

  | Rule | Loads, next to least recently used |
  | ---- | ---- |
  | `Faded`, half after 3 and 24 steps, the slow count times ½ | **5 to 12% fewer**, but 1% more with room for 48% on a host that owns less than half |
  | `Popular` around `Faded`, up to half the room | As many as without the group, to a tenth of a percent |
  | `Popular` around `Recent`, three quarters of the room | 3 to 10% fewer, nothing with room for 48% |
  | Learned from how often experts came back, by age and count | 6 to 13% fewer, and worse at first. Not built |
  | Knowing the future | 48 to 60% fewer |

  A long memory, or a group of nearly all the room, can load more than least recently used. Nothing is a default yet: one session isn't enough, and loads aren't waits.
- Guesses start simple: the last token's experts, and the model's own router on an earlier state. Making a guess costs time too, and that is counted. A trained guesser is built only if replay says it would pay.
- How many guesses may be on the way goes down when they are wrong.

## Order

| | What | Needs |
| ---- | ---- | ---- |
| 1 | The base on the CPU, with a pretend disk that is slow, fails and reorders | CPU only |
| 2 | Replay with a clock that reacts | CPU only |
| 3 | The base on Metal: a slot refilled while the GPU already has a view of it; real disk times while memory is short | Free hosts |
| 4 | Set the pretend disk from those times. Compare rules and guesses | Recordings. Rules: built, and replayed on one recording, by loads alone |
| 5 | Reading ahead in prompts; the best rule | Free hosts |
| 6 | More disks, disk straight to GPU, order on disk | Free hosts |

## Tests

- *Same answers* with each idea on and off, few and many slots, one and several hosts.
- *Masks:* equal to a reference run with the same mask; hidden experts are never read.
- *Base:* generated orders of request, read, failure, cancel, drop and reuse. One slot; the same expert twice; a guess that is cancelled after it was needed; a retry while an old waiter still sees the failure; a thread that panics. Late bytes never land in another expert.
- *Rights:* ranges that overlap or don't fit are refused; nothing can read before it is given back.
- *Files:* a short read, an early end, a missing file, a copy on another disk; places that don't add up are refused when the list is made.
- *Replay:* invented cases with known answers; a faster rule makes later requests come earlier; hand-checked limits.
- *Rules:* same in replay and engine; never name a slot in use.
- *Prompts:* sparse picks, unequal owners, one slot, a failed guess that nobody needed.

## Not in this plan

Copies of experts on several hosts (step 11), and anything that changes which experts are used (step 13).
