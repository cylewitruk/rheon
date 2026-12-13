# Loading experts

Step 6 of the [roadmap](../roadmap.md). The model is larger than memory, so some experts are read from disk when they are needed. Meanwhile the GPU often waits.

First a solid base is built. Then six ideas are tried on it, one at a time. The base also *runs a mask* that the user gives: hidden experts are never picked, read or kept.

**Needs first:** the [plain engine](02-plain-engine.md), [two hosts](03-expert-parallel.md), and marks that show where time goes.

## What counts

For the first target, one expert is 14.2 MB. At 6 GB/s, that takes 2.4 ms in the ideal case. A token uses 8 experts in each of 42 layers.

The goal isn't faster reading. It is **less waiting**: how long a token was held up because a load wasn't done.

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

**Built so far.** `OnDemand::with_workers` has threads that read, and a request returns at once. A load's parts are read by several of them, if they go to different bytes. A reader can read straight into the slot (`Reader::read_into`, `BufferWriter::write_with`). `with_all_ready` keeps the memory of all slots ready for the GPU.

A *guess* (`Priority::Prefetch`) is read when nothing else is. One that is needed meanwhile waits behind what was needed before, no longer behind other guesses. It's left out if there is no room. The caller holds its lease until the layer has run. If it lets go before the read begins, nothing is read, and the room is free once no thread looks at it any more.

| Measured with the first target's checkpoint | |
| ---- | ---- |
| One expert of 14.2 MB, by one thread, by eight | 3.8 to 4.1 ms, 2.3 to 2.5 ms, on two hosts' disks |
| A prompt of 283 tokens on one host with 24 GiB of slots, whose memory isn't kept ready, and is | Over 418 s (in small chunks), and 32 s (in one). Without it, the system had compressed 25 GB of the slots |

**Guesses, measured** on two hosts with the first target's checkpoint (32 and 33 GiB of slots, 64 tokens after a prompt of 283, one run each, the same answer every time). A guess is the next layer's own router, on what this layer's router saw.

| Guessed, for the next layer and the one after | Per token | Reads on the routing rank per token |
| ---- | ---- | ---- |
| Nothing | 177 ms | 38 |
| 8 experts | 170 ms | 56 |
| 8, then 6 | 164 ms | 62 |
| 12 | 179 ms | 76 |

Of the experts that were guessed for the next layer, about 69% were right, among 8. But such a guess comes only about 1.5 ms before it's needed, and a read takes 2.5 ms. With 38 GiB on the routing rank, no guesses gave 163 to 167 ms, and 8 then 6 gave 152 to 153. The disks are busy for about 75 ms of a token, so better rules of what to keep may save more than better guesses.

For prompts, the whole share of the next layer is read while this one runs: a prompt of 283 tokens took 13.9 s instead of 17.3.

**Rows of a prompt count.** A request says how many rows of a step use each expert (`ExpertStore::request_for`), and the rules that count uses count rows as if they had come one after another, each with every expert's share. Before, a prompt chunk counted every expert that it used once, so what was loaded last stayed: the last layers, whole. The slow count then has many more uses in it than the fast one, so its weight matters more. Two hosts, 38 and 33 GiB, guesses as below, one run each:

| Half after, and the slow count's weight | 64 tokens after a prompt of 1,973 | 128 tokens after 283 |
| ---- | ---- | ---- |
| 32 and 1,024 steps, 1, chunks as one step | 190 ms | about 150 ms, for 64 tokens |
| 32 and 1,024, 1, rows | 177 to 179 | 150 |
| 32 and 256, 0.1, rows | 175 | 145 |
| 64 and 1,024, 0.05, rows | **171** | **144** |

**Pieces.** `OnDemand::with_pieces(bytes)` reads parts in pieces of at most that size; between them, a thread takes the most urgent
one, so a needed expert no longer waits behind a whole guessed tensor. The queue holds each load once, with where its next piece
starts. Whole parts stay the default: the best size depends on the disk. Measured on two hosts with GLM-5.3-Flash, the GPU picking,
128 tokens after a prompt of 283, the same text in every run, in turn and reversed:

| Pieces | ms a token | The routing rank's waits for its own experts, a token |
| ---- | ---- | ---- |
| Whole tensors | 127.2, 125.3 | 60.8, 60.2 ms |
| 2 MB | 121.3, 122.8 | 58.0, 59.5 |
| 1 MB | 113.4, 117.2, 116.7, 113.3 | 54.6 to 56.6 |
| **512 KB** | **113.8, 111.5** | **54.3, 55.0** |
| 256 KB | 136.5, 133.6 | 72.7, 72.4 |
| 1 MB on the serving rank only | 128.6, 120.0 | 70.2, 60.6 |

**Reading from disk** (`rheon-experts-ssd`). `Disks` finds each expert's tensors once, from the shards' headers alone
(`rheon_weights_safetensors::Places`), and checks them against the catalog; an expert with only some of them is refused. It reads
into slots, past the system's cache on macOS, in whatever pieces the store asks for, each as whole blocks on Apple silicon ([plan
32](32-aligned-reads.md)). It can read from copies on other disks, plain mirrors of the files or contiguous copies: each read goes to
the copy, of those holding the expert, with the fewest reads under way, the first on a tie. On the serving rank's host, the internal
disk alone read 8.4 GB/s, and with a copy on an external one 11.8 GB/s (7.2 and 4.6), with 12 threads. On two hosts, with pieces of
512 KB, the serving rank reading from one disk against two, in turn and reversed, the same text in every run: 115.5 and 116.0 ms a
token on one, 109.6 and 111.8 on two. The routing rank waited 49.6 to 49.8 ms a token for the serving rank's answers instead of 58.5
to 59.0; it read 84 GB from the internal disk and 50 from the external one.

**Open: the reader in whole runs.** Against the trial's own reader before it, on one disk, `Disks` was slower in all eight pairs of
runs over three sessions, by 0.7 to 6.7 ms a token (about 2 in the middle), with both hosts freshly restarted and the serving
rank's file cache flushed before each run. Alone, the two read at the same speed: 12 threads in pieces of 512 KB, 6.2 to 6.3 GB/s
and about 900 us a read each. The runs did the same work: the same experts owned, requests answered and experts read. No cause is
known. Runs later that day were also 4 to 6 ms slower than earlier ones with either reader.

Not built: room that guesses may not take.

### Choosing a disk

**Open.** In `Disks` at `8b0462a`, both part and whole-record reads call `least_busy` before `Busy::of`.
Several workers can see the same minimum. One piece counts once even when it takes several file reads.

1. Keep today's first-on-ties count as the control. First make choosing and reserving one operation among
   eligible sources. Then compare outstanding bytes and predicted finish time from measured service by size
   and queue depth. Vary tie breaking separately. Release each reservation on success, error or cancellation.
2. Synchronize competing workers on a fake disk. Reverse the source order, vary rates and latency, give one
   source only some experts and mix contiguous and scattered pieces. Check assigned work and final counts.
3. Replay the same loads on asymmetric disks, then alternate live runs. Sweep pieces below and above the
   presets' 512 KiB, with guesses off and on. Report bytes requested and read per source, queue depth,
   demand p50/p95/p99 wait, wasted guesses, throughput and time per kept token. Check slot bytes and qualified
   outputs. Keep the simpler rule if gains disappear in whole runs. [Read failures](43-mirror-failover.md)
   have their own tests.

If plan 41's KV backing shares a device with experts, include both clients in the device's outstanding
work. Preserve its queue priority for demand and writes needed to free slots. Test contention separately.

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

**Its clock has to react** ([plan 44](44-decode-cost.md) builds it). If a rule saves a millisecond, the next layer asks a millisecond earlier. So times are worked out again from what depends on what, not taken from the recording. The pretend disk gets its speed, and how that changes with many reads at once, from measurements of the real one.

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
- The current layer's [waves](../design/backends.md) come first. Without spare slots, nothing is read ahead.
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

  A step of a layer is a request of it that isn't a guess. A store can't tell the parts of a prompt that takes several requests of a layer, so there uses fade faster. It is told the rows of each.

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

### Choosing victims in a full pool

**Open.** At `8b0462a`, `Shared::reserve` locks the pool for `place`. For each distinct miss,
`Pool::next_free` walks the slots, collecting eligible positions and keys. On a full pool `Faded` then
scans the keys again. With M misses and S slots that can take O(M × S) work under the lock.

- Establish the baseline first. In a release build use CPU `OnDemand` with `Faded`, all slots kept ready,
  16-byte records and 43 layers. Time hits and single misses separately over 256, 1,024, 2,696, 3,268 and
  6,536 full slots, five runs of 1,000 calls each. Then vary misses per call and contention. Record revision,
  allocations, slots examined, lock wait and hold time. Time `update_ready` separately when readiness varies.
- Compare selecting several victims in one pass with maintaining an index. Charge for index updates and
  memory. A layer's clock advances even for experts it didn't use. Check both fading rates and rank changes
  among untouched entries. Keep the sequential path for arbitrary stateful `Keep` rules. Recheck
  `Slot::is_busy` before assignment. Leases and queued device uses can end outside the pool lock.
- Compare victim order at fixed events, including ties by slot, hits pinned before eviction, loading and
  leased slots, free and failed slots, duplicates, demand promotion, abandoned guesses, partial prefetch
  and `Pinned`. Check the counts after each request. Use the [real store replay](32-aligned-reads.md#the-replay)
  and paired live decodes with identical routes. Report exposed waits, misses, output equality and token
  latency. Only time on the critical path can be saved.

Coordinate shared replacement primitives with [plan 35](35-backward.md). Keep fading by expert layer
and demand counts in the expert policy.

### Guesses on one host, for any router

Today only the rank that routes on two hosts, and its serving rank, guess experts. One host that streams its experts misses the most
reads, but guesses nothing. Its guesser can also rank only by GLM-5's rule. This adds both: guesses on one host, and a guesser
that ranks experts by each model's own rule.

- **The model's own rule.** The guesser's router of a layer (`Gate<S, P>`, in `rheon-predict`) holds that layer's matrix on the
  host, its number of experts and the type of its logits. It rounds each logit to that type, then ranks a row's experts by the same
  `Score` (given that type) and `Pick` as the model's route on the CPU (`rheon-layers-moe`), with every expert eligible. GLM-5:
  `Sigmoid`, then `Best` with its correction bias. Qwen4: `Softmax`, then `Best` with no bias, its matrix rounded as its route's
  is. A route by token (`Table`) isn't guessed: the guesser knows no token. The arch crate gives each layer's matrix and weights on
  the host (`routers`); the ready-made engine names `S` and `P` as its route does. Its sums may be added in another order than the
  device's, so a guess can part from the route where two scores are close. That costs only a load.
- **Layers it can't guess are skipped, not an end.** A layer without a `Gate` (dense, or routed by token) is passed over, and the
  layers after it are still guessed, each at its own distance.
- **One host is one rank.** One host runs the same pass as the rank that routes (`ExpertParallel`), with a placement that gives it
  every expert and no links. Without a guesser it changes no plan, and every layer stays one block. With one, each layer is split
  into its picks, this rank's experts and their sum, so that the guesser hears what each layer asked for and saw, as on two hosts.
  Splitting lands every layer's route. So a host whose experts stay (Qwen4's `load.stay`) has no guesser, and keeps the landings
  it would have without one. One host and two then have the same engine type, the same settings section
  (`guesses`) and the same reports (`guessed`, `accuracy`, and the store's marks of what each layer had loaded).
- **Settings.** The settings' types move to where both engines read them. GLM-5's one host reads `guesses` as the routing rank
  does; the two hosts' tuning doesn't change. Guessing stays on by default on one host only if it measures faster there; else one
  host gets its own default, off. Qwen4 gets the same section, off in its tuning until measured.
- **The same tokens.** Guesses change only what is loaded and when. Tests: a `Gate` ranks as its `Score` and `Pick` do on the same
  logits, ties made by rounding to the logits' type included. On a made-up model of each family, each layer's `Gate` on that
  layer's own rows picks what the model's route picks, where the scores are clear. An engine of one rank that guesses gives the
  plain engine's tokens, in prompts, decoding and checks of guessed tokens, and guesses something; without a guesser it plans the
  same landings as the plain engine. A layer without a router between two others: those after it are still guessed; and a count of
  none for a layer keeps what a farther guess holds for it.
- **Measured** on one host, in turn, with the same store, prompt, warm-up and guessed tokens, the same tokens in every run: the
  plain engine; split with the guesser's hooks, guessing nothing, for what splitting alone costs; and guessing. A guesser whose counts
  are all zero, that measures nothing and whose prompts never reach `many` copies no rows and asks for nothing: the layers are split,
  and only told what they asked for and their rows read. For each: ms a token and bytes read; for the
  split ones, also of each layer's experts how many were loaded already when asked for. GLM-5 streaming every expert (about 312 ms a token
  without guesses, earlier), and Qwen4's `bf16` experts streamed (about 26 tokens a second). For Qwen4, also how often a later
  layer's router, on an earlier layer's rows, names its experts. The disk may be busy already, so guesses could compete with what
  is needed; the store lets what is needed go first.
- **Not in this step:** guesses on two hosts for Qwen4. It follows from this one: its routing rank and serving rank take a guesser
  as GLM-5's do.

**Built** as designed. `Gate<S, P>` in `rheon-predict`; `routers` in `rheon-arch-qwen4` (the host's half of `rheon-arch-qwen35`'s
`router`, `router_values`); `GuessSettings`, `guesser` and the one-rank placement where both ready-made engines read them; both
`alone`s are one rank of `routing`, and report `guessed`, `accuracy`, `marks` and bytes read. A prompt reads ahead the nearest later
layer with a router; a router by token guesses nothing, a prompt's included; a guess that names nothing of this rank's keeps what is
held. Tests as above, on the CPU, also a guesser of nothing that only splits, and Qwen4's one rank with its layer that guesses.

#### Measured: guesses on one host

The same tokens in every run, each model's arms in the order plain, split with hooks, guessing, guessing, split, plain.

GLM-5 on a 48 GB Apple silicon host alone, every expert from its disks (room for 30 GiB of them), its own guesser of tokens off,
the reference's settings and prompt of 283 tokens, 128 tokens, the file cache dropped before each run:

| Arm | ms a token after 8 | Prompt, s | Experts loaded when asked | Read, GB |
| ---- | ---- | ---- | ---- | ---- |
| Plain | 320.9, 314.6 | 23.2, 23.6 | | 368 |
| Split, guessing nothing | 311.6, 310.7 | 22.9, 23.4 | 63.5% | 368 |
| Guessing (`ahead` 8, 6, 4, 2) | 273.5, 294.6 | 19.5, 21.4 | 69.0%, 7.1 thousand late | 413 to 415 |

Two more guessing runs, in a sequence whose other arms didn't start: 271.0 and 273.4 ms. Guessing saves 6 to 15% of a token against plain (10.6% in the mean) and
about 2 to 4 s of the prompt, for 12% more reads; splitting alone costs nothing measured. One host keeps guessing on by default.

Qwen4 on a 64 GB Apple silicon host alone, `bf16` experts streamed (room for 38 GiB), the short prompt warmed, 512 tokens:

| Arm | ms a token after 8 | Experts loaded when asked | Read, GB |
| ---- | ---- | ---- | ---- |
| Plain | 41.6, 42.6 | | 51.6 |
| Split, guessing nothing | 41.7, 41.9 | 96.7% | 51.6 |
| Guessing (`ahead` 8, 6, 4, 2) | 41.5, 41.4 | 97.4% | 110 |

Its store already holds 97% of what is asked for, so guesses double the reads (2.1 times) for little gain (41.4 against 42.1 ms in the mean): its tuning keeps them off. Its
router names a row's experts 1 to 4 layers ahead 56.9, 47.7, 46.5 and 46.3% of the time (GLM-5's, 70.6% one layer ahead); layer 1
is the hardest, at 18%.

### Measured: where loading still waits, with both guessers

The first target on two hosts, the reference's settings, 128 tokens. For each layer of decoded rows, both hosts count the experts
asked for, those already loaded, and those guessed but not loaded yet (`Marks::layers`), sampled just after the request. The counts
vary by 1 to 2% from run to run. Times come from runs that alternate with the reference's, and the text is the same in all of
them.

- **The routing rank misses 13% of what it asks for, the serving rank 12%.** Most layers miss 8 to 14%. The first layer with
  experts misses 22 to 27%, and the extra layer 34 to 35%: nothing guesses ahead of either.
- **Early layers barely repeat their picks.** Of the experts a decoded token picks, the next token picks again:

  | Layer | Picked again by the next token |
  | ---- | ---- |
  | 3 | 6% |
  | 4 to 6 | 5 to 6% |
  | 10 | 13% |
  | 20 on | About 25 to 33% |

  The same token, read again later, picks the same experts no more often than chance at any of these layers. Early layers aren't
  routed by the token alone.
- **Most misses had no guess held when sampled:** 76% of the routing rank's and 87% of the serving rank's. A check has two rows,
  each picking 8 experts. Guesses of 8 for the next layer, shared by the rows in turns, cover each row's best 4 when the rows'
  rankings don't overlap.
- **What helped: each row gets the counts (`rows = "each"`), over four layers (`ahead = [8, 6, 4, 2]`).** Now the default.

  | Guesses | ms a token | Routing rank's misses (late) | Serving rank's misses |
  | ---- | ---- | ---- | ---- |
  | In turns, [8, 6] (the reference) | 109.4, 109.5 (111.1 to 111.8 earlier) | 3,024 to 3,036 (24%) | 2,344 to 2,352 |
  | Each row, [8, 6] | 108.2, 109.5 | 3,206 (51%) | 2,112 |
  | Each row, [8, 6, 4] | 106.4 to 108.8, four runs | 2,955 to 2,964 (47%) | 2,023 to 2,026 |
  | **Each row, [8, 6, 4, 2]** | **106.1 to 108.1, three runs** | 2,822 to 2,862 (45%) | 2,004 to 2,021 |
  | Each row, [8] / [8, 8] / [10, 6] | 111.6 / 108.7 / 111.5 | | |

  Twice as many experts are guessed, and a third more are read. The misses with no guess held fall by a third. Nearly half of what
  is left was guessed but not loaded yet when asked for.
  After a prompt of 1,973 tokens, the same: 118.0 and 119.8 against 114.9 and 116.4 ms a token, and the prompt takes 38.0 to 40.0 s
  either way. Steps of 3 to 127 rows, such as short follow-ups, now guess up to 8 experts a row; their cost isn't measured yet.
- **What didn't help:**

  | Tried | Misses | Time |
  | ---- | ---- | ---- |
  | The extra layer's experts guessed with its router from layers 43 and 44 | Its misses 35 → 32% | Neutral. Removed |
  | The cache counting layers 3 and 45 twice | Layer 3's halved; all misses the same | Neutral. Removed |
  | 15% or 30% of the routing rank's experts run by the serving rank, from its second disk (`placement.helper_share`) | The routing rank's 2,930 → 1,373; the serving rank's 2,033 → 3,791 and 5,697 | 109.5 and 129.2 ms. Kept as a setting, at 0 |
  | The next step's first layers guessed from the last layer's rows | None | Not measured: the guesses were let go of at once. Removed |
  | Guesses read soonest needed first, not oldest first (`store.soonest`) | The routing rank's 2,845 to 2,887 → 3,043 to 3,092: far guesses wait too long | 106.5 to 108.3 → 106.1 to 107.7 ms. Kept as a setting, off |
  | 8, 16 or 24 threads that read, or pieces of 1 MB, with the new guesses (12 and 512 KB are the default) | 24 threads: the routing rank's 2,814 to 2,870 → 2,655 | 113.0, 109.4, 117.5, 109.1 against 106.4 to 107.8 ms |
  | At most 10 or 12 of 16 threads reading guesses, the others free for what is needed (`store.guess_readers`) | About the same | 105.4 to 107.7 against 104.8 to 107.6 ms for 12 threads without the cap, three runs each. Kept as a setting, off |

  The store is full: misses move between layers, but their number stays the same, and a miss costs about the same in any layer.

#### Measured: what each piece is worth

The first target on two hosts, after the prompt of 283 tokens, with today's defaults; one piece off at a time, two rounds in a
rotated order. The text is the same in every run, with the model's own guesses off too.

| Off | ms a token | More than all on |
| ---- | ---- | ---- |
| Nothing | 107.1, 104.4 | |
| Guesses with the next layers' routers | 127.2, 127.2 | +21 |
| Each row's own guesses (rows in turns, the same counts) | 109.3, 109.7 | +4 |
| The model's own guesses of the next token | 118.2, 118.0 | +12 |
| Reads in pieces | 110.3, 112.3 | +6 |
| The serving rank's second disk | 114.5, 113.4 | +8 |
| A GPU that is kept awake | 151.8, 150.6 | +45 |
| All of these | 177.0, 183.2 | +74 |

Without a GPU kept awake, fewer experts miss (8.6 to 8.7% of the routing rank's against 11.8 to 12.2%): a slower GPU leaves the
disks more time.

After a prompt of 3,467 tokens, all on against all off: 120.4 against 206.3 ms a token, and the prompt 61.8 against 86.4 s (one run
each). After another prompt of 284 tokens, whose reply ends after 39 tokens: 99.8 and 111.4 against 192.2 and 196.0 ms a token. After
the prompt of 283 tokens, with less room for experts, all on: 107.1 ms a token with 40 and 33 GiB on the routing rank and the serving rank, 129.1 with 32 and 26,
159.1 with 24 and 20.

#### Measured: how often a later layer's router names its experts

With `guesses.measure`, the routing rank scores, for each layer of decoded steps (one or two rows), each row's 8 best experts by that
layer's router, applied to the rows of a layer 1 to 4 layers earlier, against the 8 that the same row of that layer then picks. Of
all 288 experts, whoever runs them; the extra layer has no router here and isn't scored. One run each, on two hosts; the measuring
itself slows guesses, so these runs' times don't count.

| Layers ahead | After 283 tokens | After 1,973 tokens |
| ---- | ---- | ---- |
| 1 | 70.6% | 67.2% |
| 2 | 61.2% | 57.3% |
| 3 | 55.3% | 51.0% |
| 4 | 50.6% | 46.0% |

- Over the step, without repeats, each figure is 1 to 3 points higher.
- Layers 37 to 41 are the easiest: about 80% one layer ahead. Layer 25 is the hardest, 43 to 45% even one layer ahead, and guesses
  that reach across it fall off: layers 26 to 28 at 2 to 4 layers ahead score 23 to 63%. Why isn't known yet.
- The first layers with experts score 52 to 59% one layer ahead: their picks are as hard to guess from the layers before as from the
  token before ([above](#measured-where-loading-still-waits-with-both-guessers)).

#### Measured: 24 prompts, all on against all off, with power

24 prompts of other kinds: 16 short questions (maths, a proof, Python, SQL, Rust, a bug,
history, science, biology, advice, a story, an email, a translation, a plan, a comparison, a puzzle) and 8 that paste a file of about
2,000 tokens. Up to 128 tokens each, all on (today's defaults) and all off (no guesses with routers, no guesses of the model's own,
whole tensors, no GPU kept awake, no second disk), each once, the order alternating. Power is both hosts' CPU and GPU while decoding,
by `powermetrics`. The text is the same with all on and all off for every prompt; the model's own guesses were right 52 to 62 times
in 64 to 74.

| Prompts | All on, ms a token | All off | Faster | All on, J a token | All off |
| ---- | ---- | ---- | ---- | ---- | ---- |
| 16 short | 96.3 ± 3.1 | 209.2 ± 6.0 | 2.18 ± 0.05× | 2.54 ± 0.08 | 2.21 ± 0.10 |
| 8 long | 120.3 ± 10.5 | 239.5 ± 14.4 | 2.00 ± 0.13× | 3.04 ± 0.23 | 2.71 ± 0.62 |
| All 24 | 104.3 ± 6.1 | 219.3 ± 8.4 | 2.12 ± 0.06× | 2.71 ± 0.13 | 2.37 ± 0.23 |

(± is about a 95% interval across the prompts.) Each prompt is 1.95 to 2.28 times faster, but one (1.58). Faster costs power: about
14% more CPU, GPU and ANE energy a token, as `powermetrics` estimates it. Everything was switched together, so which piece costs it
isn't known. The last prompts' runs shared the hosts with builds at low priority, so their times may be a little high.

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
