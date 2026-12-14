# Guessing ahead, one conversation

Step 7 of the [roadmap](../roadmap.md), and step 12 in [what comes after](#after-one-conversation). The engine guesses a few next tokens, checks them all in one step, and keeps the ones that are right. The text stays the same. It only gets there in fewer steps.

Whether that is faster isn't known, because each checked token may need other experts. So the first version is as simple as possible, and is measured before anything clever is added.

**Needs first:** the [plain engine](02-plain-engine.md). It can be tried beside [loading](06-loading-experts.md).

## One round

The engine holds `t`: picked, but not read yet. A guesser offers `d1 d2 d3`. (Checking a given draft is part of the [plain engine's](02-plain-engine.md) driver. It is told here in full.)

| | What | Example |
| ---- | ---- | ---- |
| 1 | Read `t d1 d2 d3` in one step | |
| 2 | Pick after each row, until a guess is wrong | after `t`: `d1` ✓, after `d1`: `d2` ✓, after `d2`: `x` ✗ |
| 3 | Keep the rows up to there | `t d1 d2` are read |
| 4 | Return the new picks, and hold the last | returns `d1 d2 x`, holds `x` |

| Case | Rows kept | Returned | Held |
| ---- | ---- | ---- | ---- |
| No guess right | `t` | `x` | `x` |
| All 3 right | `t d1 d2 d3` | `d1 d2 d3` and one more pick | that one |
| `d2` is the right pick *and* an end token | `t d1` | `d1 d2` | `d2`, not read |

- Picks and scores after the stop don't count, not even broken ones.
- The end token is held unread, as without guessing. So a tool's output that follows is read in the same way.
- A new call, `decode_many(limit)`, returns what a round found, and keeps exactly that much. `decode()` stays.
  - After a prompt, the engine holds scores: the call returns the first pick, without a round.
  - With a held token, at most `limit - 1` guesses are offered, and no more than the tested width allows.
  - A limit of zero returns nothing and does nothing.
- A step of `k` guesses has `k + 1` rows. (`StepShape::Verify { draft }` counts the guesses, `k`. The driver stages one token more: the held one.)

### The text should stay the same

A checked row should give the bits of a row decoded alone. Tests compare scores, states and caches with decoding one by one, also after
a rejection, and report how far each width differs. Every width can be used; there is no fixed limit on widths (25).

## Undoing wrong guesses

Attention caches just [don't publish](../design/backends.md) the wrong rows. Recurrent layers are harder: their state has already gone through them.

| | How | Cost |
| ---- | ---- | ---- |
| **First version** | Go back to the state before the round, and read the kept tokens again through the whole model (as today) | A whole step more |
| **Later: repair** | Run only the recurrent layers again, over the kept rows | A few launches per recurrent layer. No attention, experts or disk |
| **Built instead** | [Keep every row's state](#choices) | One state a row, written once |

Repair needs, for each recurrent layer: its state and window from before the round, and the projected inputs of each row. They are kept until the round is decided.

The sequence owns the round until it is over. The step, then the repair (or full reading), and only then are caches, states, the read count and the held token published, all together. If anything fails, even the last repaired layer, the conversation is as it was before the round.

## Guessers

All have one interface: they hear what was kept, and offer up to `k` tokens. A wrong offer costs time and never changes the text.

### Copying (3)

Find the last time the latest `n` tokens occurred in this conversation, and offer what followed. `n` is fixed at first, so a lookup is one search in a table. The table grows with the conversation, and follows it back and into forks.

It costs only a little CPU, and suits code: names, signatures and whole blocks come again.

### The model's own (2)

The model has an extra layer, which was trained to guess one token further. Each guess costs an attention and an expert call, with loads.

| Its cache | Rule |
| ---- | ---- |
| **Lasting entries** | The model's *final row* of a kept token, with the token that really came next |
| **Passing entries** | Second and later guesses build on the extra layer's *own* last output. They are thrown away after the round, even if the guess was right |
| **The last row** | Its next token isn't known yet. It is kept until it is, also between chunks of a prompt, in saved points and in forks |

In prompts, the layer needs the final rows of *all* tokens. The model's head still scores only the last.

## The model's own guesser, as it will be built

GLM-5.3-Flash has one extra layer for guessing (layer 45 in the checkpoint). For a row `p` and the token that follows it:

| | What | Weights |
| ---- | ---- | ---- |
| 1 | The row as the head reads it: after the last residual step, the streams' mean in `f32`, rounded to the activations' type, then the final norm | The model's |
| 2 | Norm the next token's embedding, and norm that row | `enorm`, `hnorm` |
| 3 | The embedding's first, the row's second, side by side; then one quantized product down to one row | `eh_proj` |
| 4 | A plain layer, no hyper-connections. Attention reads the row normed by `input_layernorm` (also when only its cache is filled), and is added to the row as it was. The experts read that sum normed by `post_attention_layernorm`, and are added to the sum. Latent attention with its own cache and index; 288 experts (top 8) and a shared one | Layer 45's |
| 5 | Norm, then the model's own head. A chain's next guess reads this layer's raw output in place of the row of step 1 | `shared_head.norm`, the head |

The best of those scores is the guess for the token after next. Another engine measured on these hosts that such guesses were right 82% of the time (230 of 282).

### Choices

- **Undo without work.** A checking step asks, when it is staged, for delta attention's state and window after *every* row. The recurrence writes them as it goes. Keeping `n` rows keeps the state after row `n`, and only that. No reading again and no repair. With one guess that is one more state: 136 MiB of `f32` over 34 layers, and 4.8 MiB of windows. Other steps keep today's cost. The kept state stays in the step's buffers, with the others, until a later step replaces it, also in checkpoints and forks: about 282 MiB after a check of two rows. Memory budgets count it. For longer chains, it is measured against repairing on a wrong guess.
- **Filling the extra layer's cache is cheap.** Its cache holds what attention's *inputs* give: latent, index key and gate. So a row that is only remembered needs those products, not attention's output, the experts or the head. A guess is computed for one row only: the last that is kept.
- **Pairs are of real tokens.** The cache's entry for row `p` uses the token that really followed it: in prompts, tool output and given text, the next one; after a check, each kept guess, and for the last kept row the model's own correction. The last row waits for its token, also across chunks, checkpoints and forks. Its cache, its unfinished block of the index, the waiting row and the held token are published together.
- **The host decides first; then the GPU.** At first the host reads the picks mid-step and decides what is kept ([below](#how-a-step-runs-it)). Then the GPU compares the picks with the guesses and goes on without the host. Work that stays on the GPU keeps its clock up: a pause lowers it, and the work after the pause is slower ([measured](../benchmarks/backends/model-layers.md#the-gpus-clock)). The host's version is what the GPU's is measured against. (Greedy, with the serial picker's ties and NaN. Sampling comes later. Then it is decided whether the promise is the same odds, or the same text for the same seed.)
- **One guess first, then more.** The layer was trained to guess one token ahead. Longer chains run it on its own output, which is right less often. How far to guess is chosen by the [rule below](#how-far-to-guess), with no fixed limit.
- **The same text.** A checked row should have the bits of a row decoded alone, in every product, the head too. Tests feed given guesses through the real driver, and compare every score, the kept states, and the next step with decoding one by one, and report any difference. A broken score after the stop doesn't fail what was kept.
- **Experts.** A checking step reads what its rows need together: 1.7 times one row's experts, and 1.9 times its reads. The guesses for the next layers cover all rows, within a limit of bytes. The extra layer is a layer of the catalog and of who owns what, beside the model's 45; its 288 experts are 4.1 GB. What it pushes out of memory is measured on both hosts.
- **With the shorter rule of what to keep** ([plan 6](06-loading-experts.md)): tried together, since both change what is read.

### How a step runs it

The extra layer's cache has an entry for each position `p`: the pair of row `p` and the token at `p + 1`. A row whose next token isn't known yet *waits*. So that cache is one row behind the main ones while a row waits. A step at position `P` that keeps `k` rows adds these pairs:

| Pair | Its token | Comes from |
| ---- | ---- | ---- |
| The row before the step, if it waits | The step's first token | The state |
| Row `P + i`, for `i < k - 1` | The token of row `P + i + 1` | The step: a kept row's own token |
| Row `P + k - 1`, the last kept | The next token | The host, in a check or a decode. In a prompt chunk, none: the row waits |

That is `w + k - e` pairs, where `w` is 1 if a row waited before, and `e` is 1 if the last row waits after.

- **The host takes part after the head, in checks and decodes.** A cut after the head lands the scores. The host decides how many rows are kept and the next token, and binds the pairs' tokens. A prompt chunk knows its tokens, so it has no cut.
- **The count is decided once.** The step records how many pairs it adds. Finishing with a different count is refused. Zero discards everything: the cache, the waiting row and the held token stay as they were.
- **Room is reserved at staging.** A check reserves pairs for all its rows, `w + rows`. It fills all of them: those after the kept ones with any token. Each pair attends only to earlier ones, so the extra pairs change nothing before them, and they aren't published. (The main caches do the same with rejected rows.)
- **One row goes on.** All pairs fill the cache. Only the last kept pair goes on through the experts, the norm and the head. At first attention runs for every pair, and the row is picked after it. Later attention asks a question only for that row; that is measured against the first way.
- **The first guess after a prompt.** The prompt's last row waits. The first decode pairs it with the first pick, and guesses from its own row.
- **End tokens and forks.** An end token's pair is filled like any other; the guess after it isn't used. A fork copies the waiting row, and each branch pairs it with its own next token.
- **States.** With guessing on, the sequence has two more states, and every step writes both: the extra layer's cache, and the waiting row with the step's count of pairs. Without guessing, it has neither.
- **What's published.** The main caches keep `k` rows; the extra layer's cache keeps its pairs; the waiting row is replaced. All together, or nothing. A failure in the extra layer, after the head has run, publishes nothing either.

### The decision on the GPU

Two steps, each measured against the host's version on the same recorded guesses.

**1. The GPU picks.** A block after the head writes each row's best token: the highest score, the lowest id of a tie, and a mark if a row has a NaN, as the host's picker does. The host reads `k + 1` ids at the cut instead of `k + 1` rows of 154,880 scores, and decides as now. A step that is asked for scores, such as one that is checked against a given answer, keeps them.

**2. The GPU decides.** Then the cut goes. Lowering can't depend on what the GPU decides, so every size is fixed at staging:

- A block compares the picks with the step's guesses, and writes one record per sequence: how many rows are kept, the token after them, and whether it stopped (a mismatch, an end token, the limit). It also writes the tokens after the pairs' rows, padded to the room with valid tokens. All on the device.
- How many pairs there are comes from that record (`waited + kept - waits`), never from the size of a buffer: the room is always full, so a buffer's size would say every guess was right.
- The extra layer runs over the whole room, as it does now. The pair that goes on is chosen by an index on the device: a copy of rows by indices that the GPU wrote, not by the host.
- The tokens that the GPU wrote are embedded on the device. Metal's embedding today checks its tokens on the host, which waits for everything before it: so it needs a path for tokens that the GPU wrote, checked on the device.
- The host learns what was kept when the step has finished: the record, read with the guess. It settles the step's decision from it before the step is finished, then publishes, as now. Prompt chunks keep their own path.
- A NaN, or a tie, counts only in rows that the decision reads, as with the host's picker: up to the first mismatch, end token or limit.

On two hosts, the extra layer's router still goes to the host, as every layer's does, to send the other host its picks. So step 2 removes the trip after the head, not every trip. On one host with its experts in memory, the step can run without the host from start to end.

#### Step 1, as built

`Block::Best` follows a head when a plan is made with `PlanCtx::picking`: each row's best token, by `best_token` (the highest score, the lowest id of a tie, `NOT_A_NUMBER` for a row with a NaN). The trial reads `k + 1` ids at the cut. Before it, the host's decision took about 0.4 ms a round: reading 1.2 MB of scores and finding the best. With it, that is gone; on two hosts, 126.6 ms a token against 127.1 without it, within the noise of a run ([measured](03-expert-parallel.md#measured-the-lean-exchange-on-two-hosts)).

#### Step 2, as built

Only for checks (`Verify`) of one sequence; the first decode after a prompt keeps today's cut.

| Part | What it does |
| ---- | ---- |
| The decision (built into the guessing layer's input) | After the main head's `Best`. Compares pick `i` with the step's token `i + 1`, stops at the first mismatch, and takes the token after the last kept row. End tokens and the step's limit are the host's: it offers no guess that would pass them. A NaN in a row it reads stops it with a failure; one after the stop is ignored. Its own CPU reference decides; `successors` only packs what was decided. Writes a record (rows kept, the next token, how it stopped) and the tokens after the pairs' rows, the room full. Even when it fails, it writes valid tokens and a safe index. |
| The guessing layer's input | Takes its tokens from `Decide`, an output of the plan, no longer an input that the host binds. Lowering knows the room and whether a row waited; only the device knows what is kept. All pairs are computed; the pair that goes on, at `waited + kept - 1`, is copied by an index that `Decide` wrote, checked against the room before both of its reads. |
| Embedding tokens that the GPU wrote | Each token is checked on the device before its weights are read, by dense and quantized embeddings: one out of range reads a valid row and sets the launch's flag, which fails the batch. A flag reports after the work; it can't make an unsafe read safe, so the check comes first. On Metal the embedding's own kernel checks, with a function constant: no launch or buffer of its own. |
| Settling | The record is kept with the pending step and is what counts: once every segment has succeeded, it is read and checked (its step, how it stopped, its count) before anything publishes. A finish that keeps any rows must keep the record's count; keeping none still discards the step. The record sets `Decided { pairs: waited + kept, waits: false }`. A wrong guess fills the rest of the room, but publishes none of it. |
| The host | Reads the record with the guess once the step has finished, and finishes with its count. No cut after the head. |

Tests, on the CPU, then the same on Metal: a right and a wrong guess, with and without a row that waited; a rejection across a block of pooled keys; an end token and the limit; a NaN that is read and one that isn't; a finish with another count, and with none; a failure late in the guessing layer, then a retry. On Metal, also a device token out of range. Each compared with the host's decision on the same recorded guesses, and the next decode after publishing.

Built as described, with one change: the guessing layer's input decides (`DraftInput { decided }`), as it holds the waiting row's
view; there is no separate block. A pending step keeps a second record, which the decision writes alongside the first, and its backend's reader, and `SequenceState::settle`
reads it in `finish` once the work has succeeded. End tokens have no rule on the device: the host offers no guess that is an end token, nor any after one, so an end token is held and unread.
Tested on the CPU and on Metal against the host's decision on the same picks, to the byte of the next step.

**Measured on two hosts**, the trial with `--gpu-decides`, against the GPU picking and the host deciding at the cut, each twice in
turn, all with the same text: 133.4 and 136.9 ms a token, against 127.1 and 126.4. The host's cut at the head is gone, but the
routing rank's waits for its own experts grow by 6 to 10 ms a token, in bursts, with the same experts read; the serving rank's
answers don't. The reads themselves took longer, and the M4 Max (64 GB) swapped more in one run: the cause may be the disk and
memory, not the decision. Without timing every stage: 148.0 and 123.9 against 127.1 and 126.3. The second is the fastest yet, and
the first waited 83 ms a token for its own experts. So the GPU picking is steady, at 126 to 127, and the GPU deciding isn't, at 124
to 148: the same experts were read, but reading them took longer in the slow run: 1,015 against 761 ms a token, added up over the
12 threads that read at once (so about 85 against 63 ms each).

**When the routing rank asks.** The trial then noted when the routing rank asks for its own experts, against when it knew them and when they were
loaded. Four more runs without timing each stage, in both orders, with the same text: the GPU picking 126.1 and 125.7 ms a token, the GPU
deciding 128.7 and 127.0. In both, the routing rank asks 0.6 ms a token after it knows its experts, and waits 60 to 62 ms a token after it
asks. So the request isn't later without the cut: the difference comes after it, in reserving, queueing, reading, or seeing that
the load is done. It stays an option, off by default.

### Slow parts of the first version

The first version is built to be right. Each of these parts costs time, and has a faster way. Costs are for GLM-5.3-Flash (rows of 4,096, a vocabulary of 154,880) on an Apple M4 Max (64 GB), largest first. Each is measured, then fixed in that order.

| Part | Costs | Faster way |
| ---- | ---- | ---- |
| The extra layer's attention runs for every pair. Only one needs it: the pair that goes on | In a prompt: queries, the index's scores and attention for every row, and 433 MiB of scratch at 3,467 rows. A layer like it took 0.6 s for 1,973 rows | In a prompt, attention only fills the cache. In a check, it answers only the pair that goes on |
| The extra layer's experts, for its one row | Each miss is 14 MB: 8 misses take 15 to 19 ms of disk | Measured warm and cold, on each host. Skipped when the guess can't be used: after an end token, or at the limit |
| Each pair's embedding and row are put side by side with two copies | 6,934 copies for 3,467 rows | One kernel that normalizes both and writes them side by side |
| The host waits for the scores after the head, then decides | One trip a step, while the GPU waits and its clock drops | The GPU compares the picks with the guesses, and goes on. Planned, whatever the first measurement shows |
| The second head | 357 MB of weights a guess: about 1 ms | Skipped when the guess can't be used |
| The pair that goes on is copied out before its residual | Two copies a step | The residual reads that row where it is: fixed, below |

Fixed already, on the GPU's decision: the pair that goes on is added where it is (`DecideTokens::add_row_at`), one launch instead of two
copies and the residual's add; the decision writes both records itself, without a copy after; the embedding checks the tokens that the
GPU wrote in its own kernel. Each was a launch a check, and the first two also buffers.

Fixed before: the head scored every row of a prompt, though only the last is read: 1.4 s and 1.07 GB of scores for 3,467 rows. A plan can now ask for the last row of each sequence only (`Scored::Last`); the extra layer still gets every row. Also, the embedding, which checks its tokens on the host, waited there for the copies before it (it now comes first); and buffers that are written whole were cleared first.

### Measured: the first version

On both hosts (the routing rank with 40 GiB of experts, the serving rank with 33), greedy, 128 tokens after the prompt, the same text with guessing as without. The routing rank was short of memory: 11% free, and its swap grew by 1.4 GB, so all of these are slower than they could be.

| Prompt | Without guessing | With guessing | Guesses right |
| ---- | ---- | ---- | ---- |
| 283 tokens | 144.8 ms a token | 136.0 and 136.6 (6% faster) | 54 of 73 (74%) |
| 3,467 tokens | 168.9 | 172.1 (2% slower) | 54 of 72 (75%) |

A round costs 1.65 times a step of one token after the short prompt, and 1.81 after the long one, and returns 1.76 tokens. What a round spends isn't separated yet: the second row's experts, the extra layer and the host's trip. The run with guessing didn't count reads and waits per token. After the long prompt, 6 ms a round would have been enough to win: four slow rounds (466 to 584 ms) cost more than twice the whole loss, and rounds got faster as the run went on (381 ms on average early on, 272 later).

The long prompt took 73 s, against 38 to 46 s before, because it ran as seven chunks: each read the experts again, 286 GB more than one chunk.

Next, in this order: count reads and waits per token, and try the faster-forgetting rule of [plan 6](06-loading-experts.md), with the extra layer replayed on and off to price it; longer prompt chunks; guesses of experts for both rows of a check; then the decision on the GPU, in two steps (the GPU picks, then the GPU decides).

### Measured: what a round spends

The same recorded guesses replayed on both hosts, so every run has the same rounds and rows; each pair in both orders. Milliseconds a token after the first 8 rounds, after the 283-token prompt (the routing rank with 40 GiB of experts):

| Run | ms a token | Experts read a token |
| ---- | ---- | ---- |
| Without guessing | 145.4, 142.7 | 48.2 |
| The same, the faster-forgetting rule | 144.9, 140.6 | 43.0 |
| Guessing, the extra layer running, its guesses unused | 136.6, 133.2 | 42.0 |
| The same guesses, without the extra layer | 127.6, 133.3 | 40.0 |
| The same, experts guessed from both rows of a check | 119.7, 120.3 | 34.8 |
| The same, the faster-forgetting rule | 125.7, 128.6 | 35.7 |

- The extra layer costs about 4.4 ms a token, almost all of it waiting for its experts. The host's decision takes 0.4 ms a round.
- Guessing experts from both rows of a check saves about 10.5 ms a token: the second row picks almost as many experts of its own as the first (9,528 against 9,510, and 3,644 both).
- The faster-forgetting rule saves about 3 ms a token with guessing.

Together, guessing with experts guessed from both rows and the faster-forgetting rule: 128.2 and 128.3 ms a token, against 144.2 without guessing (11% fewer). Receive slots sized for each direction, and fewer copies between the hosts, changed nothing measurable: the hosts' messages cost about 0.1 ms each, in latency, not bytes. The serving rank's loads of experts cost about 37 ms a token, and its products 15: that is where the time is.

After the 3,467-token prompt, with 36 GiB: 158 ms a token with guessing, 151 without the extra layer, against 166 without guessing. The whole prompt in one chunk took 39.6 s, against 49.1 s in chunks of 2,048 and 77.1 s in chunks of 512.

### Measured before building

The first target on two hosts, another engine's answers read two tokens a step after the prompt (the cost of checking a right guess), against one: 146 and 145 ms a step for one token, 235 and 238 ms for two (1.61 and 1.65 times). The two-token steps had no guesses of experts ahead. With right guesses 82% of the time, a round returns 1.82 tokens. So guessing, the extra layer and undoing may cost at most 22 to 28 ms a round before it is slower than no guessing; with 10 ms, it is about 135 ms a token against 145. Undoing by reading again would take all of it.

Copying text finds little here: on three answers of 128 tokens, a four-token match offered 0, 7 and 7 guesses, of which 0, 6 and 3 were right. Trees of guesses need a state and attention's ancestry per branch: not before chains are measured.

## How far to guess

First, a fixed `k`. Later (4), the `k` that gives the most tokens per second:

```text
tokens a round is expected to return  ÷  time of the whole round
```

- The chance that counts is that *all* guesses up to a place are right.
- The time includes guessing, loads on every host, the step, undoing, and settling the guesser's cache.
- `k = 0` is always one of the choices.

The choice depends on timing, so it may differ between runs. The text can't.

## Rows together in attention (24)

Today, each checked row runs its own launches in attention, about 15. Later they become launches over all rows, each still with its own keys and the bits of a row alone.

## After one conversation

### Several conversations in one step (1)

After [helpers](09-helpers.md), with the guessers above and a fixed number of guesses each. It is compared with writing together *without*
guessing, and with guessing one at a time.

| Part | Rule |
| ---- | ---- |
| **Members** | Fixed when the step starts: each conversation's version, start and rows |
| **Rows** | One for the held token, plus one per guess. Each caller's limit on words holds. If they are too many, whole rounds move to a later step: a round is never cut in two |
| **Who may guess** | First [plan 9's](09-helpers.md#the-main-conversation-comes-first) rules: the main conversation, then fair turns. Rows that are left go to guesses, each if it is expected to bring more words for its time, with guessing, loading and undoing counted. A slow guesser of a helper never holds up the main conversation |
| **Keeping** | Each conversation decides for itself, and keeps none, some (also up to a guessed end) or all of its rows. One that is cancelled keeps nothing, and the others go on |
| **Publishing** | Nothing is shown to anyone until every conversation's state is ready. If one fails, all keep what they had and try again |
| **Widths** | A mix of conversations has its own test; a width tested in one conversation isn't enough |

### Other guessers, each an experiment

A recording of the words shows how often copying is right, and a draft model if it runs with proven
[independence](00-numbers-and-speed.md#promises); otherwise the draft has to read the text in the same cuts and turns. The model's own guesser and
a trained one also need the big model's inner rows. For trees a recording shows which path would have been right, and not what the others
would have cost. Time is measured in live runs.

- **A small draft model (7).** Its list of tokens must match, special ones too, checked when it is loaded. It keeps track of what *it* has
  read: after a round it goes back before any wrong word that it read, then reads each kept word it hasn't read yet, once. It follows the
  conversation back and into forks; if it fails, its state is built again, with no guesses meanwhile. Its weights, states and reading of
  prompts take room from experts, and that cost counts.
- **A trained guesser (6).** A small layer that reads the big model's inner rows. One trained elsewhere can be tried if it says exactly which
  rows and tokens it expects, and for which model. Training one needs [a trainer](35-backward.md) for its own layer only.
- **Trees (5).** Several choices a place, of which one path can be right. Each row knows its parent. Walking follows the model's picks until
  one isn't in the tree. A recurrent layer's row starts from its *parent's* state and window, so each open path needs its own: the matrices
  alone are 143 MB a state in the first target. Attention's rows see only their ancestors, also in the search for the best blocks: hiding
  the others afterwards is too late. First as forks that run one after another, slow and only there to be right; whether a faster way is
  built depends on how often paths are right.

## Memory and hosts

The [budget](02-plain-engine.md#memory) counts what is alive at once: the state before, the new one and the repaired one; projected inputs; final rows and scores; the extra layer and its cache; expert results and messages. If it doesn't fit, `k` is smaller.

Only the routing rank decides what is kept. Serving ranks compute every row they are asked for, right or wrong.

## Does it pay?

| Compared, on real coding text | |
| ---- | ---- |
| No guessing, copying, the model's own, and copying first with the model's own when there is no match | Returned tokens divided by *all* the time |

Two older measurements, of different work: checking two tokens cost 1.65 times a step for about 1.8 tokens, which leaves almost nothing for guessing and undoing. And about three rows went from 329 to 722 ms, which needs more than 2.19 tokens. So a guesser is off by default until it pays here.

## Order

| | What | Needs |
| ---- | ---- | ---- |
| 1 | A checking step of `k + 1` rows (the staged count fixed), with given guesses, kept rows and the next step equal to one by one | CPU, then GPU |
| 2 | Delta attention's state and window after every row, asked for at staging | CPU, then GPU |
| 3 | The extra layer in `arch-glm5`: weights, catalog, owners, its cache and the cache-only path. Against the reference, as a layer. Timed: filling, one guess, cold and warm experts | CPU, then GPU |
| 3b | `decode_many` with the host's decision. Then picks against guesses on the GPU, without the host | CPU, then GPU |
| 4 | The real model, one guess: **measured** per kept token against no guessing | Free hosts |
| 5 | Longer chains, choosing `k`, copying, sampling | Free hosts |
| 6 | [Several conversations in one step](#several-conversations-in-one-step-1) | [Helpers](09-helpers.md) |
| 7 | [Other guessers](#other-guessers-each-an-experiment), one at a time | Free hosts |

Repair, as above, isn't built: keeping every row's state replaces it.

| Crate | Holds |
| ---- | ---- |
| `rheon-spec` | The round, the interface, how far to guess |
| `rheon-spec-ngram` | Copying |
| `rheon-spec-mtp` | Driving the model's own guesser. Its layer and weights belong to the architecture |

## Tests

- *Same as one by one:* text, scores, states and caches. Guesses right up to each place; generated guessers; widths 2 to 17; each place in a block of the index.
- *The table of cases,* with a checkpoint, a cancel and a tool's output right after it. Limits of 0, 1 and 2, with scores and with a held token. Broken scores after the stop.
- *Undoing:* each number of kept rows; fewer than the convolution's window; a failure in each layer, then the next token from the state before. A wrong guess that would have finished a block of the index.
- *The extra layer's pairs:* a prompt, a tool's output and a fork with a waiting row; the correction after a wrong guess; an end token held unread; a serving rank that fails before anything is published. A waiting row that completes a block of the index in the next chunk. Finishing with another count than the step decided. A failure in the extra layer after the head.
- *Copying:* against a slow, obvious search; after going back and forking.
- *The model's own:* its fixture; a successor in the next chunk; a saved point continued in two ways; right guesses' passing entries are gone.
- *Two hosts:* a wrong guess that used the other host's expert; a failure there, then a round that works.
- *Memory:* one byte below and at the peak, on each host.
- *Several conversations:* text, scores, states and caches as alone, with different numbers of guesses, none too, and members that change;
  a guessed end in one while another keeps all; the last one fails beside one that kept everything; fairness on a fake clock, with slow
  guessers.
- *Other guessers:* a draft whose guesses are all right, none, or wrong past what it has read; other tokens; a failure; back and forks.
  Trees: each path, none, and an end inside, against separate forks.
- *Wrong on purpose:* keeping one row too many or too few, or forgetting the extra pick, is caught.
