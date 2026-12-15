# Guessing ahead on two hosts

**What was measured.** GLM-5.3-Flash, 4 bits, guessing the token after next with its own extra layer, one guess a round, checked
in the next step ([execution](../../../docs/design/execution.md#cuts-and-landings)). Two hosts linked by Thunderbolt RDMA: an
Apple M4 Max (64 GB) routing, with 40 GiB of experts, and an Apple M4 Pro (48 GB) serving, with 33, unless a section says other.
Greedy, 128 tokens after the prompt; the same text with guessing as without. No revision was recorded; all but the older
observation in [before building](#before-building), which was already in [#2](https://github.com/cylewitruk/rheon/pull/2), came with
[#20](https://github.com/cylewitruk/rheon/pull/20). The decision on the GPU was measured through the trial program ([its
baseline](../../../docs/benchmarks/two-hosts/from-the-trial.md)); the record of the rest doesn't name the program.

## The layer that guesses

GLM-5.3-Flash has one extra layer for guessing (layer 45 in the checkpoint). For a row `p` and the token that follows it:

| | What | Weights |
| ---- | ---- | ---- |
| 1 | The row as the head reads it: after the last residual step, the streams' mean in `f32`, rounded to the activations' type, then the final norm | The model's |
| 2 | Norm the next token's embedding, and norm that row | `enorm`, `hnorm` |
| 3 | The embedding's first, the row's second, side by side; then one quantized product down to one row | `eh_proj` |
| 4 | A plain layer, no hyper-connections. Attention reads the row normed by `input_layernorm` (also when only its cache is filled), and is added to the row as it was. The experts read that sum normed by `post_attention_layernorm`, and are added to the sum. Latent attention with its own cache and index; 288 experts (top 8) and a shared one | Layer 45's |
| 5 | Norm, then the model's own head. A chain's next guess reads this layer's raw output in place of the row of step 1 | `shared_head.norm`, the head |

The best of those scores is the guess for the token after next. Filling its cache needs only attention's inputs' products (latent,
index key and gate), not attention's output, the experts or the head; a guess is computed for the last kept row only.

**What it costs, by size.** A check keeps delta attention's state and window after every row: with one guess one more state, 136 MiB
of `f32` over 34 layers and 4.8 MiB of windows, about 282 MiB after a check of two rows, held with the step's other buffers until a
later step replaces it. A check reads what its rows need together: 1.7 times one row's experts and 1.9 times its reads. The layer's
288 experts are 4.1 GB.

## Before building

**Checking a right guess.** Another engine's answers read after the prompt two tokens a step, as a check of a right guess does,
against one. The two-token steps had no guesses of experts ahead.

| Tokens a step | ms a step |
| ---- | ---- |
| One | 146, 145 |
| Two | 235, 238 (1.61 and 1.65 times one) |

Another engine measured on these hosts that the extra layer's guesses were right 82% of the time (230 of 282), so a round returns
1.82 tokens. Guessing, the extra layer and undoing may then cost at most 22 to 28 ms a round before guessing is slower than not;
with 10 ms, it is about 135 ms a token against 145. Undoing by reading again would take all of it.

**Copying.** On three answers of 128 tokens, a four-token match offered 0, 7 and 7 guesses, of which 0, 6 and 3 were right.

An older measurement, of other work whose workload wasn't recorded: about three rows a step went from 329 to 722 ms, which needs
more than 2.19 tokens a round to pay.

## The first version

The routing rank was short of memory: 11% free, and its swap grew by 1.4 GB, so all of these are slower than they could be.
Columns: ms a token without guessing and with it, one run or two, and the guesses that were right.

| Prompt | Without guessing | With guessing | Guesses right |
| ---- | ---- | ---- | ---- |
| 283 tokens | 144.8 | 136.0 and 136.6 (6% faster) | 54 of 73 (74%) |
| 3,467 tokens | 168.9 | 172.1 (2% slower) | 54 of 72 (75%) |

- A round cost 1.65 times a step of one token after the short prompt, and 1.81 after the long one, and returned 1.76 tokens. The run
  with guessing didn't count reads and waits per token.
- After the long prompt, 6 ms a round less would have been enough to win: four slow rounds (466 to 584 ms) cost more than twice the
  whole loss, and rounds got faster as the run went on (381 ms on average early on, 272 later).
- The long prompt took 73 s, against 38 to 46 s before, because it ran as seven chunks: each read the experts again, 286 GB more
  than one chunk.

## What a round spends

The same recorded guesses replayed on both hosts, so every run has the same rounds and rows; each pair of arms in both orders. After
the 283-token prompt. Columns: ms a token after the first 8 rounds, one value a run, and experts read a token.

| Run | ms a token | Experts read a token |
| ---- | ---- | ---- |
| Without guessing | 145.4, 142.7 | 48.2 |
| The same, the faster-forgetting rule | 144.9, 140.6 | 43.0 |
| Guessing, the extra layer running, its guesses unused | 136.6, 133.2 | 42.0 |
| The same guesses, without the extra layer | 127.6, 133.3 | 40.0 |
| The same, experts guessed from both rows of a check | 119.7, 120.3 | 34.8 |
| The same, the faster-forgetting rule | 125.7, 128.6 | 35.7 |

- The extra layer costs about 4.4 ms a token, almost all of it waiting for its experts. The host's decision takes 0.4 ms a round.
- Guessing experts from both rows of a check saves about 10.5 ms a token: the second row picks almost as many experts of its own as
  the first (9,528 against 9,510, and 3,644 both).
- The faster-forgetting rule saves about 3 ms a token with guessing.
- Together, guessing with experts guessed from both rows and the faster-forgetting rule: 128.2 and 128.3 ms a token, against 144.2
  without guessing (11% fewer). Receive slots sized for each direction, and fewer copies between the hosts, changed nothing
  measurable: the hosts' messages cost about 0.1 ms each, in latency, not bytes. The serving rank's loads of experts cost about 37
  ms a token, and its products 15.

After the 3,467-token prompt, with 36 GiB on the routing rank: 158 ms a token with guessing, 151 without the extra layer, against
166 without guessing. That prompt in one chunk took 39.6 s, against 49.1 s in chunks of 2,048 and 77.1 s in chunks of 512.

## Slow parts of the first version

What each part of the first version cost, largest first, on the Apple M4 Max (64 GB): rows of 4,096, a vocabulary of 154,880.

| Part | Cost |
| ---- | ---- |
| The extra layer's attention runs for every pair, though only the pair that goes on needs it | In a prompt: queries, the index's scores and attention for every row, and 433 MiB of scratch at 3,467 rows. A layer like it took 0.6 s for 1,973 rows |
| The extra layer's experts, for its one row | Each miss is 14 MB: 8 misses take 15 to 19 ms of disk |
| Each pair's embedding and row put side by side with two copies | 6,934 copies for 3,467 rows |
| The host waits for the scores after the head, then decides | One trip a step, while the GPU waits and its clock drops |
| The second head | 357 MB of weights a guess: about 1 ms |
| The pair that goes on copied out before its residual | Two copies a step |

Fixed since, with the decision on the GPU: the pair that goes on is added where it is, one launch instead of two copies and the
residual's add; the decision writes both of its records itself; the embedding checks the tokens the GPU wrote in its own kernel.
Each was a launch a check, and the first two also buffers. Fixed before: the head scored every row of a prompt, though only the last
is read: 1.4 s and 1.07 GB of scores for 3,467 rows.

## The decision on the GPU

**The GPU picks** each row's best token, and the host reads those ids at the cut instead of the rows of scores: [an
exchange](../../../docs/benchmarks/two-hosts/an-exchange.md#decoding) has it against the host's picking.

**The GPU decides** what a check keeps, with no cut after the head (`--gpu-decides`), against the GPU picking and the host deciding
at the cut. Each arm twice in turn, all with the same text, whose prompt the record doesn't give. Columns: ms a token, one value a
run.

| Runs | The GPU picks, the host decides | The GPU decides |
| ---- | ---- | ---- |
| Timing every stage | 127.1, 126.4 | 133.4, 136.9 |
| Without timing every stage | 127.1, 126.3 | 148.0, 123.9 |
| Four more without timing each stage, both orders, noting when the routing rank asks for its experts | 126.1, 125.7 | 128.7, 127.0 |

- Timing every stage, the host's cut at the head is gone, but the routing rank's waits for its own experts grow by 6 to 10 ms a
  token, in bursts, with the same experts read; the serving rank's answers don't. The reads themselves took longer, and the M4 Max
  swapped more in one run: the cause may be the disk and memory, not the decision.
- Without timing every stage, the second run of the GPU deciding is the fastest of these, and the first waited 83 ms a token for its
  own experts. The same experts were read, but reading them took 1,015 against 761 ms a token, added up over the 12 threads that
  read at once (about 85 against 63 ms each).
- In the last four, with either arm the routing rank asks for its own experts 0.6 ms a token after it knows them, and waits 60 to
  62 ms a token after it asks. So the request isn't later without the cut: the difference comes after it, in reserving, queueing,
  reading, or seeing that the load is done.
