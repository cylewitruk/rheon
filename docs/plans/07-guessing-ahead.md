# Guessing ahead, one conversation

Step 7 of the [roadmap](../roadmap.md). The engine guesses a few next tokens, checks them all in one step, and keeps the ones that are right. The text stays the same. It only gets there in fewer steps.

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

### The text must stay the same

A checked row has to give the bits of a row decoded alone: the same choice of kernels, weights, keys and head. That is so by design, but it isn't assumed:

- A width is allowed only after a test on this model and GPU. Scores, states and caches are compared with decoding one by one, also after a rejection.
- Widths above 16 are another kind of step in the reference. They are tested apart, and stay off until they pass (25).

## Undoing wrong guesses

Attention caches just [don't publish](../design.md#piece-6-kv-contiguous) the wrong rows. Recurrent layers are harder: their state has already gone through them.

| | How | Cost |
| ---- | ---- | ---- |
| **First version** | Go back to the state before the round, and read the kept tokens again through the whole model (as today) | A whole step more |
| **Later: repair** | Run only the recurrent layers again, over the kept rows | A few launches per recurrent layer. No attention, experts or disk |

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

## Memory and hosts

The [budget](02-plain-engine.md#memory) counts what is alive at once: the state before, the new one and the repaired one; projected inputs; final rows and scores; the extra layer and its cache; expert results and messages. If it doesn't fit, `k` is smaller.

Only the lead decides what is kept. Helpers compute every row they are asked for, right or wrong.

## Does it pay?

| Compared, on real coding text | |
| ---- | ---- |
| No guessing, copying, the model's own, and copying first with the model's own when there is no match | Returned tokens divided by *all* the time |

Two older measurements, of different work: checking two tokens cost 1.65 times a step for about 1.8 tokens, which leaves almost nothing for guessing and undoing. And about three rows went from 329 to 722 ms, which needs more than 2.19 tokens. So a guesser is off by default until it pays here.

## Order

| | What | Needs |
| ---- | ---- | ---- |
| 1 | Copying with fixed `n` and `k`, and `decode_many`, on the driver's checking. Made-up model | CPU only |
| 2 | The same on the real model, **measured** | Free hosts |
| 3 | Repair | CPU, then a free GPU |
| 4 | The model's own guesser | Free GPU |
| 5 | Rows together, choosing `k`, wider windows | Free hosts |

After 2, the measurements decide whether 3 to 5 are worth it, and in which order.

| Crate | Holds |
| ---- | ---- |
| `rheon-spec` | The round, the interface, how far to guess |
| `rheon-spec-ngram` | Copying |
| `rheon-spec-mtp` | Driving the model's own guesser. Its layer and weights belong to the architecture |

## Tests

- *Same as one by one:* text, scores, states and caches. Guesses right up to each place; generated guessers; widths 2 to 17; each place in a block of the index.
- *The table of cases,* with a checkpoint, a cancel and a tool's output right after it. Limits of 0, 1 and 2, with scores and with a held token. Broken scores after the stop.
- *Undoing:* each number of kept rows; fewer than the convolution's window; a failure in each layer, then the next token from the state before.
- *Copying:* against a slow, obvious search; after going back and forking.
- *The model's own:* its fixture; a successor in the next chunk; a saved point continued in two ways; right guesses' passing entries are gone.
- *Two hosts:* a wrong guess that used the other host's expert; a failure there, then a round that works.
- *Memory:* one byte below and at the peak, on each host.
- *Wrong on purpose:* keeping one row too many or too few, or forgetting the extra pick, is caught.
