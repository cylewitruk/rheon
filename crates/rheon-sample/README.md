# rheon-sample

Choosing a reply's tokens from a model's scores, greedy or sampled, with penalties, limits and log probabilities, by one fixed
arithmetic. A seed gives the same ids on every host for the same scores, settings, history and position. It also defines `TokenEngine`, what a conversation runner asks of an
engine.

## Where it fits

- **`TokenEngine`** is the contract between text and an engine: `read` brings the conversation to some ids and chooses the next
  token, `decode` gives the next one, each with a `Chooser` and a `Limit`. `rheon-sched-single`'s engine implements it, and
  `rheon-chat`'s runner and `rheon-serve` drive it.
- **`choose`** is the host's pick from one row of scores. The op family that chooses on the device (`ChooseTokens`, in
  `rheon-layers`' `base` module) must give the same pick; the backends implement it and test against this crate.
- **`checkpoint_ends`** and **`settings`** read a checkpoint's end tokens and settings files, as transformers' `generate` resolves
  them.

It depends only on `rheon-core`. [Text and serving](../../docs/design/text-and-serving.md#choosing-tokens) owns the subject and
lists the arithmetic step by step.

## How it is used

```rust,ignore
use rheon_sample::{Chooser, Limit, Mode, Sampling, choose};

let chooser = Chooser {
    mode: Mode::Sampled(Sampling { temperature, top_k, top_p, min_p, seed }),
    ..Chooser::greedy()
};
// `reply` is the reply's own ids so far (what penalties count), `position` the token's place in the conversation.
let pick = choose(&row, &chooser, &Limit::Banned(vec![1]), &reply, position)?;
let token = pick.token;
```

The rest is in [the crate's documentation](src/lib.rs).

## State

Built: greedy and sampled picks (top-k, top-p, min-p), presence and frequency penalties over the reply's own ids, limits (banned,
allowed, forced), log probabilities, Philox 4×32-10 draws keyed by seed, position and choice, and a portable `exp`.

Tested on the CPU, in CI: fixed rows through every step and edge, Philox's published vectors, and `exp` within one ulp over the
range a softmax uses. The CPU backend chooses by this crate, and Metal's kernel gives its picks on Apple silicon; CUDA's test is
written the same way and waits for a GPU, as its kernel has run on none. Choosing on the device against on the host is
[measured](../../docs/benchmarks/text/sampled-picks.md) on Qwen4 on Metal: faster, the same ids.

## To know

- Guessing tokens ahead is for plain greedy picks only (`Chooser::guesses`): no sampling, penalties or log probabilities, and not
  when the runner turned `drafts` off for a reply whose tool choice sets limits.
- A NaN in the row fails a pick that reads scores. A forced id reads none: it is refused only past the vocabulary. A plain greedy
  row of only −∞ gives id 0; any other pick with nothing left fails.
- Log probabilities are the model's own, before penalties, temperature and limits. A forced id gets them only when they are asked
  for; then the engine reads its row for them, and otherwise reads none.
- A draw depends on the seed, the token's position in the conversation and the choice's number, not on how the prompt was cut or
  whether the reply was resumed.
