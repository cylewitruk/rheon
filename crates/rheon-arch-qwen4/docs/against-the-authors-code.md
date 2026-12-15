# Qwen4 against the authors' code

**What was measured.** How far rheon's Qwen4 is from its authors' code (transformers 5.26: `qwen4_exp`, `qwen4_moe`, `qwen4`, and
`MtpModel` for the layer that guesses): parts alone and whole made-up models on the CPU, then a cut of the real checkpoint on Metal.
No hosts and no revision of rheon were noted: all of it came with [#23](https://github.com/cylewitruk/rheon/pull/23), and the
tests named hold it. Where rheon rounds otherwise than they do is in
[Numbers](../../../docs/design/numbers.md#differences-from-the-authors-code).

## Parts alone, on the CPU

| Part | Distance | Test |
| ---- | ---- | ---- |
| The index: each block's mean key | Bit for bit | `rheon-backend-cpu/tests/index.rs` |
| The index: turned queries and keys | Within one step of `T` at each head's largest value in `bf16`, four in `f32`: the authors turn in steps of `T`, with `cos` and `sin` rounded to `T`, and `Rotate` rounds once | The same |
| The index: picks | The authors', from their tensors and from rheon's, whole and in steps. The fixture's seed has no tie at a row's last pick | The same |
| Attention over the rows an index picks (27 rows, a budget of 8, blocks of 4) | Every row within 2 steps of `bf16` at its largest value, 8 of `f32`: their eager attention rounds the softmax's weights to `T` before the values, rheon's doesn't | `rheon-mixers/tests/attention.rs` |
| N-gram ids | The same | `rheon-decoder/tests/ngrams.rs` |
| N-grams: the gate | Within 2 steps of `bf16` (8 of `f32`) at its value | The same |
| N-grams: every row of the streams after the part | Within 2 steps of `bf16` at its largest value (8 of `f32`) | The same |
| The hash's multipliers, table sizes and offsets, of two n-gram layers | The same | `rheon-arch-qwen4/tests/hash.rs` |

## Made-up models, on the CPU

Two models of four layers (three of gated delta attention, one of indexed attention) and four streams, `bf16`, 32 wide, a prompt
of 26 rows, which sees more than the index's budget: one with experts and n-grams before two layers, one dense. The first `n`
layers are run with the last mix and the head. The bound is `layers / 256`, of a logit (`rheon-arch-qwen4/tests/model.rs`); the
largest distances measured:

| Layers | 1 | 2 | 3 | 4 |
| ---- | ---- | ---- | ---- | ---- |
| With experts | 0, bit for bit | 0.0059 | 0.0078 | 0.0072 |
| Dense | 0, bit for bit | 0 | 0 | 0.0039 |

The greedy picks are the same after every row. With picks not divided by their sum, the first layer is the authors' bit for bit.

**The layer that guesses,** over the model with experts: each pair's logits within 0.0098 of the authors' (bound 5/256), its pooled
keys within 0.012, and the same picks where the authors' best two are further apart than both could be off (16 of 25 pairs; at pair 3
they are one step apart). The index's picks aren't compared directly: past the budget a different pick moves a pair's logits well past
the bound (0.027 at a tie, before a seed without one was chosen).

## Metal near the CPU

The bounds the tests hold, not distances that were recorded: whole made-up models of Qwen3.5 and Qwen4, the layer that guesses on,
have the same clear picks and logits within 1/16 of the largest logit in `bf16`; of the backend's operations, those that promise the
CPU's bytes have them, and the rest are within 1/128 in `bf16` and 10⁻⁵ in `f32` of the largest value
(`rheon-backend-metal/tests`: `qwen.rs`, `attend.rs`, `delta.rs`, `index.rs`, `ngrams.rs`, `values.rs`).

## A cut of the real checkpoint

Qwen4-35B-A3B cut to its first four layers and its head, in `bf16`: transformers 5.26 on the CPU, its n-gram table never joined (each
row read from its shard when looked up), and rheon on Metal with the same four layers (experts streamed, tables on disk), over a
33-token prompt.

- The greedy pick after each prompt token is the same in all 33 places.
- Then, each decoding on its own, the next 10 tokens are the same. The 11th parts where the authors' two best logits are 0.023 apart,
  under a step of `bf16` there.
