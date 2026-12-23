# A made-up DeepSeek-V4.1 against the authors' code

**What was measured.** How far rheon's DeepSeek-V4.1 is from its authors' code, on made-up weights: the format and each part
alone, then a made-up model, on the CPU; and how far Metal's run of that model is from the CPU's. [A cut of the real
checkpoint](a-cut-of-the-checkpoint.md) is apart.

**The reference** is `inference/model.py`, `engram.py` and `convert.py` of `deepseek-ai/DeepSeek-V4.1-Flash-1017` at
`08c8657f02291e11b6f6b63e0e16014f8e748518`, run on the CPU as one prompt from place 0, then a token a step, its sums in torch's
order. The six functions of its `kernel.py` are TileLang, for CUDA, and are replaced by torch functions that follow them
(`rheon-quant-fp/tests/fixtures/kernels.py`). Until those are checked against outputs of the six kernels on a CUDA device, every
distance here is provisional.

No chip and no revision of rheon were noted. It came with [#65](https://github.com/cylewitruk/rheon/pull/65) (the format),
[#67](https://github.com/cylewitruk/rheon/pull/67) (the parts), [#71](https://github.com/cylewitruk/rheon/pull/71) (the model)
and [#82](https://github.com/cylewitruk/rheon/pull/82) (Metal). The tests named hold it. The distances on Metal were measured on the
fixture's first prompt and tokenizer; the tests hold today's to the same bounds.

## Parts alone, on the CPU

| Part | Distance | Test |
| ---- | ---- | ---- |
| FP8 and FP4 values, nibble order included, in a file their safetensors writes with the checkpoint's types | Exactly as stored | `rheon-quant-fp/tests/checkpoint.rs` |
| The three roundings in blocks, decoded and packed, at the floors, at ±0, with a NaN, with an infinity, and where the E4M3 scale clamps | Bit for bit | The same |
| Products | Inside the `bf16` interval of adding the same exact products in any order; rounding no input, rounding it in blocks of 64, or an answer one step away misses it for most outputs. Inputs at `bf16`'s largest and with an infinity as the reference gives them | `rheon-backend-cpu/tests/blocks.rs` |
| YaRN's frequencies | Within one `f32` step | `rheon-backend-cpu/tests/deepseek.rs` |
| Rotation of the last channels by adjacent pairs, and back; the gated pooling of pairs of rows | Bit for bit | The same |
| Hyper-connections: the rows of `T` and the first sublayer's input | Bit for bit | `rheon-backend-cpu/tests/deepseek_values.rs` |
| Hyper-connections: `pre` | Within 4 `f32` steps | The same |
| Routed experts of unequal weights with the shared one | Bit for bit | The same |
| The head's logits, two of them tied in `bf16` | Within the bound of `f32` sums, the two kept apart | The same |
| N-gram ids, over a prompt and a decoded token | The same | The same |
| Table rows, values times scales, read from disk | Bit for bit | `rheon-experts-ssd/tests/raw.rs` |
| The token map, of a made-up tokenizer and of the checkpoint's (99,092 ids); multipliers, tables' sizes and offsets | The same | `rheon-arch-deepseek4/tests/ngrams.rs` |
| The streams after the n-gram part | Within a step of `bf16`, at most 1 in 20 of the values other than theirs | The same |

Rotation, pooling and hyper-connections took their bounds from one draw and were held to them on another; the head's bound is
analytic. Each choice made the other way misses: YaRN's ramp, the other pairing, values and gates rounded to `bf16` before
pooling, normed mixes, the input by its own `pre`, rounding twice, the mean merge, weights on outputs, and stopping at the pad.

**The authors' conversion** of FP4 experts to FP8 (`convert.py`) is exact for every code where each scale of a 32 × 32 block is
at least 2^-14 of the block's largest and that largest at least 2^-121, and its table of E2M1 values writes code 8, −0, as +0.
The fixture's scales are within 2^6 of each other in a block.

## The made-up model, on the CPU

Ten layers with the checkpoint's settings' keys, 64 wide, `bf16`: two with the window alone, four that read entries of two rows
and four of one, four query heads on the one key-value head, a window of 4 rows, 3 entries picked, 2 candidate blocks of 2
entries, 4 experts with 2 a row and a shared one, four streams, n-grams before two layers. So a read has 7 slots, one block of
the authors' 64.

Under `Replay`, against the reference (`rheon-arch-deepseek4/tests`):

| | Distance |
| ---- | ---- |
| Window rows, entries and index keys, every layer | Bit for bit |
| Index scores | Bit for bit; picks and candidates the authors'. The fixture has no exact tie at a cutoff, which torch's `topk` breaks as it likes |
| The heads' values, from the reference's inputs | Within a step of `bf16` |
| The grouped output and every layer's attention | Bit for bit. Without the rounding of `wo_a`'s input, a fifth or more of the output's values differ |
| Every row's logits after each layer | Within 10^-6 of the row's largest, the best tokens the same |

A row can be further apart where a value of the streams falls a step of `bf16` to the other side: the write-back's mixes are `f32`
sums in another order than the reference's. On the fixture's first prompt one row was (layer 8, row 6): 2.9 · 10^-5 of its largest
logit, one value being -157 for -158, its experts and attention the reference's to the bit. The prompt is chosen with none, and with
no exact tie at a cutoff.

Under `Native`:

| | Distance |
| ---- | ---- |
| Every layer's attention, read `Wide` over the picks of `Replay`'s index, from the reference's inputs | Bit for bit that of a second run of the reference whose kernel keeps its weights in `f32` |
| Each index alone, on the reference's inputs | Candidates, then picks under the same candidates, the authors' by the score-error rule. Each eligible score within 0.017 of its terms' magnitude, `Σ_h abs(w_h · relu(q_h · k))`, frozen from twice the largest share that `Native` and `Replay` differ by on draws apart (0.0163, the doubling included). No floor: a score of no magnitude is 0 in both |
| The whole model's logits | Not compared |

## Metal against the CPU

The same model on two Apple silicon hosts' GPUs, both profiles (then `rheon-backend-metal/tests/deepseek.rs`; now this crate's
`tests/devices.rs`, on Metal):

| | Distance | Held to |
| ---- | ---- | ---- |
| Each layer from the same inputs: picks, candidates, and the window rows, entries and index keys kept after every step, over the authors' steps and a row a step | The CPU's bytes | The CPU's bytes |
| An unfinished group's `f32` rows | Near | 10^-5 of the largest |
| Each layer's output | Measured on one host: the CPU's bytes | 1/64 of the largest |
| Each layer's heads' values | Within the bound | 1/64 of the largest |
| The whole model: each step's 10 routes and 5 values passed between layers | The CPU's experts by id and the CPU's values | The same; experts' weights within 10^-3 |
| The whole model: every row's logits | Measured on one host: 2.0 · 10^-7 of the CPU row's largest, the best tokens the same | 1/16 of the largest |
