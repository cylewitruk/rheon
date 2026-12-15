# LoRA's forward

**What was measured.** How far products with a LoRA term (`LowRank`) are from a reference, and that a term at its identity (`B` zero)
changes no byte. No host and no revision were noted; the pull request that brought each is named.

## A product and a feed-forward layer

| What | Against | Distance is of | Largest measured | Bound |
| ---- | ---- | ---- | ---- | ---- |
| CPU, `f32` ([#49](https://github.com/cylewitruk/rheon/pull/49)) | PEFT's forward written out in `torch`, the same weights | The larger of the value and one | 2.4e-7 | 1e-6 |
| CPU, `bf16` | The same | The same | None | One rounding, 2^-8 |
| Metal, `f32` ([#52](https://github.com/cylewitruk/rheon/pull/52)) | The CPU's | The largest value | 7.5e-7 | 2e-6 |
| Metal, `bf16` | The CPU's | The largest value | 2.4e-3, one rounding that lands on the other side | 2^-7 |

- **At the identity, every bit of the backend's own plain product and layer:** on the CPU added after the rounding or inside it (the
  product), both zeros included; on Metal, gate and up stacked or not, over widths among which stacking changes its bytes.
- **Metal's additions of a term** are the CPU's bytes, but where a nonzero term meets a subnormal or makes one, which Metal flushes.
- **CUDA:** its tests take the CPU's bytes for low-rank products, additions, and terms on plain and biased products, and for the
  feed-forward layer the steps its device's `exp` carries through the sums. They passed with the CPU in the device's place, and wait for
  a GPU.

## A whole model, each product's term alone

On the CPU, in `f32`, made-up models with their layer that guesses. A model with a term on one product is held against the plain model
with that product's matrix merged (`W + s · B · A`), and must move away from the plain model, so that each term is shown to reach its own
product. Distances are of the larger of a value and one, over logits and guesses.

| Model | Products | From the merged model: measured | Bound | From the plain model: least measured | Bound |
| ---- | ---- | ---- | ---- | ---- | ---- |
| Qwen4 with experts and n-grams ([#54](https://github.com/cylewitruk/rheon/pull/54)) | 41 | 5.7e-7 | 2e-6 | 6.3e-4, a scale's gate | 5e-4 |
| GLM-5, decoding a token a step ([#55](https://github.com/cylewitruk/rheon/pull/55)) | 14 | 1.3e-6 | 4e-6 | 0.14 | 0.1 |
| GLM-5, with a term made outside the crate that reads its product's base output, `T(base + T(c · base))`, against the matrix grown to `(1 + c) · W`, `c` 0.5 ([#58](https://github.com/cylewitruk/rheon/pull/58)) | 14 | 7.2e-7 | 2e-6 | 0.17 | 0.1 |

With every term at its identity, both models give every byte of the plain one's scores and guesses. On the GLM-5, with a term on
each product and routed experts frozen, a store that evicts experts and loads them again gives the bytes of one that loads each once,
and experts split over 2 and 3 emulated ranks give one rank's. `rheon-arch-qwen4/tests/terms.rs` and
`rheon-arch-glm5/tests/model.rs` hold them.
