# Gradients of LoRA and of a model's parts

**What was measured.** How far the gradients of LoRA terms (`dA`, `dB`) and of the rows below them (`dx`) are from two references, on
the CPU: autograd of PEFT's forward in `torch`, and central differences of rheon's forward. A distance is of the larger of the value
and one; the bound is what the test allows. No host and no revision were noted; they came with
[#62](https://github.com/cylewitruk/rheon/pull/62). The parts' backwards are called directly, without a trainer.

| What | Against | Largest measured | Bound | Held by |
| ---- | ---- | ---- | ---- | ---- |
| A LoRA term alone, its rows `f32` and rounded to `bf16` | Autograd | 4.1e-7 | 1e-5 | `rheon-backend-cpu/tests/term_back.rs` |
| The same, `f32`, at three shapes | Numerical, a step of 0.5 (each function is linear in what it moves) | 1.1e-5 | 1e-4 | The same |
| The gated feed with LoRA on each product, plain and biased, `f32`; and its gate's term alone training, without `dx` | Autograd | 2.4e-7 | 1e-5 | `rheon-decoder/tests/feeds_back.rs` |
| The gated feed with a term on each product, at two shapes | Numerical, a step of 1e-2 | 2.3e-5 | 1e-3 | The same |
| Attention with LoRA on every product, `f32`: grouped heads turned whole, with a sink; and gated ones with norms, turned in part. Four query heads to two, keys 6 wide and values 4, two sequences of kept rows and steps in one call | Autograd | 4.2e-7 | 1e-5 | `rheon-mixers/tests/attention_back.rs` |
| Each of the two | Numerical, a step of 1e-2 | 2.0e-4, gated heads' `dx`; 6.2e-5 grouped | 1e-3 | The same |
| The gated feed, and attention of each kind, their rows, heads and reads rounded to `bf16` | Autograd in `f32`, of the rows before rounding | 7.1e-3 feed, 8.6e-3 attention | 2e-2 | `feeds_back.rs`, `attention_back.rs` |
| A layer that reads the step's rows another writes, a window of 3 rows and a step of 5, the loss on the reader alone and terms on the writer's keys and values | Autograd of the two | Not noted | 1e-5 | The same |
| The head's statistics with a LoRA term, and with one that reads the base output: the rows', the head's and the term's | Numerical | 9.8e-5 | 1e-3 | `rheon-decoder/tests/head_stats.rs` |
| GLM-5's outside term that reads the base output, through it | Numerical, a step of 0.5 | Not noted | 1e-4 | `rheon-arch-glm5/tests/model.rs` |

The numerical rows of gated attention and those in `bf16` were measured on an Apple M4 Max (64 GB) at revision 72a19f1, by the tests that hold
them, with [#168](https://github.com/cylewitruk/rheon/issues/168). The bound tells a wrong gradient, not a wrong rounding; that what is
between the products is rounded as the forward rounds it shows only as bytes other than those of the layer in `f32` given the same
rounded rows. Each arm of `Either` and of `Same` gives, bitwise, the backward of its layer alone (`attention_back.rs`).
