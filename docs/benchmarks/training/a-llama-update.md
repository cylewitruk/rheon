# A LoRA update of a made-up Llama

**What was measured.** How far `rheon-train`'s gradients and its Adam update are from the Llama authors' public code with the same
terms, differentiated and stepped by `torch`. On the CPU, in `f32`. A distance is of the larger of the value and one; the bound is what
the test allows. No host and no revision were noted; it came with [#63](https://github.com/cylewitruk/rheon/pull/63), and
`rheon-arch-llama/tests/train.rs` holds it, over the fixture that `tests/fixtures/generate_train.py` makes.

**The workload.** The `plain_f32` Llama of the crate's fixtures, three layers, a `LowRank` term of rank 2 on each of its 21 products and
on its head, all training; two sequences of unequal masks, the mean cross-entropy over the rows that count; `torch.optim.Adam` at a rate
of 1e-2 and its other defaults.

| What | Against | Largest measured | Bound |
| ---- | ---- | ---- | ---- |
| The loss | The authors' model | None: exactly the same | 1e-5 |
| Every term's gradient | Autograd | 5.4e-7 | 1e-5 |
| Every term after one update | `torch.optim.Adam`'s | 6e-8 | 1e-6 |
| Three factors' gradients: the first layer's queries' `A`, the last layer's down product's `B`, the head's `A` | Numerical, a step of 1e-2 | 4.9e-5 | 1e-3 |
| Every factor's gradient, `A` and `B` of each of the 22 terms, at its first value, one past its middle and its last ([#168](https://github.com/cylewitruk/rheon/issues/168); an Apple M4 Max (64 GB), revision 72a19f1) | Numerical, a step of 1e-2 | 4.3e-4, the first layer's keys' `B`; every other under 6.6e-5 | 1e-3 |
| `AdamStep` alone over four steps: both moments and the parameter (`rheon-backend-cpu/tests/optim.rs`) | `torch.optim.Adam`'s single-tensor path | 6e-8 | 1e-6 |

**Learning.** On one sequence of eight tokens whose context decides each next token, so that the best loss is zero, updates bring
the loss below 1e-2 within the 301 that the test allows.

**Stopping and going on** ([#64](https://github.com/cylewitruk/rheon/pull/64)), bitwise: two updates, a save and two more, against a new
trainer of terms at their identity gone on from the save and updated twice: every record, moment and the count. The same from a save whose
run folder failed to sync after its manifest's rename, the state a writer gone just after the rename leaves
([#168](https://github.com/cylewitruk/rheon/issues/168)).
