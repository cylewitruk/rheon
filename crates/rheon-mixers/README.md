# rheon-mixers

What reads the past: ready-made layers that attend to, or keep a memory of, a sequence's earlier rows, and the contract one's own
has to meet. Papers call them token mixers: the part of a layer that moves information between tokens, where a feed-forward block or
experts transform each token by itself. Use it to compose a model's attention from choices, rather than write it.

## Where it fits

A `TokenMixer<B, Q>` is the slot of a composed model that reads the past ([`rheon-decoder`](../rheon-decoder/README.md)'s
`Model::TokenMixer`); it says what a layer calculates of its rows and of its [state](../rheon-states/README.md). Mixers are built from
the op families of [`rheon-layers`](../rheon-layers/README.md), not backend families of their own, so they run on any backend that
has those. It depends on `rheon-core`, `rheon-layers` and `rheon-states`; Llama, Qwen3.5, Qwen4 and DeepSeek-V4.1 use it. The
facade re-exports it as `rheon::mixers`. [Ready-made parts](../../docs/design/ready-made.md#reading-the-past) owns the subject.

| Mixer | Made of |
| ---- | ---- |
| `Attention<K, A, C, N, R>` | Keys (`Grouped`, `GatedGrouped`), rows read (`All`, `Window`, `Indexed`, …), combine, norms, rotation |
| `GatedDelta` | Gated delta attention, a recurrent memory (Qwen3.5's, Qwen4's) |
| `Either<A, C>`, `Same<A, C>` | Two kinds in one model, with a state each or one they share |

## How it is used

As a model's choice, here Qwen4's (`rheon-arch-qwen4/src/model.rs`):

```rust,ignore
/// Attention over the rows an index picks: a gate on its output, norms of query and key heads, and heads that turn in part.
pub type IndexedAttention = Attention<GatedGrouped, Indexed, Softmax, RmsHeads, PartialRotary>;

/// What reads the past: gated delta attention, or indexed attention.
pub type TokenMixer = Either<GatedDelta, IndexedAttention>;
```

## State

- **Built:** the mixers above; LoRA terms on `Attention`'s products, while `GatedDelta`, one kernel, takes none yet; and
  `Attention`'s backward (`TokenMixerBack`) for grouped and gated keys.
  `Indexed` runs where its index's pieces are: the CPU and Metal. Its picks are `best_blocks`, which scores a step's rows in groups
  and keeps their best by parts one chooses: a scorer (`Rectified`, Qwen4's; `Weighted`, GLM-5's) and a selector (`Best`). A call
  where no row ranks reads each row's places as ranges and makes no index queries.
- **Tested** on the CPU: Qwen4's attention layer with its index against its authors' public code, and the layer in pieces against
  the whole, a step where no row ranks the bytes of one that picks, asking nothing of the index's queries (`tests/attention.rs`); a scorer and a selector of a test's own through `best_blocks` (`tests/picks.rs`); attention's backward against autograd in `torch` and numerical gradients
  (`tests/attention_back.rs`). Through the models that use it, on Metal, and on CUDA with the CPU in the device's place only.
- **Measured:** the scan of Qwen4's index on Metal, with that family
  ([parts on Metal](../rheon-arch-qwen4/docs/parts-on-metal.md)).
- **Open:** kinds not built: a selective scan, cross attention, every `n`-th row, a convolution as a mixer
  ([ready-made parts](../../docs/design/ready-made.md#reading-the-past)); whether it joins `rheon-decoder`, though it has users
  without it ([#134](https://github.com/cylewitruk/rheon/issues/134)).

## To know

- A layer is handed one held state per state use, and the values of the step that it reads and writes; whether it fits them is
  checked when a model is made.
- Latent attention (MLA) is an op family, not a `Keys` choice here; DeepSeek-V4.1's sparse mixer is its own crate's.
- [The crate's documentation](src/lib.rs) has each choice's contract.
