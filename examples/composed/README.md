# composed

A crate outside rheon's workspace that composes models in code, over weights in memory: one of rheon's own pieces, one with a mixer
rheon doesn't have, one whose attention is rheon's but for its rotation, one of two kinds of mixers, rheon's and its own, one of its
mixer, rheon's attention and routed experts, and one of rheon's newer pieces with a layer that guesses, both run alone and over ranks.
It shows that a model needs no family's crate, no `config.json` and no folder, and that a piece, or a piece of a piece, can come from
a user's own crate, with nothing of rheon changed.

## Where it fits

It depends on the facade, `rheon`, by path, and uses only what it exports.

| Type | Is | Plugs in through |
| ---- | ---- | ---- |
| `Shift` | Token shift in its general form, `out = W · [x_t, x_{t−1}]` of a `[hidden, 2·hidden]` matrix, zero before a sequence's first row; it keeps a sequence's last row | `rheon::mixers::TokenMixer`, with a `Rows` state of window 2, copies of rows and one product; it claims exact mode where the backend's products do (`rheon::decoder::ExactPiece`) |
| `ShiftSpec` | Its description: its matrix's name, which ranks don't compare, so `Shift` is compared by its name alone | `rheon::decoder::spec::{Describe, Named, LoadTokenMixer, Compared}` |
| `Interleaved` | Rotary of adjacent channels, `2i` with `2i + 1`, where rheon's `Rotary` pairs halves; attention's rotation in `Attention<Grouped, All, Softmax, NoNorms, Interleaved>` | `rheon::mixers::Rotation`, with the backend's `Rotate` |
| `InterleavedSpec` | Its description: its frequencies, whose table layers share | `rheon::decoder::spec::{Describe, Named, LoadRotation}` |

[Composition](../../docs/design/composition.md#models-composed-in-code) owns how a model is composed in code.

## How it is used

As `tests/shift.rs` composes a model of shifts, each with rheon's gated feed, plain residuals and a table at each end:

```rust,ignore
use composed::{Shift, ShiftSpec};
use rheon::{Dense, Engine, cluster::Host, cpu::Cpu, decoder::spec::{Composed, Spec}, family::Tensors};

let spec = Spec::<Composed<Shift>>::new(hidden)
    .joins(plain)
    .ends(table)
    .last("norm")
    .within("model")
    .layers(2, |layer| {
        layer.token_mixer(ShiftSpec::default(), "shift").after("input_layernorm");
        layer.feed(feed.clone(), "mlp").after("post_attention_layernorm");
    });
let cores = Host::local("desk").device("cores").driven_by(Cpu).host_memory();
let mut ready = Engine::composed(spec)
    .with_tensors(Tensors::of(file).stored_as::<Dense>())
    .on(&cores)
    .build()?;
```

```text
cd examples/composed && cargo nextest run && cargo test --doc
```

## State

Tested on the CPU, in CI (the `examples` job, on Linux: format, clippy, tests and doctests), on made-up weights:

- `Shift` alone gives its product by hand bit for bit, on values exact in any order, over sequences of other histories in one step,
  and keeps each sequence's last row.
- A model of shifts is exact on the CPU by its pieces' claims, `Shift`'s among them, and gives the same scores of every row and keeps
  the same rows however a prompt is cut, and two sequences in one step give and keep what each does alone.
- A model of rheon's attention and gated feed, composed in code, generates through the engine the best token of each row's scores,
  the same when built again.
- A model whose attention turns heads by `Interleaved` gives the scores of rheon's `Rotary` over the same weights with each head's
  query and key rows reordered from pairs of neighbours to pairs of halves, within `1e-5` (the order of a head's sums differs), over
  a prompt read in steps of several cuts; over the rows as they are, its scores differ.
- A model of two kinds of mixers, rheon's gated delta attention and `Shift` (`Either`), each with a feed scaled by a gate, builds over
  its convolution stored as a checkpoint stores it, and generates through the engine the best token of each row's scores, the same
  when built again.
- A model of shifts and rheon's attention, in turn, each with SwiGLU experts routed by the best of a softmax, gives the same bits alone
  and over two and three ranks in one process (`inproc` links), of uneven budgets (`store.gib` and `store.slots`), each other rank
  running some of the experts: stepped by hand with the engine's pass, the logits of every row and the rows each layer keeps (the
  shift's and attention's keys and values), over a prompt in two cuts and two decoded tokens; and through the engine, the log
  probability of every token of each row decoded after a prompt read as its first four tokens and then whole, going on from them. A
  rank whose spec differs in a setting (the experts' limit, a fraction no binary number is), in its scores (a sigmoid) or in its picks
  (by a table), every setting the same, is refused by both, naming where; one whose tensors, and so its spec, are named otherwise, or
  whose experts are optional, isn't. A rank that holds neither end, its rows' type said, agrees with one that takes it from its
  embedding, and is refused, naming the rows, if it says another.
- A model of rheon's newer pieces, gated delta and indexed attention, gated streams, n-grams, experts beside a scaled feed, norms kept
  less one and a layer that guesses under a name from the root, gives the bits of both heads' scores of the model made by hand
  (`spec::build_shared`), over a prompt in two cuts and two tokens decoded, alone and over two ranks in one process, the other
  serving the layer that guesses' experts too; and through the engine the same log probabilities alone and over ranks
  (`tests/guessing.rs`).
- A mixer that asks for an op no backend has isn't built on the CPU; with the op, it is (doctests).

Its logits aren't held against a reference: nothing defines these models but their parts. Nothing is measured, and it has run on no
GPU.

## To know

- It isn't a workspace member and has its own `Cargo.lock`: the workspace's build and tests don't compile it.
