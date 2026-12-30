# rheon-predict

Guesses of the experts that later layers will ask for, so a store can start reading them early: `Lookahead` runs later layers'
routers on the rows an earlier layer's router saw, on a thread of its own, and asks the store for their experts as guesses. Use it
where experts are read from disk while the model runs.

## Where it fits

`Lookahead` implements `rheon-core`'s `Guesses`, the contract a lowering tells what each routed layer saw and asked for; it asks
any `ExpertStore` at `Priority::Prefetch` and holds the leases until their layer asks for its own. `Gate` is one layer's router on
the host, scoring and picking as the model's route does (`Score` and `Pick` from `rheon-layers`' `moe` module).

The builder makes one on each rank that reads experts (`rheon::builder::guesser::Lookahead`, by `guesses.ahead`, `guesses.rows`,
`guesses.many`), for a model whose routers it reads (`rheon::builder::guesser::Routers`). To guess otherwise, implement `Guesses` and
the builder's `MakeGuesser`, as [`choices.rs`](../rheon/tests/choices.rs)' `Watch` does, which reads nothing of the model;
`without_guesses()` takes none. It depends on `rheon-core` and `rheon-layers`, and with `testing` on `rheon-testing`; the facade re-exports it as `rheon::predict`. [Experts](../../docs/design/experts.md#expert-streaming) owns the
subject (its "Guesses").

## How it is used

As Qwen4's tests make it, and the builder does ([`src/builder/guesser.rs`](../rheon/src/builder/guesser.rs)):

```rust,ignore
use std::{collections::BTreeMap, sync::Arc};

use rheon_layers::moe::{Best, Softmax};
use rheon_predict::{Far, Gate, Lookahead};

// The route's score and pick name the gate's type: Qwen4's softmax, then the best.
let gate = |weight| Gate::new(weight, experts, dtype, Vec::new()).unwrap();
let gates: BTreeMap<u16, Gate<Softmax, Best>> = routers.into_iter().map(|(layer, weight)| (layer, gate(weight))).collect();
let far = Far { counts: vec![8, 6, 4, 2], per_row: true, every_row: true, many: 128, keep_late: true, measure: None };
let owns = move |key| placement.owner(key) == rank;
let guesses = Arc::new(Lookahead::new(Arc::clone(&store), gates, far, owns)?);
// Or, layers run in an order of their own: `Lookahead::in_order(…, Order::listed(layers))`.
```

The rest is in [the crate's documentation](src/lib.rs).

### Its suite

What a guesser must do for any model with routed experts is a suite behind `testing` ([`src/testing.rs`](src/testing.rs)): a
model's tests implement `testing::Subject` (its routers as `Gate`s, of four layers numbered one after another; a store of its experts with room for as
many as asked; a row of its width; `top`) and declare `guesser_suite!(subject)`: a layer that can't be guessed is passed over, a
prompt reads the nearest layer with a router, routes by token guess nothing, a nearer guess of nothing keeps what a farther one
holds, layers in an order of their own (`Order::listed`) are guessed by their places in it, and a guess is held until its own layer
asks, whatever the numbers. `rheon-parallel-expert`'s `needed_suite!` runs over the same subject.

## State

Built: guesses of later layers' experts on every rank, each row's own or a step's together, all of the next layer's for a prompt's
step, and their accuracy measured against the routing rank's picks (`Far::measure`, `Lookahead::accuracy`). The crate's own tests
cover `Gate` and the counting of guesses. Its suite runs over `rheon`'s made-up routed model in four layers and Qwen4's made-up
model; GLM-5's has too few layers with a router. `Lookahead` on ranks is in `rheon-parallel-expert`'s suites, and in the builder's
tests: guessed experts change no token. All on the CPU. Measured:

| Record | What |
| ---- | ---- |
| [Guesses of the next layers](../../docs/benchmarks/experts/reading.md#guesses-of-the-next-layers-experts) | GLM-5.3-Flash on two hosts: 163–167 to 152–153 ms a token |
| [Guesses on one host](../../docs/benchmarks/experts/guesses-on-one-host.md) | GLM-5.3-Flash 6 to 15% of a token saved; next to nothing for Qwen4, whose store holds 97% of what is asked |
| [Where loading still waits](../../docs/benchmarks/experts/where-loading-waits.md) | Each row's own guesses, four layers ahead |
| [How often a later layer's router names its experts](../../docs/benchmarks/experts/later-layers-routers.md) | What bounds how far ahead guessing pays |

Open: loading what the guesses name sooner ([#159](https://github.com/cylewitruk/rheon/issues/159)).

## To know

- **A guess never changes a route.** A `Gate` sums in its own order, so it can part from the device's route where scores are close;
  that costs a load.
- A layer without a router, or routed by token (`Pick::TOKENS`), isn't guessed; those after it still are.
- A rank whose experts all stay gets no guesser from the builder, nor does one when `guesses.ahead` is empty.
- The model's own guesses of tokens (a layer that drafts) are another thing:
  [guessing ahead](../../docs/design/execution.md).
