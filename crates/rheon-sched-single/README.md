# rheon-sched-single

The plain engine: one conversation on one host (its experts may be split over others), over any model, plan passes and queue. It
reads a conversation, picks what comes next and goes back to saved points, each step all or nothing. Use it to run a model; the
builder makes one for you.

## Where it fits

`Engine<B, A, P, Q, O, C>` takes a backend `B`, a model `A` (core's `Drive`), passes `P` (core's `Pass`: `()` for none,
`rheon-parallel-expert`'s on a routing rank), a queue `Q`, an observer `O` (`Observe`, `()` by default) and where it chooses `C`
(on the host by default; `choosing` moves it to the device where the model can). It implements `rheon-sample`'s `TokenEngine`,
which `rheon-chat`'s runner and `rheon-serve` drive, and core's `EngineApi`. The builder (`rheon::Engine::for_model`) and the
facade's `rheon::ranks` make one. It depends on `rheon-core`, `rheon-layers` and `rheon-sample`.
[Execution](../../docs/design/execution.md#the-plain-engine) owns the subject.

## How it is used

Made by hand, as Llama's tests do ([`tests/engine.rs`](../rheon-arch-llama/tests/engine.rs)):

```rust,ignore
use std::sync::Arc;

use rheon_core::Backend as _;
use rheon_sched_single::{Engine, Settings};

let settings = Settings { chunk: 2, ..Settings::default() };
let queue = backend.new_queue()?;
let mut engine = Engine::new(Arc::new(backend), model, config, state, queue, (), settings, ())?;
```

Then, as GLM-5's tests drive it: `read` takes the whole conversation and reads only what a saved point doesn't hold, `decode`
gives one token, `check` reads a draft.

```rust,ignore
engine.read(&prompt)?;
let pick = engine.decode()?;
let follow = [prompt, &[pick], &[7, 2]].concat();
let read = engine.read(&follow)?; // Of a prompt of 5: `reused: 5, read: 3`.
```

The rest is in [the crate's documentation](src/lib.rs).

## State

Built: reading in chunks, decoding, checks of drafts kept in part, saved points (the least recently used past `Settings::points`
dropped), going back, and choosing on the device. Its own tests are two; what it promises is tested under the families' made-up
models on the CPU (GLM-5's `tests/model.rs` holds most: points, follow-ups, stopped reads, checks, choices on the device) and
through the builder, whose engines run on it, on Metal and on real checkpoints too. It isn't measured apart from the engines it
runs. Open: memory budgets ([plan 2](../../docs/plans/02-plain-engine.md)), branches ([plan
4](../../docs/plans/04-turns-and-prefixes.md)), the device's decision of a check in it ([plan
7](../../docs/plans/07-guessing-ahead.md)), several conversations at once ([plan 9](../../docs/plans/09-helpers.md)).

## To know

- **One step is all or nothing.** A chunk, a decoded token or a check is published with what the engine then holds, once its picks
  are read and valid; a score that isn't a number fails it. A read stopped between chunks keeps the chunks before, and holds
  nothing.
- **An end token is returned once and not read,** so a tool's output after it is read as any follow-up.
- **Choosing here is greedy;** through `TokenEngine` a runner gives each call a chooser and a limit.
- `Settings`: `chunk` (512), `points` (8), `picks_on_device` (on), `ends` (the model's, unless given).
