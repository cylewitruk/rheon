# rheon-experts

Stores of a model's experts and what they are made of: where records come from (a `Reader`), which experts stay (a `Keep` rule),
and the stores that put them in slots. Use it to give a model its experts, all held or loaded when asked for, and to swap the
reader or the rule without touching the model.

## Where it fits

A store is the `ExpertStore` that a model and the expert-parallel pass ask for leases; the trait, `Slot` and `Lease` are in
`rheon-core`. The builder makes a rank's store by default as an `OnDemand` over `rheon-experts-ssd`'s `Disks`, evicting by `Faded`
(`rheon::builder::store::EqualSlots`, whose layout, rule, reader and loading are [each replaceable](../../docs/design/experts.md#a-caches-parts)).
[Experts](../../docs/design/experts.md#expert-stores) owns the subject.

| Piece | What it is | Implemented from outside in |
| ---- | ---- | ---- |
| `Reader` | Where records come from: `SourceReader` over any `TensorSource`, which has an expert if its source holds the record's tensors; `MemoryReader`, `Hosted<R>` (a host-memory tier in front of another reader) | The builder's `Given` (a `SourceReader`); [`choices.rs`](../rheon/tests/choices.rs)' `InMemory`, through the builder's `MakeReader` |
| `Keep` | A rule of what stays: `Recent`, `Faded` (uses that fade, by `Fading`'s half-lives), `Popular`; `Ranked` if it says what each expert is worth, as slots of unlike sizes need | [`tests/on_demand.rs`](tests/on_demand.rs)' `Counted` and `AllReady` |
| `Resident` | Every expert loaded once, and kept | |
| `OnDemand<B, R, K, P>` | Slots loaded when asked for, with threads that read if given: a fixed number of equal ones (`EqualSlots`, by default), ones as large as their records in an arena (`ArenaSlots`), or ones of a few sizes (`SizedSlots`) | A store of one's own implements core's `ExpertStore`: [the arena](../rheon/tests/arena.rs) |
| `Ways`, `Stacks`, `Stacked` | Every way a folder may keep experts: each on its own or sliced from stacked tensors, under any prefix | |
| `Recording` | Every call, lease and load of a store, by one clock, for `bench/`'s `reads` to replay | |

It depends only on `rheon-core`. GLM-5's, Qwen3.5's and Qwen4's crates, `rheon-experts-ssd` and the facade (as
`rheon::experts_store`) depend on it; the backends', the decoder's, DeepSeek-V4.1's and `rheon-parallel-expert`'s tests use it.

## How it is used

From [`tests/on_demand.rs`](tests/on_demand.rs):

```rust,ignore
use std::sync::Arc;

use rheon_backend_cpu::Backend;
use rheon_core::{Completion as _, ExpertStore as _, Priority};
use rheon_experts::{Faded, Fading, OnDemand, SourceReader};

let reader = SourceReader::new(Arc::clone(&catalog), source);
let rule = Faded::new(Fading::once(8.0))?;
let store = OnDemand::with_rule(Arc::new(Backend::new()), 3, reader, rule)?
    .with_pieces(piece)
    .with_workers(threads)?;
let leases = store.request(0, &[1, 2, 3], Priority::Demand)?;
leases[0].loaded().wait_host()?;
```

Through the builder, a rule of one's own is `experts.cached_in(EqualSlots::with_room(gib(40)).evicted_by(rule))`, a reader `.read_by(maker)`, and a way to load `.loaded_by(strategy)`
([`choices.rs`](../rheon/tests/choices.rs)). The rest is in [the crate's documentation](src/lib.rs).

## State

Built: the stores, readers and rules above, demand reads before guesses, reads cut into pieces, recording. Tested on the CPU
backend (`tests/on_demand.rs`, `tests/packed.rs`, `tests/recording.rs` and unit tests), and under the families' made-up models on the CPU and
Metal. Measured on GLM-5.3-Flash over two Apple silicon hosts: [rules that count a prompt's rows and
pieces](../../docs/benchmarks/experts/reading.md) and [the replay against live
runs](../../docs/benchmarks/experts/replay-against-live.md). Counted without a clock, a recorded GLM-5.3-Flash session's loads
under each rule: [rules replayed](../../docs/benchmarks/experts/rules-replayed.md). Timed on one host, one layer's experts on
Metal: [memory kept ready](../../docs/benchmarks/experts/memory-kept-ready.md). `Hosted`, `ArenaSlots` and `SizedSlots` are tested and used by no default
engine, though the program's settings choose the last two, which are [replayed](../../docs/benchmarks/experts/packed-slots.md), and none is timed in a model.
Timed on the CPU, a full pool's choice of victims, one pass a request, and slots kept in order for a rule that ranks by worth:
[choosing victims](../../docs/benchmarks/experts/choosing-victims.md).
Open: a replay clock that reacts
([#125](https://github.com/cylewitruk/rheon/issues/125)), more loading experiments ([#158](https://github.com/cylewitruk/rheon/issues/158)), and masks of experts
([#163](https://github.com/cylewitruk/rheon/issues/163)).

## To know

- **A rule changes reads, never which experts a row uses.** It names what to drop among what nothing uses; the store calls it under its lock.
- **Two `OnDemand`s.** This crate's is the store; the builder's `rheon::builder::store::OnDemand` is the strategy that has one load by threads.
- **A failed read fails its load, not the request:** every lease of it sees the failure, and the slot serves no one until
  reloaded.
- **Guesses can be left out:** a request at `Priority::Prefetch` skips experts there is no room for, and one whose lease is gone
  before its read begins may not be read.
- A recording holds expert numbers and times, no text or tokens, but it comes from somebody's session.
- **`testing`** holds fixtures for other crates' tests: a rule that keeps every expert (`testing::KeepAll`).
