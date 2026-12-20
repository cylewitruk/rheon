# rheon-core

The contracts every rheon engine is built from: element types, tensors and their sources, errors, the step plan and its values,
the backend and how it is prepared for an engine, expert stores and leases, sequence state, models and capabilities. Depend on it to write a part of an engine that any
backend, model or store can be paired with.

## Where it fits

Every other rheon crate but `rheon-settings`, `rheon-tokens` and `rheon-bench` depends on it, directly or through the facade; it
depends on `rheon-settings` alone among rheon crates, for the settings a backend is prepared by (and on `half`, `serde` and
`serde_json`). The facade re-exports all of it at `rheon::`. It holds no op
families (those are `rheon-layers`') and no kernels.
[Execution](../../docs/design/execution.md#core-traits) owns the traits and the step plan,
[Experts](../../docs/design/experts.md#expert-slots-and-leases) the slot and lease rules.

| To replace or add | Implement | Example |
| ---- | ---- | ---- |
| A device | `Backend`, with its `Queue`, `Batch`, `DeviceBuffer`, `Completion` and `Signal`; `prepare::Prepare` for the builder | `rheon-backend-cpu` |
| A model | `Architecture` and `Drive` (and `SequenceState` for its state) | any `rheon-arch-*`, or `rheon-decoder`'s `Decoder` |
| An expert kind | `Expert`, `Experts` | [`examples/foreign-expert`](../../examples/foreign-expert/src/lib.rs) |
| A store of experts | `ExpertStore`, over `Slot`, `Fill` and `Lease` | [an arena](../rheon/tests/arena.rs), from scratch |
| A guesser of experts | `Guesses` | [`choices.rs`](../rheon/tests/choices.rs)' `Watching` |
| A plan rewrite | `Pass`, with its `Lower` | `rheon-parallel-expert` |
| Where weights come from | `TensorSource`; a format: `QuantFormat`, `FromFiles` | [`foreign.rs`](../rheon/tests/foreign.rs)' `Renamed` |
| Rows a host gathers | `TableRows` | `rheon-experts-ssd`'s `DiskRows` |
| Memory lent to another device | `Pins` (an `unsafe` trait) | the CPU and Metal backends |

## How it is used

A store hands out leases; whoever reads one waits on its load first (from `rheon-experts`' tests):

```rust,ignore
use rheon_core::{Completion as _, ExpertStore as _, Priority};

let leases = store.request(0, &[0], Priority::Demand)?;
leases[0].loaded().wait_host()?;
let bytes = leases[0].buffer().to_bytes();
```

And a store written from scratch implements one method ([the arena](../rheon/tests/arena.rs)):

```rust,ignore
impl<B: Blocks, X: Experts> ExpertStore<B> for Arena<B, X> {
    fn request(&self, layer: u16, ids: &[u16], prio: Priority) -> Result<Vec<Lease<B>>> {
        // Find or reserve a `Slot` for each, `Slot::assign` it, and finish the `Fill` once read.
    }
}
```

The rest is in [the crate's documentation](src/lib.rs).

## State

Built, and used by every engine that runs. Core has no dev-dependencies: its own tests cover values (records, escaped matrices,
block encodings, routes, tensors), and the contracts that need a device are tested with the CPU backend in `rheon-backend-cpu`'s
`completions`, `leases`, `sequence` and `passes` tests. Compile-fail doctests check the capability bounds (`capability`), passes
(`pass`), tables (`table`) and request scopes (`experts`). Nothing is measured of core itself. A `dyn` adapter over `EngineApi` is
planned, not built.

## To know

- **No `dyn`.** Backends, models, stores and passes are type parameters, never trait objects. `EngineApi` is the trait kept
  object-safe, by a compile check, for a `dyn` adapter.
- **Unsafe only to declare.** `#![deny(unsafe_code)]`, but in `pins`, which declares `Pins`, its `part` method and
  `Landed::new` as `unsafe`; there is no `unsafe` block.
- **A lease is never written.** A slot is reassigned only when the store's `Arc` is its last and nothing uses its buffer, and
  `Fill` is the only write access ([the rules](../../docs/design/experts.md#expert-slots-and-leases)).
- **A step publishes all or nothing.** `Step`, `Submitted` and `Sequence` bind staged state to the batches that encode it
  ([sequence state](../../docs/design/execution.md#sequence-state)).
