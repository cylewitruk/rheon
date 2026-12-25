# rheon-queue

What a backend's queues do apart from running commands on their device: batches committed to a worker, which runs each in parts,
resolved in commit order, who uses which bytes of a memory, freed memory kept for reuse, and panics kept out of drivers. Use it to
write a backend without writing these again.

## Where it fits

A building block of backends, not a slot of `Engine<…>`: it depends only on `rheon-core`, and its users are
[`rheon-backend-metal`](../rheon-backend-metal/README.md) and [`rheon-backend-cuda`](../rheon-backend-cuda/README.md), whose
queues are a device queue and its worker each, and [`rheon-backend-cpu`](../rheon-backend-cpu/README.md), whose queues
run on its worker, order and grants, and whose memory takes its `access`. It names no device. [Backends](../../docs/design/backends.md#gpu-queues-rheon-queue) owns the subject.
[The crate's documentation](src/lib.rs) has its API.

| Module | What it does |
| ---- | ---- |
| `worker` | Runs a batch in parts between its waits, checks and hand-overs to work elsewhere: each encoded early, committed once its waits succeed; `Commits` sends batches to it |
| `order` | Resolves a queue's batches in commit order, whatever order they finish in, each with its own first error |
| `access`, `grant` | Who uses which bytes of a memory; a part's hold on them, from its commit until its device finishes |
| `freed` | Memories nobody uses any more, kept by size up to a limit, oldest first |
| `kept` | What a batch keeps until it resolves |
| `contain` | Runs a closure, `None` if it panicked: nothing unwinds into a driver |

## How it is used

As `rheon-backend-cuda`'s queue does (`src/queue.rs`): the backend encodes and commits parts, and the worker thread runs each
batch.

```rust,ignore
use rheon_queue::worker::{Commits, Job, Parts, run_batch};

impl Parts<Command> for Encoding<'_> {
    type Prepared = Prepared;
    fn prepare(&mut self, part: Vec<Command>) -> Result<Prepared> { … }
    fn commit(&mut self, prepared: Prepared, at: usize) -> Result<Completion> { … }
}

// The queue commits batches; its worker thread runs each.
let (commits, jobs) = Commits::new();
thread::spawn(move || {
    for Job { steps, owner, .. } in jobs {
        run_batch(steps, &mut Encoding { owner: &owner, … }, &owner);
    }
});
let done = commits.commit(batch.id, batch.steps, (batch.leases, batch.kept));
```

## State

- **Built,** and used by both GPU backends. Its unit tests run anywhere; it serves Metal's queues on Apple silicon hosts and CI's
  hosted Macs, and CUDA's on no device yet.
- **Measured:** looking only at the uses around a new one, beginning and ending a layer's 256 reads of a memory beside 15,360
  standing ones takes 28 µs, against 1.6 ms when every use was looked at, on an Apple M4 Max (64 GB) (the ignored test
  `uses_beside_a_large_stores_reads`; recorded in [Backends](../../docs/design/backends.md#gpu-queues-rheon-queue)).

## To know

- Waits are on the host: a part is committed only once what it waits for has succeeded. A device-side wait would only order work.
- Uses by the same queue never conflict, as its device orders them; a host write waits for every other user, a host read for every
  writer.
- Freed memory is kept only up to a limit the backend sets (`keep_freed`), none by default.
