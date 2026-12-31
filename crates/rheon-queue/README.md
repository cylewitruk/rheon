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
| `device` | Submits parts to an in-order stream and retires them behind events |
| `order` | Resolves a queue's batches in commit order, whatever order they finish in, each with its own first error |
| `access`, `grant` | Who uses which bytes of a memory; a part's hold on them, from its commit until its device finishes |
| `freed` | Memories nobody uses any more, kept by size up to a limit, oldest first |
| `kept` | What a batch keeps until it resolves |
| `contain` | Runs a closure, `None` if it panicked: nothing unwinds into a driver |

## How it is used

For an in-order stream, implement `device::Stream`, `device::Event` and `device::Command`. Share one `device::Health`
across the device's streams and host transfers. Pass the stream and two thread names to `device::spawn`. Its
`Commits` accepts batches with their steps and pins. See [CUDA's adapter](../rheon-backend-cuda/src/queue.rs).

The worker submits each part and records an event. The completer waits on events and releases the corresponding
memory. If completion becomes uncertain, the device refuses further work and the affected commands, allocations
and batch pins stay alive indefinitely. Other queues can implement `worker::Parts` directly.

## State

- **Built.** Metal, CUDA and Vulkan use the queue infrastructure. Unit tests run on the host.
  The [device suites](../../docs/status.md#gpu-correctness) exercise CUDA and Vulkan on Linux.
  Dropping an idle in-order queue joins its worker and completer. Wait for pending batches before exiting.
- **Measured:** looking only at the uses around a new one, beginning and ending a layer's 256 reads of a memory beside 15,360
  standing ones takes 28 µs, against 1.6 ms when every use was looked at, on an Apple M4 Max (64 GB) (the ignored test
  `uses_beside_a_large_stores_reads`; recorded in [Backends](../../docs/design/backends.md#gpu-queues-rheon-queue)).

## To know

- Waits are on the host: a part is committed only once what it waits for has succeeded. A device-side wait would only order work.
- Uses by the same queue never conflict, as its device orders them; a host write waits for every other user, a host read for every
  writer.
- Freed memory is kept only up to a limit the backend sets (`keep_freed`), none by default.
