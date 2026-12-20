# rheon-transport-jaccl

The link between two ranks on two hosts over Thunderbolt RDMA, through `jaccl-rs`'s channels (Apple silicon hosts, with the
`jaccl-rs` it takes); rheon has no verbs code of its own. Use it to split a model's experts between two such hosts. It builds on Unix only, as `jaccl-rs` does.

## Where it fits

`Link` implements `rheon-transport`'s `Requests` and `Serves`, so `rheon-parallel-expert` exchanges over it. A link has one
channel for everything and, if asked for, a small one for decoded rows' requests and replies. `Link::connect` copies bytes once
each way; `Link::connect_zero_copy` makes the small channel's link a `Lands` and a `ServesInPlace` too: requests sent from
registered memory, replies landing in the backend's pinned memory (core's `Pins`) where the device reads them, requests read where
they landed.

The builder makes it through `builder::ThunderboltRdma` (`from_env`, or `direct` with a device and the routing end's address), at either
end, on any backend that pins memory and combines replies where they landed, its slots read from the `link` settings. A link of
one's own implements the same traits instead: [`tcp.rs`](../rheon/tests/tcp.rs) is one over TCP. It depends on `jaccl-rs`,
[`rheon`](../rheon) (for the builder's link traits), `rheon-core`, `rheon-transport` and `serde_json`. [Cluster](../../docs/design/cluster.md#transport) and its [without
copies](../../docs/design/cluster.md#without-copies) own the subject.

## How it is used

On each host, as JACCL's environment says (`JACCL_RANK`, `JACCL_IBV_DEVICES`, `JACCL_COORDINATOR`); `asks` is whether this end
sends requests:

```rust,ignore
use rheon_transport_jaccl::{Link, Slots};

let slots = Slots { large: 33, small: Some([5, 9]) };
let link = Link::connect_zero_copy(slots, asks, &backend)?;
// … exchanges …
link.close(None)?;
```

In tests, `in_process` and `in_process_zero_copy` make both ends in one process (the `fake` feature). The rest is in [the crate's
documentation](src/lib.rs).

## State

Built: both channels, copied and without copies. Tested in one process on `jaccl-rs`'s in-process transport, with the CPU
backend's pinned memory (`tests/zero_copy.rs` and unit tests); the real link has no test in CI, as it needs two hosts. Run on two
Apple silicon hosts linked by Thunderbolt for GLM-5.3-Flash and Qwen4-35B-A3B. Measured: [one
exchange](../../docs/benchmarks/two-hosts/an-exchange.md) (an 8 KiB request and a 36 KiB reply, 14.5 µs without copies against
20.8 with), and [decoding over it](../../docs/benchmarks/two-hosts/split-over-two-hosts.md#without-copies-against-copied). Open:
when a registered range can be reused, queue queries after a stall, reply slot sizes
([#156](https://github.com/cylewitruk/rheon/issues/156)).

## To know

- **Two ranks, one link.** Each channel takes a queue pair of the provider's budget for a process, so a link takes two with its
  small channel (one without), and a rank reaches one other.
- **Slots are frames of 4 KiB.** The builder's defaults (`link.large_frames`, `link.small_frames`) give 33 a slot on the large
  channel, and 5 for a request and 9 for a reply on the small one. 32 receive slots land replies, with 30 credits; a reply of two
  slots, and what finds no credit, is copied.
- **If one channel stops, the other is aborted,** so a waiting ticket fails rather than waits. A landing nobody claims stops the
  link.
- **Features:** `fake` runs both ends in one process, for tests without RDMA.
- **Unsafe:** `#![deny(unsafe_code)]` but in `zero`, which gives memory to `jaccl-rs` and cuts parts of it as buffers.
