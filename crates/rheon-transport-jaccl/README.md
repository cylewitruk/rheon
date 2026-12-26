# rheon-transport-jaccl

Links between ranks over Thunderbolt RDMA, through `jaccl-rs`'s channels: between two ranks on two hosts, and between ranks of a
sparse graph of any size through `jaccl-rs`'s routed sets, on Apple silicon and Linux; rheon has no verbs code of its own. Use it to
split a model's experts between such hosts. It builds on Unix only, as `jaccl-rs` does.

## Where it fits

`Link` implements `rheon-transport`'s `Requests` and `Serves`, so `rheon-parallel-expert` exchanges over it. A link has one
channel for everything and, if asked for, a small one for decoded rows' requests and replies. `Link::connect` copies bytes once
each way; `Link::connect_zero_copy` makes the small channel's link a `Lands` and a `ServesInPlace` too: requests sent from
registered memory, replies landing in the backend's pinned memory (core's `Pins`) where the device reads them, requests read where
they landed.

The builder makes it through `builder::ThunderboltRdma` (`from_env`, or `direct` with a device and the routing end's address), at either
end, on any backend that pins memory and combines replies where they landed. Its slots are cut by `with_large_frames`,
`with_small_frames` and `without_small_link`. It makes a rank's links over a routed set through `builder::RoutedRdma::peers` (one value
per logical peer, in the order the builder numbers ranks), on any backend, the set tuned before: `Routed::frames`, `measured`, `mapped`
and `router_cpu`. `OnFabric` connects them on `jaccl-rs`'s in-process fabric for tests. A link of one's own implements the same traits instead: [`tcp.rs`](../rheon/tests/tcp.rs) is one over TCP. It depends on `jaccl-rs`,
[`rheon`](../rheon) (for the builder's link traits), `rheon-core`, `rheon-cluster`, `rheon-transport` and `serde_json`. [Cluster](../../docs/design/cluster.md#transport) and its [without
copies](../../docs/design/cluster.md#without-copies) own the subject.

Over a routed set (`Routed`), each rank connects once, with every other rank of the graph, and takes from its `Set` a `PeerLink` to
each logical peer, which implements the same traits and copies. A rank with no logical peers only forwards (`Set::relay`).

Where [hosts describe themselves](../rheon-cluster), `JacclRouted` and `JacclPair` are the kinds of network that these two connect, one
of all cables that hang together and one of each cable: the paths their messages take, and what a leg is held to, four requests under
way, which each channel has room for. `JacclPairCopied` is `JacclPair` for a host that copies replies, on any backend; the other end may be
either. `Rdma` is what they find at a port: its device, and on Linux the address that stands for its end. The builder [connects
them](../../docs/design/cluster.md#connecting-networks) for hosts that have joined a leader. A kind is tuned by the same methods as the link
or set it connects; what both ends have to agree on is the first host's. `Over` puts a kind on another fabric than Thunderbolt's, such as `OnFabric` in tests.

The builder also offers `CopiedRdma` for a direct pair. It uses `Link::connect` with
the same slots and environment (`from_env`) as `ThunderboltRdma`, copying both channels
through host memory on this rank. Its peer can choose direct placement independently.
Use it at both ends through the builder API for the direct copied baseline.
The Linux `tb_uc` driver uses `/dev/tbuc-…@local-IPv4` entries in `JACCL_IBV_DEVICES`.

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

For hosts that have joined a leader, given the networks that they need (`rheon::builder::network`):

```rust,ignore
use rheon::builder::{LinkedExperts, network::{Connected, Connecting}};
use rheon_transport_jaccl::{JacclPair, JacclRouted};

let pair = JacclPair::new().with_small_frames(9, 17);
let connecting = Connecting::of(start, (JacclRouted::new(), pair));
let Connected { networks, links } = connecting.connect(&own, wirings, &backend, until)?;
// Each of `links` says whom it leads to. An engine asks over them, of whichever kinds they are. Replies land in memory of `backend`'s, so the
// engine's device has to be of the same kind.
let links: Vec<_> = links.into_iter().map(|linked| linked.link).collect();
let mut ready = engine.with_experts(|experts| experts.provided_by(LinkedExperts::over(links))).build()?;
// … runs, whose outcome is `ran` …
let ran = ready.finish(ran); // which closes the links
let ended = networks.finish(Instant::now() + SHUTDOWN);
ran?;
ended?;
```

Over a routed set, on each rank of the graph, its logical peers in the order the caller numbers them:

```rust,ignore
use rheon_transport_jaccl::Routed;

let set = Routed::new(config, generation, peers).connect()?;
let link = set.link(peer)?;
// … exchanges, then `stop` …
link.close(until)?;
set.close(until)?;
```

In tests, `in_process` and `in_process_zero_copy` make both ends in one process, and `in_process_routed` every rank of a graph (the
`fake` feature). The rest is in [the crate's
documentation](src/lib.rs).

## State

Built: both channels, copied and without copies; links over a routed set, measured at start if asked. Tested in one process on
`jaccl-rs`'s in-process transport, with the CPU backend's pinned memory (`tests/zero_copy.rs` and unit tests); routed sets on lines,
stars and diamonds, with ranks that only forward, faults and closing (`routed.rs`' tests), and the paths of `JacclRouted` against
those taken, by losing messages on each cable (`tests/layouts.rs`); and pairs and sets connected at once by hosts that join over loopback,
with hosts that fail or give up at any point (`tests/networks.rs`). The real links have no test in CI, as they
need hosts. A routed set has run on four hosts, two on Apple silicon and two on x86-64 Linux, one reached through another, with a
made-up model ([every byte checked](../../docs/benchmarks/routed-hosts/every-byte-on-four-hosts.md)); timing it is
[next](https://github.com/cylewitruk/rheon/issues/411). The two-host link has run on two
Apple silicon hosts linked by Thunderbolt for GLM-5.3-Flash and Qwen4-35B-A3B. Measured: [one
exchange](../../docs/benchmarks/two-hosts/an-exchange.md) (an 8 KiB request and a 36 KiB reply, 14.5 µs without copies against
20.8 with), and [decoding over it](../../docs/benchmarks/two-hosts/split-over-two-hosts.md#without-copies-against-copied). Open:
when a registered range can be reused, queue queries after a stall, reply slot sizes
([#156](https://github.com/cylewitruk/rheon/issues/156)).

## To know

- **Two ranks, one link.** Each channel takes a queue pair of the provider's budget for a process, so a link takes two with its
  small channel (one without). Through the environment a rank reaches one other with it; as a `JacclPair`, one at each cable. A routed set takes one per physical edge, whatever the number of
  logical peers.
- **A routed set fails as one.** An abort, a reply's deadline, or a link or set dropped unclosed fails every link of the set on every
  rank; it closes collectively once its handle and every link taken from it are closed. A message lost on a forwarded hop fails at
  its wait's deadline. A rank that only forwards returns on a fault while `jaccl-rs`'s close, which can't be interrupted, stays on its
  own thread, holding the set, until the process exits.
- **Hosts that joined a leader set a routed set up over IPv4.** That is what `jaccl-rs` reads a coordinator's address as. Pairs take either.
- **Slots are frames of 4 KiB.** Unless told otherwise (`Slots::default`) a link has 33 a slot on the large
  channel, and 5 for a request and 9 for a reply on the small one. 32 receive slots land replies, with 30 credits; a reply of two
  slots, and what finds no credit, is copied.
- **If one channel stops, the other is aborted,** so a waiting ticket fails rather than waits; aborting the link stops both, and the other
  end hears it, mostly with the reason. The first failure of either is the link's. A landing nobody claims stops the
  link, as does a stop that can't be told to the peer by its deadline, so the peer doesn't wait for it.
- **Features:** `fake` runs both ends in one process, for tests without RDMA.
- **Unsafe:** `#![deny(unsafe_code)]` but in `zero`, which gives memory to `jaccl-rs` and cuts parts of it as buffers, and, on Linux,
  in `affinity`, which sets a thread's CPUs through `libc`.
