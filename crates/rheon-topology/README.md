# rheon-topology

Hosts, the ranks on them, the networks between ranks and who does what, described once, in a file or in code, and read the same way
by every rank. From it come the ways that requests can take. Use it to say what hardware there is, real or made up, and how a
model's work is split over it; nothing here opens a connection.

## Where it fits

- **`Topology`** is the description, read by [`rheon-settings`](../rheon-settings)' `Layers` or put together in code. It has hardware
  (`Host`s with their `Device`s and `Disk`s, `Network`s), `Rank`s and `Group`s of them, and `Role`s.
- **`Topology::resolve`** finds every name and gives a `Resolved`: each `Pair` of ranks that can talk, each role's `Endpoint`s and who
  asks for them, and, from any rank, the `Ways` to the others.
- **`Kind`** is what a transport's crate gives for each kind of network it connects: the paths its messages take, and what a leg is
  held to. `Direct` is here: a link or a switch, never through a third rank.
  [`rheon-transport-jaccl`](../rheon-transport-jaccl) has `JacclRouted` and `JacclPair`. One of your own implements `Kind`.
- It builds on every target and depends on no crate of rheon's but `rheon-settings`. Nothing builds an engine from it yet
  ([#498](https://github.com/cylewitruk/rheon/issues/498)). [Cluster](../../docs/design/cluster.md#a-topology) owns the subject, and
  lists the ways of splitting work that it can say.

## How it is used

A model on one host, its experts on that host and on two others that share each expert's products and act as one:

```toml
hosts = [{ name = "a" }, { name = "b" }, { name = "c" }]
ranks = [{ name = "a", host = "a" }, { name = "b", host = "b" }, { name = "c", host = "c" }]
groups = [{ name = "bc", ranks = ["b", "c"], split = "tensor" }]
roles = [
  { name = "main", runs = "model", on = ["a"] },
  { name = "experts", runs = "experts", on = ["a", "bc"], asked_by = ["main"] },
]

[[networks]]
name = "cables"
kind = "direct"
ranks = ["a", "b", "c"]
links = [{ between = ["a", "b"], gbits_s = 80 }, { between = ["b", "c"], gbits_s = 40 }]
```

The same in code, then resolved:

```rust
use rheon_topology::{Direct, GbitsS, Group, Host, Link, Network, Rank, Role, Topology};

# fn main() -> rheon_topology::Result<()> {
let topology = Topology::new()
    .host(Host::new("a"))
    .host(Host::new("b"))
    .host(Host::new("c"))
    .rank(Rank::new("a").host("a"))
    .rank(Rank::new("b").host("b"))
    .rank(Rank::new("c").host("c"))
    .group(Group::new("bc", "tensor").ranks(["b", "c"]))
    .network(
        Network::new("cables", "direct")
            .ranks(["a", "b", "c"])
            .link(Link::between("a", "b").gbits_s(GbitsS::try_from(80.0)?))
            .link(Link::between("b", "c").gbits_s(GbitsS::try_from(40.0)?)),
    )
    .role(Role::new("main", "model").on(["a"]))
    .role(Role::new("experts", "experts").on(["a", "bc"]).asked_by(["main"]));

# let readme = include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/README.md"));
# let file = readme.split("```").find_map(|block| block.strip_prefix("toml")).unwrap();
# let file = rheon_settings::Layers::new().toml(file).read::<Topology>()?;
# assert_eq!(file.settings, topology);
let resolved = topology.resolve(&Direct)?;
let experts = resolved.role("experts").unwrap();
let asks = resolved.askers(experts)[0];
let to = resolved.receives(resolved.endpoints(experts)[1]);

let ways = resolved.ways(asks, topology.roles[experts].message_kib);
let cheapest = ways.routes(to).next().unwrap();
assert_eq!(resolved.pairs()[cheapest[0]].ranks, [asks, to]);
# Ok(())
# }
```

A file is read with `Layers::new().file(path).read::<Topology>()?`. [`layouts/`](layouts) has whole files with costs,
[`tests/strategies.rs`](tests/strategies.rs) each way of splitting work, and [the crate's documentation](src/lib.rs) every key.

## State

Built: the description, in a file and in code, paths, pairs, ways and routes. Tested on the CPU: topologies made up from 400 seeds,
with every cost, with costs of zero and with costs missing; each way of splitting work that rheon's issues propose; eleven named
layouts, with their legs and first routes written out; and, in `rheon-transport-jaccl`, `JacclRouted`'s paths against those that
`jaccl-rs` takes on its in-process fabric. No cost in it has been measured, and only a model on one rank with experts on others is
run by anything, from settings of its own.

## To know

- **What is described isn't what runs.** `runs`, `split` and `backend` are names that whoever does the work gives, and what builds an
  engine refuses one it doesn't know. A network's `kind` has to be among those the topology is resolved with.
- **Ownership isn't here.** A role lists who may run experts; who owns which is a placement's. Endpoints are numbered by their role, in
  the order of `on`, whoever asks.
- **Order counts:** ties go by the file's order. A network's `ranks` are in its transport's order, and a group's first rank receives for
  it.
- **Costs may be left out.** If directions need one that is missing, legs and routes go by the number of legs, and `Ways::priced`
  names it.
- **What is wrong is refused, what is unknown is listed:** a value of a wrong type or a name that isn't there is an error; a key that
  nothing reads is in `unread`.
- **Whole numbers.** Times are kept in nanoseconds, sizes in bytes and rates in bytes a second.
- **Features:** `testing` has the layouts, the made-up topologies and two kinds of network that forward.
